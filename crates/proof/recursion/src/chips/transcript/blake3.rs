//! Recursion-owned sources for the shared BLAKE3 compression and chunk tree.
use crate::{
    chips::{interaction_registry::*, RecursionAirRows},
    dsl::system::{RecursionProgram, RecursionProofRecord, RecursionRecord},
    seal::config::F,
};
use ::protocol::chip::{ChipIdentity, StaticChip};
use blake3_air::{
    blake3::{
        self,
        controllers::{self, padded, zero, Demand as BlakeDemand, Sources as ControllerSources},
        stream::{visit_message, BlockAir, Event, StreamBuses},
        tree::{
            constant_trace, Buses, ConstantsAir, MergeAir, Scope, CONSTANT_HEIGHT,
            CONSTANT_PREP_WIDTH,
        },
        CompressionInput,
    },
    byte::*,
    sampler::*,
    transcript::*,
};
use p3_air::BaseAir;
use p3_field::{AbstractField, PrimeField32};
use p3_matrix::Matrix;
use p3_maybe_rayon::prelude::*;
use prover_core::{
    engine::trace::{CompressedMatrix, PaddingRow},
    ir::air::{AirSchema, NativeAir, NativeAirBuilder},
    protocol::{blake3::Purpose, hash::BlakePurpose, transcript::BlakeTranscriptRecord},
    InteractionKind,
};
use serde::{Deserialize, Serialize};
use std::sync::{Mutex, OnceLock};

pub const BLAKE_BUSES: Buses = Buses {
    xor: XorByteBuses {
        kind: InteractionKind::Recursion as u32,
        indices: [
            BLAKE_XOR8_SCHEMA.interaction_idx.0 as u32,
            BLAKE_XOR4_SCHEMA.interaction_idx.0 as u32,
            BLAKE_XOR7_SCHEMA.interaction_idx.0 as u32,
        ],
    },
    compression: BLAKE_COMPRESSION_SCHEMA.interaction_idx.0 as u32,
    context: BLAKE_CONTEXT_SCHEMA.interaction_idx.0 as u32,
    power: BLAKE_POWER_SCHEMA.interaction_idx.0 as u32,
    cv: BLAKE_CV_SCHEMA.interaction_idx.0 as u32,
    completion: BLAKE_COMPLETION_SCHEMA.interaction_idx.0 as u32,
    result: BLAKE_RESULT_SCHEMA.interaction_idx.0 as u32,
};
pub const BLOCK_BUSES: StreamBuses = StreamBuses {
    hash: BLAKE_BUSES,
    chain: BLAKE_BLOCK_CHAIN_SCHEMA.interaction_idx.0 as u32,
    block: BLAKE_BLOCK_SCHEMA.interaction_idx.0 as u32,
    reset: BLAKE_BLOCK_RESET_SCHEMA.interaction_idx.0 as u32,
};
pub const TRANSCRIPT_BUSES: TranscriptBuses = TranscriptBuses {
    stream: BLAKE_BUSES,
    sampler: SamplerBuses {
        xor: BLAKE_BUSES.xor,
        mask: BLAKE_MASK_SCHEMA.interaction_idx.0 as u32,
    },
    state: BLAKE_TRANSCRIPT_STATE_SCHEMA.interaction_idx.0 as u32,
    event: BLAKE_TRANSCRIPT_EVENT_SCHEMA.interaction_idx.0 as u32,
    flush: BLAKE_FLUSH_SCHEMA.interaction_idx.0 as u32,
    input_chain: BLAKE_INPUT_CHAIN_SCHEMA.interaction_idx.0 as u32,
    input_reset: BLAKE_INPUT_RESET_SCHEMA.interaction_idx.0 as u32,
    endpoint: BLAKE_INPUT_ENDPOINT_SCHEMA.interaction_idx.0 as u32,
};
pub use controllers::{BlockSource, MergeSource};
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct DirectCompression {
    purpose: BlakePurpose,
    first: bool,
    input: CompressionInput,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct BlakeRecord {
    blocks: Vec<BlockSource>,
    transcript_blocks: Vec<TranscriptBlock>,
    merges: Vec<MergeSource>,
    direct: Vec<DirectCompression>,
    encoding_xor: Vec<[u32; 2]>,
    #[serde(skip)]
    runs: Vec<SortedInputs>,
    #[serde(skip)]
    layout: OnceLock<BlakeLayout>,
    #[serde(skip)]
    traces: OnceLock<BlakeTraceCache>,
}
impl Default for BlakeRecord {
    fn default() -> Self {
        Self {
            blocks: Vec::new(),
            transcript_blocks: Vec::new(),
            merges: Vec::new(),
            direct: Vec::new(),
            encoding_xor: vec![[0; 2]; 256],
            runs: Vec::new(),
            layout: OnceLock::new(),
            traces: OnceLock::new(),
        }
    }
}
impl Clone for BlakeRecord {
    fn clone(&self) -> Self {
        Self {
            blocks: self.blocks.clone(),
            transcript_blocks: self.transcript_blocks.clone(),
            merges: self.merges.clone(),
            direct: self.direct.clone(),
            encoding_xor: self.encoding_xor.clone(),
            ..Default::default()
        }
    }
}
impl PartialEq for BlakeRecord {
    fn eq(&self, other: &Self) -> bool {
        self.blocks == other.blocks
            && self.transcript_blocks == other.transcript_blocks
            && self.merges == other.merges
            && self.direct == other.direct
            && self.encoding_xor == other.encoding_xor
    }
}
impl Eq for BlakeRecord {}
#[derive(Debug)]
struct SortedInputs {
    start: [usize; 4],
    end: [usize; 4],
    order: Vec<(u32, u32)>,
}

enum CompressionRun<'a> {
    Indexed(&'a BlakeRecord, &'a SortedInputs),
    Pending(Vec<&'a CompressionInput>),
}

impl<'a> CompressionRun<'a> {
    fn len(&self) -> usize {
        match self {
            Self::Indexed(_, run) => run.order.len(),
            Self::Pending(run) => run.len(),
        }
    }

    fn get(&self, at: usize) -> (&'a CompressionInput, u32) {
        match self {
            Self::Indexed(record, run) => {
                let (id, count) = run.order[at];
                let kind = id as usize & 3;
                (record.source(kind, run.start[kind] + (id as usize >> 2)), count)
            }
            Self::Pending(run) => (run[at], 1),
        }
    }

    fn lower_bound(&self, key: &CompressionInput) -> usize {
        let mut lo = 0;
        let mut hi = self.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.get(mid).0 < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

#[derive(Debug)]
pub struct BlakeLayout {
    pub compressions: Vec<(CompressionInput, u32)>,
    pub heights: [usize; 8],
}
pub struct BlakeSources<'a> {
    pub layout: &'a BlakeLayout,
}
/// Compact, deduplicated tuples and their exact committed Main spans.
/// A consumer can admit these shapes before constructing any witness planes.
#[derive(Clone, Copy)]
pub struct NativeCompressions<'a> {
    pub tuples: &'a [(CompressionInput, u32)],
    pub layout: prover_core::schema::compression::Layout,
}
impl<'a> NativeCompressions<'a> {
    fn new(tuples: &'a [(CompressionInput, u32)], seal: bool) -> Self {
        Self { tuples, layout: prover_core::schema::compression::Layout::new(tuples.len(), seal) }
    }

    pub fn spans(self) -> impl Iterator<Item = (&'a [(CompressionInput, u32)], usize)> {
        self.layout.spans(self.tuples).map(|(_, source, height)| (source, height))
    }
}
impl<'a> BlakeSources<'a> {
    pub fn native_compressions(&self, seal: bool) -> NativeCompressions<'a> {
        NativeCompressions::new(&self.layout.compressions, seal)
    }
}
#[derive(Debug)]
struct BlakeTraceCache {
    native: bool,
    matrices: [Mutex<Option<CompressedMatrix<F>>>; 10],
}

trait DemandTraces {
    fn finish_native(
        self,
        compressions: NativeCompressions<'_>,
    ) -> [Option<CompressedMatrix<F>>; 6];
    fn native_sources<B: blake3::NativeWitnessWriter>(
        self,
        plan: NativeCompressions<'_>,
        writer: &B,
    ) -> Result<Vec<(String, prover_core::engine::raw::BackendTrace<B::Resident>)>, &'static str>;
    fn finish(self, compressions: &[(CompressionInput, u32)]) -> [CompressedMatrix<F>; 4];
}
impl DemandTraces for BlakeDemand {
    fn finish_native(
        mut self,
        compressions: NativeCompressions<'_>,
    ) -> [Option<CompressedMatrix<F>>; 6] {
        let mut traces = compressions
            .spans()
            .map(|(span, height)| blake3::compression_trace(span, height, Some(&mut self.xor)));
        let head = traces.next();
        let tail = traces.next();
        let remainder = traces.next();
        let [initial, xor, mask] = self.providers();
        [head, tail, remainder, Some(initial), Some(xor), Some(mask)]
    }
    fn native_sources<B: blake3::NativeWitnessWriter>(
        mut self,
        plan: NativeCompressions<'_>,
        writer: &B,
    ) -> Result<Vec<(String, prover_core::engine::raw::BackendTrace<B::Resident>)>, &'static str>
    {
        let mut traces = writer
            .compressions(plan.tuples, plan.layout, &mut self.xor)?
            .into_iter()
            .map(|(name, trace)| (name.to_owned(), trace))
            .collect::<Vec<_>>();
        traces.extend(
            [BlakeAir::Initial, BlakeAir::Xor, BlakeAir::Mask]
                .into_iter()
                .zip(writer.providers(self)?)
                .map(|(kind, rows)| (kind.name(), rows)),
        );
        Ok(traces)
    }
    fn finish(mut self, compressions: &[(CompressionInput, u32)]) -> [CompressedMatrix<F>; 4] {
        let compression = blake3::compression_trace(
            compressions,
            padded(compressions.len()),
            Some(&mut self.xor),
        );
        let xor_trace = self.xor.trace::<F>();
        let mask_trace = self.masks.trace::<F>();
        [
            compression,
            zero(self.constants.into_iter().flatten().collect(), 2, CONSTANT_HEIGHT),
            zero(xor_trace.values, XOR_TABLE_WIDTH, XOR_TABLE_HEIGHT),
            zero(mask_trace.values, MASK_TABLE_WIDTH, MASK_TABLE_HEIGHT),
        ]
    }
}

impl BlakeRecord {
    fn ends(&self) -> [usize; 4] {
        [self.blocks.len(), self.direct.len(), self.transcript_blocks.len(), self.merges.len()]
    }

    fn source(&self, kind: usize, index: usize) -> &CompressionInput {
        match kind {
            0 => &self.blocks[index].input,
            1 => &self.direct[index].input,
            2 => &self.transcript_blocks[index].input,
            3 => &self.merges[index].input,
            _ => unreachable!(),
        }
    }

    pub(crate) fn presort_inputs(&mut self) {
        let end = self.ends();
        let mut order = Vec::with_capacity(end.iter().sum());
        for (kind, &len) in end.iter().enumerate() {
            assert!(len <= 1 << 30);
            order.extend((0..len).map(|i| ((i << 2) | kind) as u32));
        }
        order.par_sort_unstable_by(|&a, &b| {
            self.source(a as usize & 3, a as usize >> 2)
                .cmp(self.source(b as usize & 3, b as usize >> 2))
        });
        let mut reduced: Vec<(u32, u32)> = Vec::new();
        let key = |id: u32| self.source(id as usize & 3, id as usize >> 2);
        for id in order {
            if let Some((_, count)) =
                reduced.last_mut().filter(|(previous, _)| key(*previous) == key(id))
            {
                *count = count.checked_add(1).expect("BLAKE request count overflow");
            } else {
                reduced.push((id, 1));
            }
        }
        self.runs = vec![SortedInputs { start: [0; 4], end, order: reduced }];
    }

    fn merge_compressions<'a>(
        records: impl IntoIterator<Item = &'a Self>,
    ) -> Vec<(CompressionInput, u32)> {
        let mut pending = Vec::new();
        let mut runs = Vec::new();
        for record in records {
            let mut previous = [0; 4];
            for run in &record.runs {
                for k in 0..4 {
                    pending.extend((previous[k]..run.start[k]).map(|i| record.source(k, i)));
                }
                if !run.order.is_empty() {
                    runs.push(CompressionRun::Indexed(record, run));
                }
                previous = run.end;
            }
            for (k, end) in record.ends().into_iter().enumerate() {
                pending.extend((previous[k]..end).map(|i| record.source(k, i)));
            }
        }
        if !pending.is_empty() {
            pending.par_sort_unstable();
            runs.push(CompressionRun::Pending(pending));
        }
        let Some(longest) = runs.iter().max_by_key(|run| run.len()) else { return Vec::new() };
        // Partition by tuple key so a duplicate can never cross a worker boundary.
        let block = longest.len().div_ceil(32).max(2048);
        let mut bounds =
            (block..longest.len()).step_by(block).map(|at| longest.get(at).0).collect::<Vec<_>>();
        bounds.dedup();
        (0..=bounds.len())
            .into_par_iter()
            .flat_map_iter(|partition| {
                let mut heap = std::collections::BinaryHeap::with_capacity(runs.len());
                let upper_bound = bounds.get(partition).copied();
                for (run_index, run) in runs.iter().enumerate() {
                    let start = partition.checked_sub(1).map_or(0, |i| run.lower_bound(bounds[i]));
                    if start == run.len() {
                        continue;
                    }
                    let (key, count) = run.get(start);
                    if upper_bound.is_none_or(|bound| key < bound) {
                        heap.push(std::cmp::Reverse((key, run_index, start, count)));
                    }
                }
                let mut output: Vec<(CompressionInput, u32)> = Vec::new();
                // Replacing the head in place takes one sift. Pop the run
                // only when it has no more keys in this partition.
                while let Some(mut head) = heap.peek_mut() {
                    let std::cmp::Reverse((key, run_index, cursor, count)) = *head;
                    if let Some((_, total)) =
                        output.last_mut().filter(|(previous, _)| previous == key)
                    {
                        *total = total.checked_add(count).expect("BLAKE request count overflow");
                    } else {
                        output.push((*key, count));
                    }
                    if cursor + 1 < runs[run_index].len() {
                        let (key, count) = runs[run_index].get(cursor + 1);
                        if upper_bound.is_none_or(|bound| key < bound) {
                            *head = std::cmp::Reverse((key, run_index, cursor + 1, count));
                            continue;
                        }
                    }
                    std::collections::binary_heap::PeekMut::pop(head);
                }
                output
            })
            .collect()
    }

    pub(crate) fn owned_bytes(&self) -> usize {
        use pcs::whir::whir_types::vector_owned_bytes as v;
        // Compact GPU preparation never materializes the optional CPU matrices.
        assert!(self.traces.get().is_none());
        v(&self.runs, |run| v(&run.order, |_| 0))
            + v(&self.blocks, |_| 0)
            + v(&self.transcript_blocks, |_| 0)
            + v(&self.merges, |_| 0)
            + v(&self.direct, |_| 0)
            + v(&self.encoding_xor, |_| 0)
            + self.layout.get().map_or(0, |l| v(&l.compressions, |_| 0))
    }
    fn direct_contexts(&self) -> [u32; 16] {
        let mut counts = [0u32; 16];
        for d in &self.direct {
            if d.input.flags & 1 != 0 {
                counts[d.purpose as usize] += 1;
            }
        }
        counts
    }
    pub fn sources<'a>(&'a self, proofs: &[RecursionProofRecord]) -> BlakeSources<'a> {
        BlakeSources { layout: self.layout(proofs) }
    }
    pub(crate) fn purpose_census(&self) -> Vec<(String, u64)> {
        let mut out = Vec::new();
        for purpose in BlakePurpose::ALL {
            let mut requests = 0u64;
            let mut count = 0u64;
            let mut unique = std::collections::BTreeSet::new();
            for b in self.blocks.iter().filter(|b| b.scope[1] == purpose as u32) {
                requests += u64::from(b.offset == 0);
                count += 1;
                unique.insert(b.input);
            }
            for b in self.merges.iter().filter(|b| b.scope[1] == purpose as u32) {
                count += 1;
                unique.insert(b.input);
            }
            for b in self.direct.iter().filter(|b| b.purpose == purpose) {
                requests += u64::from(b.first && b.input.counter == 0);
                count += 1;
                unique.insert(b.input);
            }
            if purpose == BlakePurpose::Transcript {
                for b in &self.transcript_blocks {
                    requests += u64::from(b.block_idx == 0);
                    count += 1;
                    unique.insert(b.input);
                }
            }
            let domain = purpose.context().rsplit(' ').next().unwrap();
            let parents =
                self.merges.iter().filter(|b| b.scope[1] == purpose as u32).count() as u64;
            for (metric, value) in [
                ("hash_requests", requests),
                ("data_compressions", count - parents),
                ("parent_compressions", parents),
                ("compression_requests", count),
                ("unique_compressions", unique.len() as u64),
            ] {
                out.push((format!("blake.{domain}.{metric}"), value));
            }
        }
        out
    }
    pub fn record_xor(&mut self, a: u8, b: u8, projection: usize, count: u32) {
        debug_assert!(self.layout.get().is_none(), "encoding registered after BLAKE admission");
        debug_assert!(
            b == 0 && matches!(projection, 0 | 2),
            "encoding uses byte/high7 projections"
        );
        let total = &mut self.encoding_xor[usize::from(a)][projection / 2];
        *total = total.checked_add(count).expect("encoding XOR count overflow");
    }
    pub fn record_canonical(&mut self, value: F) {
        for (i, byte) in value.as_canonical_u32().to_le_bytes().into_iter().enumerate() {
            self.record_xor(byte, 0, if i == 3 { 2 } else { 0 }, 1);
        }
    }
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
            && self.transcript_blocks.is_empty()
            && self.direct.is_empty()
            && self.merges.is_empty()
            && self.encoding_xor.iter().all(|counts| *counts == [0; 2])
    }
    pub fn append(&mut self, mut other: Self) {
        if other.blocks.is_empty()
            && other.transcript_blocks.is_empty()
            && other.direct.is_empty()
            && other.merges.is_empty()
            && other.encoding_xor.iter().all(|counts| *counts == [0; 2])
        {
            return;
        }
        debug_assert!(
            self.layout.get().is_none() && self.traces.get().is_none(),
            "append after BLAKE admission"
        );
        for (into, from) in self.encoding_xor.iter_mut().zip(other.encoding_xor) {
            for (into, from) in into.iter_mut().zip(from) {
                *into = into.checked_add(from).expect("encoding XOR count overflow");
            }
        }
        let base = self.ends();
        for mut run in other.runs {
            for (k, &offset) in base.iter().enumerate() {
                run.start[k] += offset;
                run.end[k] += offset;
            }
            self.runs.push(run);
        }
        self.blocks.append(&mut other.blocks);
        self.transcript_blocks.append(&mut other.transcript_blocks);
        self.direct.append(&mut other.direct);
        self.merges.append(&mut other.merges);
    }
    /// Merkle's AIR owns input ranges, counter, initial state and block chaining.
    /// Only the complete compression tuple is shared with the provider.
    pub(crate) fn record_compression(
        &mut self,
        purpose: BlakePurpose,
        first: bool,
        input: CompressionInput,
    ) {
        debug_assert!(self.layout.get().is_none(), "compression registered after BLAKE admission");
        self.direct.push(DirectCompression { purpose, first, input });
    }
    pub fn record_merge(&mut self, source: MergeSource) {
        debug_assert!(self.layout.get().is_none(), "merge registered after BLAKE admission");
        self.merges.push(source);
    }
    pub fn record_hash(
        &mut self,
        proof_idx: usize,
        request_idx: usize,
        purpose: BlakePurpose,
        message: &[u8],
    ) -> [u8; 32] {
        debug_assert!(self.layout.get().is_none(), "hash registered after BLAKE admission");
        let p = purpose;
        let scope = if purpose == BlakePurpose::Transcript {
            [proof_idx as u32, purpose as u32, 1, request_idx as u32, 0, 0, 0, 0, 0]
        } else {
            [proof_idx as u32, purpose as u32, 2, request_idx as u32, 0, 0, 0, 0, 0]
        };
        self.record_scoped_hash(scope, p, message)
    }
    pub fn record_scoped_hash(
        &mut self,
        scope: Scope<u32>,
        purpose: Purpose,
        message: &[u8],
    ) -> [u8; 32] {
        debug_assert!(self.layout.get().is_none(), "hash registered after BLAKE admission");
        visit_message(purpose, message, |event| match event {
            Event::Data { offset, input, output } => {
                if scope[2] == 1 {
                    self.transcript_blocks.push(TranscriptBlock {
                        proof_idx: scope[0] as usize,
                        flush_idx: scope[3] as usize,
                        block_idx: offset as usize / 64,
                        input,
                        output,
                    });
                } else {
                    self.blocks.push(BlockSource {
                        scope,
                        length: message.len() as u32,
                        offset,
                        input,
                        output,
                    });
                }
            }
            Event::Merge { start, count, root, input, output } => self.merges.push(MergeSource {
                scope,
                start,
                count,
                root_length: root.then_some(message.len() as u32),
                input,
                output,
            }),
        })
    }
    pub fn record_transcript(&mut self, proof_idx: usize, record: &BlakeTranscriptRecord) {
        for (i, flush) in record.flushes.iter().enumerate() {
            let result =
                self.record_hash(proof_idx, i, BlakePurpose::Transcript, &record.flush_input(i));
            debug_assert_eq!(result, flush.digest, "native BLAKE transcript mismatch");
        }
    }
    fn layout(&self, proofs: &[RecursionProofRecord]) -> &BlakeLayout {
        self.layout.get_or_init(|| {
            let compressions = Self::merge_compressions([self]);
            let (state_rows, input_rows) = proofs
                .iter()
                .map(|p| transcript_row_counts(&p.transcript))
                .fold((0, 0), |(sn, input), (next_s, next_i)| (sn + next_s, input + next_i));
            BlakeLayout {
                heights: [
                    padded(compressions.len()),
                    padded(self.blocks.len()),
                    CONSTANT_HEIGHT,
                    XOR_TABLE_HEIGHT,
                    MASK_TABLE_HEIGHT,
                    padded(state_rows),
                    padded(input_rows),
                    padded(self.merges.len()),
                ],
                compressions,
            }
        })
    }
    /// CPU materialization and independent GPU row-oracle boundary. GPU
    /// production consumes `sources` and must not call this matrix builder.
    pub fn take_trace(
        &self,
        kind: BlakeAir,
        proofs: &[RecursionProofRecord],
    ) -> CompressedMatrix<F> {
        let cache = self.traces.get_or_init(|| self.build_traces(proofs));
        assert!(!cache.native, "native BLAKE trace owner");
        cache.matrices[kind.index()]
            .lock()
            .expect("BLAKE trace ownership lock")
            .take()
            .expect("BLAKE trace consumed twice")
    }
    pub fn queue_compression(
        self,
        collect_bytes: bool,
    ) -> (CompressedMatrix<F>, Option<rv64::byte::ByteCounts>) {
        use rv64::{
            byte::{ByteCounts, ByteLookupEvent},
            ByteOpcode,
        };

        let layout = self.layout(&[]);
        let mut xor = collect_bytes.then(XorByteCounts::default);
        let compression =
            blake3::compression_trace(&layout.compressions, layout.heights[0], xor.as_mut());
        let Some(xor) = xor else { return (compression, None) };
        let mut counts = ByteCounts::default();
        xor.visit(|a, b, projection, count| {
            let z = a ^ b;
            let (op, high, low) = match projection {
                0 => (ByteOpcode::XOR, z, 0),
                1 => (ByteOpcode::XorSplit4, z >> 4, z & 15),
                2 => (ByteOpcode::XorSplit7, z >> 7, z & 127),
                _ => unreachable!(),
            };
            counts.add_count(ByteLookupEvent::new(op, u16::from(high), low, a, b), count);
        });
        (compression, Some(counts))
    }
    fn build_traces(&self, proofs: &[RecursionProofRecord]) -> BlakeTraceCache {
        let layout = self.layout(proofs);
        let mut demand = BlakeDemand::default();
        let [block, state, input, merge] = self.private_traces(proofs, &mut demand);
        let [compression, initial, xor, mask] = demand.finish(&layout.compressions);
        let matrices = [
            Some(compression),
            Some(block),
            Some(initial),
            Some(xor),
            Some(mask),
            Some(state),
            Some(input),
            Some(merge),
            None,
            None,
        ];
        BlakeTraceCache { native: false, matrices: matrices.map(Mutex::new) }
    }

    pub(crate) fn hart_rows(
        &self,
        kind: BlakeAir,
        span: usize,
        proofs: &[RecursionProofRecord],
        seal: bool,
    ) -> usize {
        let layout = self.layout(proofs);
        if matches!(kind, BlakeAir::Compression) {
            prover_core::schema::compression::Layout::new(layout.compressions.len(), seal).heights
                [span]
        } else {
            layout.heights[kind.index()]
        }
    }

    pub(crate) fn take_native_trace(
        &self,
        kind: BlakeAir,
        span: usize,
        proofs: &[RecursionProofRecord],
        seal: bool,
    ) -> CompressedMatrix<F> {
        let cache = self.traces.get_or_init(|| {
            let mut demand = BlakeDemand::default();
            let [block, state, input, merge] = self.private_traces(proofs, &mut demand);
            let [head, tail, remainder, initial, xor, mask] =
                demand.finish_native(self.sources(proofs).native_compressions(seal));
            BlakeTraceCache {
                native: true,
                matrices: [
                    head,
                    Some(block),
                    initial,
                    xor,
                    mask,
                    Some(state),
                    Some(input),
                    Some(merge),
                    tail,
                    remainder,
                ]
                .map(Mutex::new),
            }
        });
        assert!(cache.native, "native BLAKE trace owner");
        cache.matrices[if span == 0 { kind.index() } else { 7 + span }]
            .lock()
            .unwrap()
            .take()
            .expect("native BLAKE source consumed twice or absent")
    }

    pub(crate) fn stage_native<B: blake3::NativeWitnessWriter>(
        &self,
        proofs: &[RecursionProofRecord],
        rows: ControllerRows,
        seal: bool,
        writer: &B,
    ) -> Result<Vec<(String, prover_core::engine::raw::BackendTrace<B::Resident>)>, &'static str>
    {
        if self.is_empty() {
            return Ok(Vec::new());
        }
        let mut demand = BlakeDemand::default();
        let private = writer.controllers(
            vec![self.controller_sources(rows, &mut demand)],
            None,
            &mut demand,
        )?;
        let mut traces =
            demand.native_sources(self.sources(proofs).native_compressions(seal), writer)?;
        traces.extend(
            [
                BlakeAir::Block,
                BlakeAir::TranscriptState,
                BlakeAir::TranscriptInput,
                BlakeAir::Merge,
            ]
            .into_iter()
            .zip(private)
            .map(|(kind, rows)| (kind.name(), rows)),
        );
        Ok(traces)
    }

    pub(crate) fn controller_rows(&self, proofs: &[RecursionProofRecord]) -> ControllerRows {
        let (mut state, mut input) = (Vec::new(), Vec::new());
        for proof in proofs {
            transcript_sources(
                proof.proof_idx,
                &proof.transcript,
                &self.transcript_blocks,
                |row| state.push(row),
                |row| input.push(row),
            );
        }
        ControllerRows { state, input }
    }

    fn controller_sources(
        &self,
        rows: ControllerRows,
        demand: &mut BlakeDemand,
    ) -> ControllerSources<'_> {
        for (p, n) in self.direct_contexts().into_iter().enumerate() {
            demand.constants[p][0] += F::from_canonical_u32(n);
        }
        for (byte, counts) in self.encoding_xor.iter().enumerate() {
            for (index, &count) in counts.iter().enumerate() {
                demand.xor.record_count(byte as u8, 0, 2 * index, count);
            }
        }
        let ControllerRows { state, input } = rows;
        ControllerSources { blocks: &self.blocks, state, input, merges: &self.merges }
    }

    fn private_traces(
        &self,
        proofs: &[RecursionProofRecord],
        demand: &mut BlakeDemand,
    ) -> [CompressedMatrix<F>; 4] {
        controllers::cpu(self.controller_sources(self.controller_rows(proofs), demand), demand)
    }
}

pub(crate) struct ControllerRows {
    state: Vec<TranscriptStateSource>,
    input: Vec<TranscriptInputSource>,
}
impl ControllerRows {
    pub(crate) fn owned_bytes(&self) -> usize {
        self.state.capacity() * std::mem::size_of::<TranscriptStateSource>()
            + self.input.capacity() * std::mem::size_of::<TranscriptInputSource>()
    }
}

/// Private tables are built with each record's local proof IDs. Only the
/// deterministic compression tuples and finite demand cross record boundaries.
pub(crate) struct RegionalBlake {
    demand: BlakeDemand,
    compressions: Vec<(CompressionInput, u32)>,
    shape: prover_core::schema::compression::Layout,
}
impl RegionalBlake {
    pub(crate) fn new(records: &[RecursionRecord]) -> Self {
        let compressions = BlakeRecord::merge_compressions(records.iter().map(|r| &r.blake));
        let shape = prover_core::schema::compression::Layout::new(compressions.len(), false);
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_BRIDGE_BLAKE_LAYOUT live={} padded={:?}",
                compressions.len(),
                shape.heights
            );
        }
        Self { demand: BlakeDemand::default(), compressions, shape }
    }
    pub(crate) fn compression_rows(&self, span: usize) -> usize {
        self.shape.heights[span]
    }
    pub(crate) fn owned_bytes(&self) -> usize {
        self.compressions.capacity() * std::mem::size_of::<(CompressionInput, u32)>()
    }
    pub(crate) fn private_rows(record: &RecursionRecord, kind: BlakeAir) -> usize {
        let rows = match kind {
            BlakeAir::Block => record.blake.blocks.len(),
            BlakeAir::Merge => record.blake.merges.len(),
            BlakeAir::TranscriptState => {
                record.proof_records.iter().map(|p| transcript_row_counts(&p.transcript).0).sum()
            }
            BlakeAir::TranscriptInput => {
                record.proof_records.iter().map(|p| transcript_row_counts(&p.transcript).1).sum()
            }
            _ => unreachable!("regional private BLAKE kind"),
        };
        padded(rows)
    }
    pub(crate) fn private_with<B: blake3::NativeWitnessWriter>(
        &mut self,
        records: &[RecursionRecord],
        rows: Vec<ControllerRows>,
        placement: blake3::controllers::Placement<'_>,
        writer: &B,
    ) -> Result<[prover_core::engine::raw::BackendTrace<B::Resident>; 4], &'static str> {
        let sources = records
            .iter()
            .zip(rows)
            .map(|(record, rows)| record.blake.controller_sources(rows, &mut self.demand))
            .collect();
        writer.controllers(sources, Some(placement), &mut self.demand)
    }
    pub(crate) fn padding(&mut self, kind: BlakeAir, rows: usize) {
        if matches!(kind, BlakeAir::Merge) {
            self.demand.add_merge_padding(rows);
            return;
        }
        let counts = match kind {
            BlakeAir::Block => [rows, 0, 0],
            BlakeAir::TranscriptState => [0, rows, 0],
            BlakeAir::TranscriptInput => [0, 0, rows],
            _ => unreachable!("regional padding belongs to private BLAKE tables"),
        };
        self.demand.add_private_padding(counts[0], counts[1], counts[2]);
    }
    pub(crate) fn merkle_padding(&mut self, rows: usize) {
        for (projection, count) in crate::chips::transcript::merkle_path::trace::padding_xor(rows) {
            self.demand.xor.record_count(0, 0, projection, count);
        }
    }
    pub(crate) fn finish_with<B: blake3::NativeWitnessWriter>(
        self,
        writer: &B,
    ) -> Result<Vec<(String, prover_core::engine::raw::BackendTrace<B::Resident>)>, &'static str>
    {
        self.demand.native_sources(
            NativeCompressions { tuples: &self.compressions, layout: self.shape },
            writer,
        )
    }
}
#[derive(Debug, Clone, Copy)]
#[repr(usize)]
pub enum BlakeAir {
    Compression,
    Block,
    Initial,
    Xor,
    Mask,
    TranscriptState,
    TranscriptInput,
    Merge,
}
impl BlakeAir {
    fn index(self) -> usize {
        self as usize
    }

    pub fn fixed_num_rows(&self) -> Option<usize> {
        match self {
            Self::Initial => Some(CONSTANT_HEIGHT),
            Self::Xor => Some(XOR_TABLE_HEIGHT),
            Self::Mask => Some(MASK_TABLE_HEIGHT),
            _ => None,
        }
    }
    pub fn fixed_trace(&self) -> Option<CompressedMatrix<F>> {
        let m = match self {
            Self::Initial => constant_trace(),
            Self::Xor => xor_fixed_trace(),
            Self::Mask => mask_fixed_trace(),
            _ => return None,
        };
        let h = m.height();
        let width = m.width;
        Some(CompressedMatrix::new(m, PaddingRow::Zero { width }, h))
    }
    pub const ALL: [Self; 8] = [
        Self::Compression,
        Self::Block,
        Self::Initial,
        Self::Xor,
        Self::Mask,
        Self::TranscriptState,
        Self::TranscriptInput,
        Self::Merge,
    ];
}
macro_rules! dispatch {
    ($self:expr,$air:ident=>$body:expr) => {
        match $self {
            BlakeAir::Compression => {
                let $air = blake3::CompressionAir {
                    xor: BLAKE_BUSES.xor,
                    schema: BLAKE_BUSES.compression,
                };
                $body
            }
            BlakeAir::Block => {
                let $air = BlockAir { buses: BLOCK_BUSES };
                $body
            }
            BlakeAir::Initial => {
                let $air = ConstantsAir { buses: BLAKE_BUSES };
                $body
            }
            BlakeAir::Merge => {
                let $air = MergeAir { buses: BLAKE_BUSES };
                $body
            }
            BlakeAir::Xor => {
                let $air = XorByteTableAir { xor_buses: BLAKE_BUSES.xor };
                $body
            }
            BlakeAir::Mask => {
                let $air = ByteMaskAir { buses: TRANSCRIPT_BUSES.sampler };
                $body
            }
            BlakeAir::TranscriptState => {
                let $air = TranscriptStateAir { buses: TRANSCRIPT_BUSES };
                $body
            }
            BlakeAir::TranscriptInput => {
                let $air = TranscriptInputAir { buses: TRANSCRIPT_BUSES };
                $body
            }
        }
    };
}
impl BaseAir<F> for BlakeAir {
    fn width(&self) -> usize {
        dispatch!(self,a=>BaseAir::<F>::width(&a))
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for BlakeAir {
    fn width(&self) -> usize {
        BaseAir::<F>::width(self)
    }
    fn num_public_values(&self) -> usize {
        ::protocol::RECURSION_NUM_PV_ELTS
    }
    fn finite_lookup_provider(&self) -> Option<prover_core::ir::air::FiniteLookupProvider> {
        dispatch!(self,a=>NativeAir::<AB>::finite_lookup_provider(&a))
    }

    fn required_max_beta_power(&self) -> usize {
        dispatch!(self,a=>NativeAir::<AB>::required_max_beta_power(&a))
    }
    fn build(&self, b: &mut AB) {
        dispatch!(self,a=>a.build(b))
    }
}
impl AirSchema<F> for BlakeAir {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Static(
            [
                StaticChip::Blake3Compression,
                StaticChip::Blake3Block,
                StaticChip::Blake3Constants,
                StaticChip::Blake3Xor,
                StaticChip::Blake3Mask,
                StaticChip::Blake3TranscriptState,
                StaticChip::Blake3TranscriptInput,
                StaticChip::Blake3Merge,
            ][self.index()],
        )
    }
    fn max_trace_log_height(&self) -> usize {
        if matches!(self, Self::Compression) {
            20
        } else {
            24
        }
    }
    fn preprocessed_width(&self) -> usize {
        match self {
            Self::Initial => CONSTANT_PREP_WIDTH,
            Self::Xor => XOR_TABLE_PREP_WIDTH,
            Self::Mask => MASK_TABLE_PREP_WIDTH,
            _ => 0,
        }
    }
}

impl RecursionAirRows for BlakeAir {
    fn num_rows(&self, record: &RecursionRecord) -> Option<usize> {
        Some(record.blake.layout(&record.proof_records).heights[self.index()])
    }

    fn preprocessed_num_rows(&self, _: &RecursionProgram<F>, _: usize) -> Option<usize> {
        self.fixed_num_rows()
    }

    fn generate_preprocessed_trace(&self, _: &RecursionProgram<F>) -> Option<CompressedMatrix<F>> {
        self.fixed_trace()
    }

    fn generate_trace(&self, record: &RecursionRecord) -> CompressedMatrix<F> {
        record.blake.take_trace(*self, &record.proof_records)
    }

    fn included(&self, record: &RecursionRecord) -> bool {
        !record.blake.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::borrow::BorrowMut;

    #[test]
    fn tuple_index_preserves_complete_native_identity_and_counts() {
        let mut record = BlakeRecord::default();
        let mut expected = std::collections::BTreeMap::<CompressionInput, u32>::new();
        for counter in [0, 1, 63, 64, 65, 65535, 65536, u32::MAX] {
            for flags in [64, 75] {
                for edge in 0..4u32 {
                    let input = CompressionInput {
                        cv: core::array::from_fn(|i| {
                            if i == 7 {
                                edge
                            } else {
                                u32::MAX.wrapping_sub(i as u32 * 0x1020304)
                            }
                        }),
                        block: core::array::from_fn(|i| {
                            if i == 15 {
                                edge ^ u32::MAX
                            } else {
                                i as u32 * 0x0f0f0f0f
                            }
                        }),
                        counter,
                        block_len: 64,
                        flags,
                    };
                    for _ in 0..edge + 1 {
                        record.record_compression(BlakePurpose::Node, false, input);
                        *expected.entry(input).or_default() += 1;
                    }
                }
            }
        }
        assert_eq!(record.layout(&[]).compressions, expected.into_iter().collect::<Vec<_>>());
    }

    #[test]
    fn parallel_witness_and_all_padding_counts_match_serial_oracle() {
        let mut record = BlakeRecord::default();
        for index in 0u32..600 {
            let mut message = [0u8; 64];
            message[..4].copy_from_slice(&(index / 2).to_le_bytes());
            message[8] = 255;
            record.record_hash(0, index as usize, BlakePurpose::Leaf, &message);
        }
        record.record_canonical(F::from_canonical_u32(0x7f000000));
        record.record_canonical(F::from_canonical_u32(0x01020304));
        let layout = record.layout(&[]);
        assert_eq!(layout.compressions.len(), 300);
        let cache = record.build_traces(&[]);
        let mut xor = XorByteCounts::default();
        let actual = cache.matrices[0].lock().unwrap();
        let actual = actual.as_ref().unwrap();
        for (index, (input, count)) in layout.compressions.iter().enumerate() {
            let mut expected = vec![F::zero(); blake3::WIDTH];
            blake3::populate(
                expected.as_mut_slice().borrow_mut(),
                input,
                F::from_canonical_u32(*count),
                |a, b, p| xor.record(a, b, p),
            );
            assert_eq!(actual.get_row(index), expected);
        }
        let mut pad = vec![F::zero(); blake3::WIDTH];
        blake3::populate(
            pad.as_mut_slice().borrow_mut(),
            &CompressionInput { cv: [0; 8], block: [0; 16], counter: 0, block_len: 0, flags: 0 },
            F::zero(),
            |a, b, p| xor.record_count(a, b, p, (layout.heights[0] - 300) as u32),
        );
        assert_eq!(actual.get_row(300), pad);
        let mut canonical = |value: u32| {
            for (index, byte) in value.to_le_bytes().into_iter().enumerate() {
                xor.record(byte, 0, if index == 3 { 2 } else { 0 });
            }
        };
        for source in &record.blocks {
            let end = source.offset + u32::from(source.input.block_len);
            for value in [source.offset, end, source.length] {
                canonical(value);
            }
        }
        canonical(0x7f000000);
        canonical(0x01020304);
        for source in &record.blocks {
            let end = source.offset + u32::from(source.input.block_len);
            let counter = (source.offset / 1024).to_le_bytes();
            let length_delta =
                if source.length > 1024 { source.length - 1025 } else { 1024 - source.length };
            for byte in source
                .input
                .block
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .chain(counter.into_iter().take(3))
                .chain((source.length - end).to_le_bytes())
                .chain(length_delta.to_le_bytes())
            {
                xor.record(byte, 0, 0);
            }
        }
        let block_padding = (layout.heights[1] - record.blocks.len()) as u32;
        xor.record_count(0, 0, 0, 84 * block_padding + 68 * layout.heights[6] as u32);
        xor.record_count(
            0,
            0,
            2,
            3 * block_padding + layout.heights[5] as u32 + 19 * layout.heights[6] as u32,
        );
        // The padding merge covers the first two chunks of the 21-bit domain.
        for word in [0u16, 0, 0, u16::MAX - 1] {
            for byte in word.to_le_bytes() {
                xor.record_count(byte, 0, 0, layout.heights[7] as u32);
            }
        }
        let table = cache.matrices[3].lock().unwrap();
        assert_eq!(table.as_ref().unwrap().main.values, xor.trace::<F>().values);
        let restored: BlakeRecord =
            bincode::deserialize(&bincode::serialize(&record).unwrap()).unwrap();
        assert_eq!(restored, record);
    }
}
