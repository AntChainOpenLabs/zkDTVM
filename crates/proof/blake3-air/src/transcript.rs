//! BLAKE3 transcript state and flush-input controllers. Rejected field
//! candidates are real state steps; only an accepted candidate ends an event.
use crate::{
    blake3::{
        chunk::{self, ChunkCols},
        tree::{Buses, Scope},
    },
    canonical::{eval_canonical_bytes, precompute_canonical_bytes, CanonicalBytesCols},
    sampler::{BlakeSampleAir, SampleCols, SamplerBuses},
};
use core::{borrow::Borrow, mem::size_of, ops::Deref};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use p3_matrix::Matrix;
use prover_core::{
    ir::air::{NativeAir, NativeAirBuilder, RowColumn},
    protocol::{
        blake3::Purpose,
        transcript::{BlakeTranscriptRecord, TranscriptAction},
    },
};

#[derive(Debug, Clone, Copy)]
pub struct TranscriptBuses {
    pub stream: Buses,
    pub sampler: SamplerBuses,
    pub state: u32,
    pub event: u32,
    pub flush: u32,
    pub input_chain: u32,
    pub input_reset: u32,
    pub endpoint: u32,
}
impl TranscriptBuses {
    fn denominator<AB: NativeAirBuilder>(
        &self,
        b: &AB,
        schema: u32,
        v: Vec<AB::VarMaybeExt>,
    ) -> AB::VarExt {
        self.stream.denominator(b, schema, v)
    }
}

#[repr(C)]
#[derive(Debug, Clone, AlignedBorrow)]
pub struct TranscriptStateCols<T> {
    pub sample: SampleCols<T>,
    pub proof_idx: T,
    pub step: T,
    pub tidx: T,
    pub active: T,
    pub first: T,
    pub last: T,
    pub flush: T,
    pub flush_idx: T,
    pub observation_count: T,
    pub observation_inverse: T,
    pub pending_field: T,
    pub have_seed: T,
    pub lanes: [T; 9],
    pub seed: [T; 16],
    pub next_lane: T,
    pub next_have_seed: T,
    pub next_seed: [T; 16],
}
pub const TRANSCRIPT_STATE_WIDTH: usize = size_of::<TranscriptStateCols<u8>>();
impl<T: AbstractField> TranscriptStateCols<T> {
    fn lane(&self) -> T {
        self.lanes.iter().enumerate().map(|(i, v)| v.clone() * T::from_canonical_usize(i)).sum()
    }
    fn state_values(&self, after: bool) -> Vec<T> {
        let mut v = vec![self.proof_idx.clone()];
        if after {
            v.extend([
                self.step.clone() + T::one(),
                self.tidx.clone() + self.observation_count.clone() + T::one()
                    - self.sample.reject.clone(),
                self.flush_idx.clone() + self.flush.clone(),
                self.next_lane.clone(),
                self.sample.reject.clone(),
                self.next_have_seed.clone(),
            ]);
            v.extend(self.next_seed.clone());
        } else {
            v.extend([
                self.step.clone(),
                self.tidx.clone(),
                self.flush_idx.clone(),
                self.lane(),
                self.pending_field.clone(),
                self.have_seed.clone(),
            ]);
            v.extend(self.seed.clone());
        }
        v
    }
    fn flush_values(&self) -> Vec<T> {
        let mut v = vec![
            self.proof_idx.clone(),
            self.flush_idx.clone(),
            self.tidx.clone(),
            self.have_seed.clone(),
            self.observation_count.clone(),
        ];
        v.extend(self.seed.clone());
        v.extend(self.next_seed.clone());
        v
    }
    pub fn event_values(&self) -> Vec<T> {
        vec![
            self.proof_idx.clone(),
            self.tidx.clone() + self.observation_count.clone(),
            T::two() - self.sample.is_field.clone(),
            self.sample.bits.clone(),
            self.sample.value.clone(),
        ]
    }
}
#[derive(Debug, Clone, Copy)]
pub struct TranscriptStateAir {
    pub buses: TranscriptBuses,
}
impl<F: Field> BaseAir<F> for TranscriptStateAir {
    fn width(&self) -> usize {
        TRANSCRIPT_STATE_WIDTH
    }
}
impl<AB: NativeAirBuilder> NativeAir<AB> for TranscriptStateAir
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        TRANSCRIPT_STATE_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        38
    }
    fn build(&self, b: &mut AB) {
        {
            BlakeSampleAir { buses: self.buses.sampler }.build(b);
            let q: &TranscriptStateCols<AB::VarMaybeExt> = b.main().borrow();
            let q = q.clone();
            for (schema, v) in [
                (self.buses.state, q.state_values(false)),
                (self.buses.state, q.state_values(true)),
                (self.buses.event, q.event_values()),
                (self.buses.flush, q.flush_values()),
            ] {
                let d = self.buses.denominator(b, schema, v);
                b.retain_precomputed(d);
            }
        }
        {
            let m = b.project_columns((0..TRANSCRIPT_STATE_WIDTH).map(RowColumn::Main));
            let row = m.row_slice(0);
            let q: &TranscriptStateCols<AB::VarMaybeExt> = row.deref().borrow();
            b.recv(q.active.clone() - q.first.clone());
            b.send(q.active.clone() - q.last.clone());
            b.send(q.active.clone() - q.sample.reject.clone());
            b.send(q.flush.clone());
        }
        {
            let m = b.project_columns((0..TRANSCRIPT_STATE_WIDTH).map(RowColumn::Main));
            let row = m.row_slice(0);
            let q: &TranscriptStateCols<AB::VarMaybeExt> = row.deref().borrow();
            let one = AB::one_maybe();
            for f in [
                &q.active,
                &q.first,
                &q.last,
                &q.flush,
                &q.have_seed,
                &q.next_have_seed,
                &q.pending_field,
            ]
            .into_iter()
            .chain(q.lanes.iter())
            {
                b.assert_zero(f.clone() * (f.clone() - one.clone()));
            }
            for f in [
                &q.first,
                &q.last,
                &q.flush,
                &q.have_seed,
                &q.next_have_seed,
                &q.pending_field,
                &q.sample.is_field,
            ] {
                b.assert_zero(f.clone() * (one.clone() - q.active.clone()));
            }
            b.assert_zero(q.pending_field.clone() * (one.clone() - q.sample.is_field.clone()));
            b.assert_zero(q.pending_field.clone() * q.observation_count.clone());
            b.assert_eq(q.lanes.iter().cloned().sum::<AB::VarMaybeExt>(), q.active.clone());
            let lane = q.lane();
            let eight = AB::VarMaybeExt::from(AB::F::from_canonical_u32(8));
            b.assert_zero(
                (q.active.clone() - q.have_seed.clone()) * (lane.clone() - eight.clone()),
            );
            b.assert_zero((one.clone() - q.flush.clone()) * q.lanes[8].clone());
            b.assert_zero((one.clone() - q.flush.clone()) * q.observation_count.clone());
            // Discarding a partially consumed seed requires an authenticated observation.
            b.assert_zero(
                (q.flush.clone() - q.lanes[8].clone())
                    * (q.observation_count.clone() * q.observation_inverse.clone() - one.clone()),
            );
            b.assert_eq(
                q.next_lane.clone(),
                (one.clone() - q.flush.clone()) * (lane + q.active.clone()) + q.flush.clone(),
            );
            b.assert_eq(
                q.next_have_seed.clone(),
                q.have_seed.clone() + q.flush.clone() * (one.clone() - q.have_seed.clone()),
            );
            b.assert_zero(q.last.clone() * q.sample.reject.clone());
            for v in [&q.step, &q.tidx, &q.flush_idx, &q.have_seed, &q.pending_field] {
                b.assert_zero(q.first.clone() * v.clone());
            }
            for i in 0..16 {
                b.assert_zero((q.active.clone() - q.have_seed.clone()) * q.seed[i].clone());
                b.assert_zero(
                    (one.clone() - q.flush.clone()) * (q.next_seed[i].clone() - q.seed[i].clone()),
                );
            }
            for pair in 0..2 {
                let selected = (0..8)
                    .map(|lane| {
                        let weight = (one.clone() - q.flush.clone()) * q.lanes[lane].clone()
                            + if lane == 0 { q.flush.clone() } else { AB::zero_maybe() };
                        weight * q.next_seed[15 - 2 * lane - pair].clone()
                    })
                    .sum::<AB::VarMaybeExt>();
                let raw = q.sample.raw[2 * pair + 1].clone()
                    + q.sample.raw[2 * pair].clone() * AB::F::from_canonical_u32(256);
                b.assert_zero(q.active.clone() * (raw - selected));
            }
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, AlignedBorrow)]
pub struct TranscriptInputCols<T> {
    pub fields: [CanonicalBytesCols<T>; 16],
    pub offset: CanonicalBytesCols<T>,
    pub end: CanonicalBytesCols<T>,
    pub length: CanonicalBytesCols<T>,
    pub position: ChunkCols<T>,
    pub proof_idx: T,
    pub flush_idx: T,
    /// Data rows and long-message return rows are disjoint.
    pub active: T,
    pub result: T,
    pub have_seed: T,
    pub seed_row: T,
    pub total_observations: T,
    pub processed: T,
    pub observe_start_tidx: T,
    pub observed: [T; 16],
    pub old_seed: [T; 16],
    pub before_h: [T; 16],
    pub after_h: [T; 16],
    pub first_message_limbs: [T; 16],
}
pub const TRANSCRIPT_INPUT_WIDTH: usize = size_of::<TranscriptInputCols<u8>>();
const INVERSE_BLOCK_BYTES: u32 = 0x7d040001;
const _: () = assert!(TRANSCRIPT_INPUT_WIDTH == 212);
impl<T: AbstractField> TranscriptInputCols<T> {
    fn block_idx(&self) -> T {
        self.offset.value() * T::from_canonical_u32(INVERSE_BLOCK_BYTES)
    }

    fn encoded_limb(&self, i: usize) -> T {
        let bytes = &self.fields[i / 2].bytes;
        bytes[2 * (i % 2)].clone() + bytes[2 * (i % 2) + 1].clone() * T::from_canonical_u16(256)
    }

    fn count(&self) -> T {
        self.observed.iter().cloned().sum()
    }
    fn slot(&self, i: usize) -> T {
        self.observed[i].clone() + if i < 8 { self.seed_row.clone() } else { T::zero() }
    }
    fn used(&self) -> T {
        self.count() * T::from_canonical_u8(4) + self.seed_row.clone() * T::from_canonical_u8(32)
    }
    pub fn scope(&self) -> Scope<T> {
        [
            self.proof_idx.clone(),
            T::from_canonical_u8(Purpose::Transcript as u8),
            T::one(),
            self.flush_idx.clone(),
            T::zero(),
            T::zero(),
            T::zero(),
            T::zero(),
            T::zero(),
        ]
    }
    fn chain_values(&self, after: bool, cv: bool) -> Vec<T> {
        let mut v = vec![
            self.proof_idx.clone(),
            self.flush_idx.clone(),
            self.block_idx() + if after { T::one() } else { T::zero() },
            self.have_seed.clone(),
            self.total_observations.clone(),
            self.processed.clone() + if after { self.count() } else { T::zero() },
            self.observe_start_tidx.clone(),
            self.length.value(),
        ];
        v.extend(self.old_seed.clone());
        if cv {
            v.extend(if after { self.after_h.clone() } else { self.before_h.clone() });
        }
        v
    }
    fn flush_values(&self) -> Vec<T> {
        let mut v = vec![
            self.proof_idx.clone(),
            self.flush_idx.clone(),
            self.observe_start_tidx.clone(),
            self.have_seed.clone(),
            self.total_observations.clone(),
        ];
        v.extend(self.old_seed.clone());
        v.extend(self.after_h.clone());
        v
    }
    fn endpoint_values(&self) -> Vec<T> {
        self.scope()
            .into_iter()
            .chain([
                self.length.value(),
                self.observe_start_tidx.clone(),
                self.have_seed.clone(),
                self.total_observations.clone(),
            ])
            .chain(self.old_seed.clone())
            .collect()
    }
    fn result_values(&self) -> Vec<T> {
        self.scope().into_iter().chain([self.length.value()]).chain(self.after_h.clone()).collect()
    }
    fn compression_values(&self) -> Vec<T> {
        self.before_h
            .iter()
            .cloned()
            .chain(self.first_message_limbs.clone())
            .chain((16..32).map(|i| self.encoded_limb(i)))
            .chain(self.position.counter_limbs())
            .chain([self.used(), self.position.flags(self.active.clone())])
            .chain(self.after_h.clone())
            .collect()
    }
}
#[derive(Debug, Clone, Copy)]
pub struct TranscriptInputAir {
    pub buses: TranscriptBuses,
}
impl<F: Field> BaseAir<F> for TranscriptInputAir {
    fn width(&self) -> usize {
        TRANSCRIPT_INPUT_WIDTH
    }
}
impl<AB: NativeAirBuilder> NativeAir<AB> for TranscriptInputAir
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        TRANSCRIPT_INPUT_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        69
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &TranscriptInputCols<AB::VarMaybeExt> = b.main().borrow();
            let q = q.clone();
            for field in q.fields.iter().chain([&q.offset, &q.end, &q.length]) {
                precompute_canonical_bytes(b, &field.bytes, self.buses.stream.xor);
            }
            chunk::precompute(b, &q.position, self.buses.stream.xor);
            for (schema, v) in [
                (self.buses.flush, q.flush_values()),
                (self.buses.input_chain, q.chain_values(false, true)),
                (self.buses.input_chain, q.chain_values(true, true)),
                (self.buses.stream.compression, q.compression_values()),
                (self.buses.input_reset, q.chain_values(false, false)),
                (self.buses.input_reset, q.chain_values(true, false)),
                (
                    self.buses.stream.context,
                    core::iter::once(AB::VarMaybeExt::from(AB::F::from_canonical_u8(
                        Purpose::Transcript as u8,
                    )))
                    .chain(q.before_h.clone())
                    .collect(),
                ),
                (
                    self.buses.stream.cv,
                    q.scope()
                        .into_iter()
                        .chain([q.position.chunk(), AB::one_maybe()])
                        .chain(q.after_h.clone())
                        .collect(),
                ),
                (
                    self.buses.stream.completion,
                    q.scope()
                        .into_iter()
                        .chain([q.length.value(), q.position.chunk() + AB::one_maybe()])
                        .collect(),
                ),
                (self.buses.stream.result, q.result_values()),
                (self.buses.endpoint, q.endpoint_values()),
                (self.buses.endpoint, q.endpoint_values()),
            ] {
                let d = self.buses.denominator(b, schema, v);
                b.retain_precomputed(d);
            }
            let mut index = q.observe_start_tidx.clone() + q.processed.clone();
            for i in 0..16 {
                let d = self.buses.denominator(
                    b,
                    self.buses.event,
                    vec![
                        q.proof_idx.clone(),
                        index.clone(),
                        AB::zero_maybe(),
                        AB::zero_maybe(),
                        q.fields[i].value(),
                    ],
                );
                b.retain_precomputed(d);
                index += q.observed[i].clone();
            }
        }
        {
            let m = b.project_columns((0..TRANSCRIPT_INPUT_WIDTH).map(RowColumn::Main));
            let row = m.row_slice(0);
            let q: &TranscriptInputCols<AB::VarMaybeExt> = row.deref().borrow();
            for _ in 0..4 * 19 + chunk::POSITION_LOOKUPS {
                b.recv(AB::one_maybe());
            }
            b.recv(q.position.short_root.clone() + q.result.clone());
            b.recv(q.active.clone() - q.position.chunk_start.clone());
            b.send(q.active.clone() - q.position.chunk_end.clone());
            b.recv(q.active.clone());
            b.recv(q.position.chunk_start.clone() - q.position.first.clone());
            b.send(q.position.chunk_end.clone() - q.position.last.clone());
            b.recv(q.position.chunk_start.clone());
            b.send(q.position.publish_cv.clone());
            b.send(q.position.completion.clone());
            b.recv(q.result.clone());
            b.send(q.position.completion.clone());
            b.recv(q.result.clone());
            for mult in &q.observed {
                b.send(mult.clone());
            }
        }
        {
            let m = b.project_columns((0..TRANSCRIPT_INPUT_WIDTH).map(RowColumn::Main));
            let row = m.row_slice(0);
            let q: &TranscriptInputCols<AB::VarMaybeExt> = row.deref().borrow();
            let one = AB::one_maybe();
            let live = q.active.clone() + q.result.clone();
            for field in q.fields.iter().chain([&q.offset, &q.end, &q.length]) {
                eval_canonical_bytes(b, &field.bytes, field.high_inverse.clone());
            }
            for f in [&q.active, &q.result, &live, &q.have_seed, &q.seed_row]
                .into_iter()
                .chain(q.observed.iter())
            {
                b.assert_zero(f.clone() * (f.clone() - one.clone()));
            }
            b.assert_zero(q.have_seed.clone() * (one.clone() - live.clone()));
            b.assert_eq(q.seed_row.clone(), q.position.first.clone() * q.have_seed.clone());
            b.assert_zero(q.position.first.clone() * q.processed.clone());
            b.assert_zero(q.result.clone() * q.block_idx());
            b.assert_zero(
                live.clone()
                    * (q.length.value()
                        - q.total_observations.clone() * AB::F::from_canonical_u8(4)
                        - q.have_seed.clone() * AB::F::from_canonical_u8(32)),
            );
            b.assert_zero(
                (q.position.last.clone() + q.result.clone())
                    * (q.processed.clone() + q.count() - q.total_observations.clone()),
            );
            chunk::eval(
                b,
                &q.position,
                q.active.clone(),
                &q.offset,
                &q.end,
                &q.length,
                q.used(),
                q.slot(0),
            );
            for i in 0..16 {
                let used = q.slot(i);
                b.assert_zero(used.clone() * (used.clone() - one.clone()));
                b.assert_zero(used.clone() * (one.clone() - q.active.clone()));
                if i < 15 {
                    b.assert_zero(q.slot(i + 1) * (one.clone() - used));
                }
                b.assert_zero((one.clone() - q.observed[i].clone()) * q.fields[i].value());
                if i < 8 {
                    for j in 0..2 {
                        let limb = 2 * i + j;
                        let seed = q.seed_row.clone() * q.old_seed[limb].clone();
                        b.assert_eq(
                            q.first_message_limbs[limb].clone(),
                            q.encoded_limb(limb) + seed,
                        );
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TranscriptBlock {
    pub proof_idx: usize,
    pub flush_idx: usize,
    pub block_idx: usize,
    pub input: crate::blake3::CompressionInput,
    pub output: [u32; 8],
}

fn digest_fields<F: Field>(digest: &[u8; 32]) -> [F; 16] {
    core::array::from_fn(|i| {
        F::from_canonical_u16(u16::from_le_bytes([digest[2 * i], digest[2 * i + 1]]))
    })
}

fn state_rows(record: &BlakeTranscriptRecord) -> usize {
    assert!(
        record.events.last().is_none_or(|e| !matches!(e.action, TranscriptAction::Observe(_))),
        "complete transcript cannot end with unflushed observations"
    );
    record.events.iter().map(|e| e.candidates.len()).sum()
}

fn flush_geometry(observations: usize, seeded: bool) -> (usize, usize, bool) {
    let length = 4 * observations + if seeded { 32 } else { 0 };
    (length, length.div_ceil(64).max(1), length > 1024)
}

/// Physical row counts, before controller-wide compressed padding.
pub fn transcript_row_counts(record: &BlakeTranscriptRecord) -> (usize, usize) {
    let input = record
        .flushes
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let (_, blocks, result) = flush_geometry(f.observations.len(), i > 0);
            blocks + usize::from(result)
        })
        .sum();
    (state_rows(record), input)
}

pub(crate) fn populate_state<F: PrimeField32>(
    q: &mut TranscriptStateCols<F>,
    source: &TranscriptStateSource,
) {
    q.sample.populate(source.raw, source.bits);
    q.proof_idx = F::from_canonical_usize(source.proof_idx);
    q.step = F::from_canonical_usize(source.step);
    q.tidx = F::from_canonical_usize(source.tidx);
    q.active = F::one();
    q.first = F::from_bool(source.step == 0);
    q.last = F::from_bool(source.last);
    q.flush = F::from_bool(source.flush);
    q.flush_idx = F::from_canonical_usize(source.flush_idx);
    q.observation_count = F::from_canonical_usize(source.observation_count);
    q.observation_inverse = q.observation_count.try_inverse().unwrap_or(F::zero());
    q.pending_field = F::from_bool(source.pending_field);
    q.have_seed = F::from_bool(source.have_seed);
    q.lanes[source.lane] = F::one();
    q.seed = digest_fields(&source.seed);
    q.next_lane = F::from_canonical_usize(source.next_lane);
    q.next_have_seed = F::from_bool(source.next_have_seed);
    q.next_seed = digest_fields(&source.next_seed);
}

pub(crate) fn populate_input<F: PrimeField32>(
    q: &mut TranscriptInputCols<F>,
    source: &TranscriptInputSource,
) {
    q.proof_idx = F::from_canonical_usize(source.proof_idx);
    q.flush_idx = F::from_canonical_usize(source.flush_idx);
    q.active = F::from_bool(!source.result);
    q.result = F::from_bool(source.result);
    q.length.populate(F::from_canonical_usize(source.length));
    if !source.result {
        q.position.populate(
            (source.block_idx * 64) as u32,
            source.end as u32,
            source.length as u32,
        );
    }
    q.have_seed = F::from_bool(source.have_seed);
    q.seed_row = F::from_bool(source.have_seed && source.block_idx == 0 && !source.result);
    q.total_observations = F::from_canonical_usize(source.total_observations);
    q.processed = F::from_canonical_usize(source.processed);
    q.old_seed = digest_fields(&source.old_seed);
    q.observe_start_tidx = F::from_canonical_usize(source.observe_start_tidx);
    q.before_h = digest_fields(&source.before_h);
    q.after_h = digest_fields(&source.after_h);
    q.offset.populate(F::from_canonical_usize(source.block_idx * 64));
    q.end.populate(F::from_canonical_usize(source.end));
    for i in 0..16 {
        q.observed[i] = F::from_bool(source.observed & (1 << i) != 0);
        q.fields[i].populate(F::from_canonical_u32(source.fields[i]));
    }
    for (limbs, word) in q.first_message_limbs.chunks_exact_mut(2).zip(source.first_message) {
        limbs[0] = F::from_canonical_u16(word as u16);
        limbs[1] = F::from_canonical_u16((word >> 16) as u16);
    }
}

/// Compact controller state preceding and following one native candidate.
/// Byte decomposition, inverses and mask witnesses are produced by the consumer.
#[derive(Clone, Debug)]
pub struct TranscriptStateSource {
    pub proof_idx: usize,
    pub step: usize,
    pub tidx: usize,
    pub last: bool,
    pub raw: u32,
    pub bits: Option<usize>,
    pub flush: bool,
    pub flush_idx: usize,
    pub observation_count: usize,
    pub pending_field: bool,
    pub have_seed: bool,
    pub lane: usize,
    pub seed: [u8; 32],
    pub next_lane: usize,
    pub next_have_seed: bool,
    pub next_seed: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct TranscriptInputSource {
    pub result: bool,
    pub length: usize,
    pub proof_idx: usize,
    pub flush_idx: usize,
    pub block_idx: usize,
    pub have_seed: bool,
    pub total_observations: usize,
    pub processed: usize,
    pub observe_start_tidx: usize,
    pub old_seed: [u8; 32],
    pub before_h: [u8; 32],
    pub after_h: [u8; 32],
    pub end: usize,
    pub observed: u16,
    pub fields: [u32; 16],
    pub first_message: [u32; 8],
}

/// Native event/candidate ordering and carry owner. This enumerates semantic
/// rows only; no field columns or polynomial matrices are allocated here.
pub fn transcript_sources(
    proof_idx: usize,
    record: &BlakeTranscriptRecord,
    blocks: &[TranscriptBlock],
    mut state: impl FnMut(TranscriptStateSource),
    mut input: impl FnMut(TranscriptInputSource),
) {
    let state_rows = state_rows(record);
    let (mut step, mut next_flush, mut lane, mut pending, mut before_tidx) = (0, 0, 8, 0, 0);
    let mut seed = [0u8; 32];
    let mut have_seed = false;
    for (tidx, event) in record.events.iter().enumerate() {
        if let TranscriptAction::Observe(_) = event.action {
            debug_assert!(event.candidates.is_empty());
            pending += 1;
            continue;
        }
        debug_assert!(!event.candidates.is_empty(), "sample must retain every candidate");
        for c in 0..event.candidates.len() {
            let mut q = TranscriptStateSource {
                proof_idx,
                step,
                tidx: before_tidx,
                last: step + 1 == state_rows,
                raw: 0,
                bits: None,
                flush: false,
                flush_idx: next_flush,
                observation_count: pending,
                pending_field: c != 0,
                have_seed,
                lane,
                seed,
                next_lane: 0,
                next_have_seed: false,
                next_seed: [0; 32],
            };
            debug_assert_eq!(before_tidx + pending, tidx);
            let candidate = record.candidates[event.candidates.start + c];
            if lane == 8 || pending != 0 {
                debug_assert_eq!(candidate.flush, next_flush);
                let flush = &record.flushes[next_flush];
                debug_assert_eq!(flush.event, tidx);
                debug_assert_eq!(flush.observations.len(), pending);
                if pending != 0 {
                    debug_assert_eq!(flush.observations.start, before_tidx);
                }
                seed = flush.digest;
                next_flush += 1;
                pending = 0;
                have_seed = true;
                lane = 0;
                q.flush = true;
            }
            debug_assert_eq!(candidate.flush + 1, next_flush);
            debug_assert_eq!(usize::from(candidate.lane), lane);
            q.raw = record.candidate_word(event.candidates.start + c);
            q.bits = match event.action {
                TranscriptAction::Bits { bits, .. } => Some(bits as usize),
                _ => None,
            };
            let rejected = q.bits.is_none()
                && q.raw & 0x7fffffff >= <prover_core::KoalaBear as PrimeField32>::ORDER_U32;
            debug_assert_eq!(
                rejected,
                c + 1 < event.candidates.len(),
                "native transcript candidate acceptance"
            );
            #[cfg(debug_assertions)]
            if !rejected {
                let expected = match event.action {
                    TranscriptAction::Field(v) | TranscriptAction::Bits { value: v, .. } => v,
                    _ => unreachable!(),
                };
                let value = q.bits.map_or(q.raw & 0x7fffffff, |bits| q.raw & ((1u32 << bits) - 1));
                debug_assert_eq!(value, expected);
            }
            before_tidx = tidx + usize::from(!rejected);
            lane += 1;
            q.next_lane = lane;
            q.next_have_seed = have_seed;
            q.next_seed = seed;
            state(q);
            step += 1;
        }
    }
    debug_assert_eq!(pending, 0);
    debug_assert_eq!(before_tidx, record.events.len());
    debug_assert_eq!(next_flush, record.flushes.len());
    let mut blocks = blocks.iter().filter(|b| b.proof_idx == proof_idx);
    for (flush_idx, flush) in record.flushes.iter().enumerate() {
        let seeded = flush_idx > 0;
        let (length, n, result) = flush_geometry(flush.observations.len(), seeded);
        let old_seed = if seeded { record.flushes[flush_idx - 1].digest } else { [0; 32] };
        let mut processed = 0;
        for block_idx in 0..n {
            let block = blocks.next().expect("native transcript compression source");
            debug_assert_eq!((block.flush_idx, block.block_idx), (flush_idx, block_idx));
            let start = block_idx * 64;
            let end = (start + 64).min(length);
            debug_assert_eq!(block.input.counter as usize, start / 1024);
            debug_assert_eq!(usize::from(block.input.block_len), end - start);
            let mut q = TranscriptInputSource {
                result: false,
                length,
                proof_idx,
                flush_idx,
                block_idx,
                have_seed: seeded,
                total_observations: flush.observations.len(),
                processed,
                observe_start_tidx: flush.event - flush.observations.len(),
                old_seed,
                before_h: core::array::from_fn(|i| block.input.cv[i / 4].to_le_bytes()[i % 4]),
                after_h: core::array::from_fn(|i| block.output[i / 4].to_le_bytes()[i % 4]),
                end,
                observed: 0,
                fields: [0; 16],
                first_message: core::array::from_fn(|i| block.input.block[i]),
            };
            if block_idx + 1 == n && !result {
                debug_assert_eq!(q.after_h, flush.digest);
            }
            for i in 0..16 {
                if !(seeded && block_idx == 0 && i < 8) && processed < flush.observations.len() {
                    let TranscriptAction::Observe(value) =
                        record.events[flush.observations.start + processed].action
                    else {
                        panic!("sample in flush input")
                    };
                    q.observed |= 1 << i;
                    q.fields[i] = value;
                    processed += 1;
                }
            }
            input(q);
        }
        if result {
            input(TranscriptInputSource {
                result: true,
                length,
                proof_idx,
                flush_idx,
                block_idx: 0,
                have_seed: seeded,
                total_observations: flush.observations.len(),
                processed,
                observe_start_tidx: flush.event - flush.observations.len(),
                old_seed,
                before_h: [0; 32],
                after_h: flush.digest,
                end: 0,
                observed: 0,
                fields: [0; 16],
                first_message: [0; 8],
            });
        }
        debug_assert_eq!(processed, flush.observations.len());
    }
    debug_assert!(blocks.next().is_none(), "unconsumed transcript compression");
}
