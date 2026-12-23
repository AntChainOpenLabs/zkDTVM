//! Native controller inputs and finite demand. The host retains semantic
//! records; each backend writes the current controller and provider columns.
use super::{
    chunk::ChunkCols,
    stream::{BlockCols, BLOCK_WIDTH},
    tree::{MergeCols, Scope, CONSTANT_HEIGHT, MERGE_WIDTH},
    CompressionInput,
};
use crate::{
    byte::{XorByteCounts, XOR_TABLE_HEIGHT, XOR_TABLE_WIDTH},
    canonical::CanonicalBytesCols,
    sampler::{ByteMaskCounts, MASK_TABLE_HEIGHT, MASK_TABLE_WIDTH},
    transcript::{
        populate_input, populate_state, TranscriptInputCols, TranscriptInputSource,
        TranscriptStateCols, TranscriptStateSource, TRANSCRIPT_INPUT_WIDTH, TRANSCRIPT_STATE_WIDTH,
    },
};
use core::borrow::{Borrow, BorrowMut};
use p3_field::{AbstractField, PrimeField32};
use p3_matrix::{
    compressed::{CompressedMatrix, PaddingRow},
    dense::RowMajorMatrix,
};
use prover_core::protocol::{blake3::Purpose, Val as F};
use serde::{Deserialize, Serialize};

use prover_core::engine::raw::HostTrace;
pub type Placement<'a> = [&'a prover_core::schema::virtual_prep::FamilyPlacement; 4];
pub const WIDTHS: [usize; 4] =
    [BLOCK_WIDTH, TRANSCRIPT_STATE_WIDTH, TRANSCRIPT_INPUT_WIDTH, MERGE_WIDTH];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockSource {
    pub scope: Scope<u32>,
    pub length: u32,
    pub offset: u32,
    pub input: CompressionInput,
    pub output: [u32; 8],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeSource {
    pub scope: Scope<u32>,
    pub start: u32,
    pub count: u32,
    pub root_length: Option<u32>,
    pub input: CompressionInput,
    pub output: [u32; 8],
}

pub struct Sources<'a> {
    pub blocks: &'a [BlockSource],
    pub state: Vec<TranscriptStateSource>,
    pub input: Vec<TranscriptInputSource>,
    pub merges: &'a [MergeSource],
}
impl Sources<'_> {
    pub fn len(&self, kind: usize) -> usize {
        [self.blocks.len(), self.state.len(), self.input.len(), self.merges.len()][kind]
    }
}

pub const TRANSCRIPT_PURPOSE: usize = Purpose::Transcript as usize;

#[derive(Default)]
pub struct Demand {
    pub xor: XorByteCounts,
    pub masks: ByteMaskCounts,
    pub constants: [[F; 2]; CONSTANT_HEIGHT],
}

pub fn padded(n: usize) -> usize {
    n.max(2).next_power_of_two()
}

pub fn padding(kind: usize) -> Vec<F> {
    if kind == 3 {
        merge_padding()
    } else {
        vec![F::zero(); WIDTHS[kind]]
    }
}

pub fn cpu_placed(
    sources: Vec<Sources<'_>>,
    placement: Option<Placement<'_>>,
    demand: &mut Demand,
) -> Result<[HostTrace; 4], &'static str> {
    use prover_core::schema::virtual_prep::PlacedRows;
    let mut pieces = sources.into_iter().map(|source| cpu(source, demand)).collect::<Vec<_>>();
    let Some(placement) = placement else {
        return Ok(pieces.pop().unwrap().map(Into::into));
    };
    let mut traces = Vec::with_capacity(4);
    for (kind, p) in placement.into_iter().enumerate() {
        let matrices = pieces.iter().map(|m| Some(&m[kind])).collect::<Vec<_>>();
        traces.push(PlacedRows::new(p, &matrices, &padding(kind))?.materialize_main().into());
    }
    Ok(traces.try_into().unwrap_or_else(|_| unreachable!()))
}

pub fn zero(values: Vec<F>, width: usize, height: usize) -> CompressedMatrix<F> {
    CompressedMatrix::new(RowMajorMatrix::new(values, width), PaddingRow::Zero { width }, height)
}

impl Demand {
    pub fn providers(self) -> [CompressedMatrix<F>; 3] {
        let xor = self.xor.trace::<F>();
        let mask = self.masks.trace::<F>();
        [
            zero(self.constants.into_iter().flatten().collect(), 2, CONSTANT_HEIGHT),
            zero(xor.values, XOR_TABLE_WIDTH, XOR_TABLE_HEIGHT),
            zero(mask.values, MASK_TABLE_WIDTH, MASK_TABLE_HEIGHT),
        ]
    }
    pub fn add_merge_padding(&mut self, rows: usize) {
        let pad = merge_padding();
        record_merge_ranges(&mut self.xor, pad.as_slice().borrow(), u32::try_from(rows).unwrap());
    }
    pub fn add_private_padding(&mut self, block: usize, state: usize, input: usize) {
        // Padding is an all-zero row, including length_delta and position flags.
        if block != 0 {
            record_block(
                &mut self.xor,
                [F::zero(); BLOCK_WIDTH].as_slice().borrow(),
                block.try_into().unwrap(),
            );
        }
        if state != 0 {
            record_state(
                &mut self.xor,
                &mut self.masks,
                [F::zero(); TRANSCRIPT_STATE_WIDTH].as_slice().borrow(),
                state.try_into().unwrap(),
            );
        }
        if input != 0 {
            record_input(
                &mut self.xor,
                [F::zero(); TRANSCRIPT_INPUT_WIDTH].as_slice().borrow(),
                input.try_into().unwrap(),
            );
        }
    }
}

fn block_rows(
    blocks: &[BlockSource],
    xor: &mut XorByteCounts,
    constants: &mut [[F; 2]; CONSTANT_HEIGHT],
) -> CompressedMatrix<F> {
    let mut block_rows = vec![F::zero(); blocks.len() * BLOCK_WIDTH];
    for (s, row) in blocks.iter().zip(block_rows.chunks_exact_mut(BLOCK_WIDTH)) {
        let q: &mut BlockCols<F> = row.borrow_mut();
        q.populate(s.scope.map(F::from_canonical_u32), s.length, s.offset, &s.input, s.output);
        record_block(xor, q, 1);
        constants[s.scope[1] as usize][0] += q.position.chunk_start;
    }
    zero(block_rows, BLOCK_WIDTH, padded(blocks.len()))
}

pub fn cpu(sources: Sources<'_>, demand: &mut Demand) -> [CompressedMatrix<F>; 4] {
    let Sources { blocks, state, input, merges } = sources;
    let Demand { xor, masks, constants } = demand;
    let blocks_trace = block_rows(blocks, xor, constants);
    let mut state_rows = vec![F::zero(); state.len() * TRANSCRIPT_STATE_WIDTH];
    for (source, row) in state.iter().zip(state_rows.chunks_exact_mut(TRANSCRIPT_STATE_WIDTH)) {
        let q: &mut TranscriptStateCols<F> = row.borrow_mut();
        populate_state(q, source);
        record_state(xor, masks, q, 1);
    }
    let mut input_rows = vec![F::zero(); input.len() * TRANSCRIPT_INPUT_WIDTH];
    for (source, row) in input.iter().zip(input_rows.chunks_exact_mut(TRANSCRIPT_INPUT_WIDTH)) {
        let q: &mut TranscriptInputCols<F> = row.borrow_mut();
        populate_input(q, source);
        record_input(xor, q, 1);
        constants[Purpose::Transcript as usize][0] += q.position.chunk_start;
    }
    let mut merge_rows = vec![F::zero(); merges.len() * MERGE_WIDTH];
    for (s, row) in merges.iter().zip(merge_rows.chunks_exact_mut(MERGE_WIDTH)) {
        let q: &mut MergeCols<F> = row.borrow_mut();
        q.populate(
            s.scope.map(F::from_canonical_u32),
            Purpose::ALL[s.scope[1] as usize],
            s.start,
            s.count,
            s.root_length,
            s.input.block[..8].try_into().unwrap(),
            s.input.block[8..].try_into().unwrap(),
            |input| {
                debug_assert_eq!(input, s.input);
                s.output
            },
        );
        record_merge_ranges(xor, q, 1);
        constants[s.scope[1] as usize][0] += F::one();
        constants[q.exponent.as_canonical_u32() as usize][1] += F::one();
    }
    let [block_height, state_height, input_height, merge_height] =
        [blocks.len(), state.len(), input.len(), merges.len()].map(padded);
    demand.add_merge_padding(merge_height - merges.len());
    demand.add_private_padding(
        block_height - blocks.len(),
        state_height - state.len(),
        input_height - input.len(),
    );
    [
        blocks_trace,
        zero(state_rows, TRANSCRIPT_STATE_WIDTH, state_height),
        zero(input_rows, TRANSCRIPT_INPUT_WIDTH, input_height),
        CompressedMatrix::new(
            RowMajorMatrix::new(merge_rows, MERGE_WIDTH),
            PaddingRow::General(merge_padding()),
            merge_height,
        ),
    ]
}

pub fn merge_padding() -> Vec<F> {
    let mut row = vec![F::zero(); MERGE_WIDTH];
    let q: &mut MergeCols<F> = row.as_mut_slice().borrow_mut();
    q.populate([F::zero(); 9], Purpose::Leaf, 0, 2, None, [0; 8], [0; 8], |_| [0; 8]);
    q.active = F::zero();
    q.key = [F::zero(); 16];
    row
}

fn record_block(xor: &mut XorByteCounts, q: &BlockCols<F>, count: u32) {
    for field in [&q.offset, &q.end, &q.length] {
        record_canonical(xor, field, count);
    }
    for byte in &q.message {
        xor.record_count(byte.as_canonical_u32() as u8, 0, 0, count);
    }
    record_position(xor, &q.position, count);
}
fn record_state(
    xor: &mut XorByteCounts,
    masks: &mut ByteMaskCounts,
    q: &TranscriptStateCols<F>,
    count: u32,
) {
    xor.record_count(q.sample.raw[3].as_canonical_u32() as u8, 0, 2, count);
    for i in 0..4 {
        masks.record_count(
            if i == 3 { 6 } else { 8 },
            q.sample.byte_bits[i].as_canonical_u32() as usize,
            q.sample.raw[i].as_canonical_u32() as u8,
            count,
        );
    }
}
fn record_input(xor: &mut XorByteCounts, q: &TranscriptInputCols<F>, count: u32) {
    for field in q.fields.iter().chain([&q.offset, &q.end, &q.length]) {
        record_canonical(xor, field, count);
    }
    record_position(xor, &q.position, count);
}
fn record_position(xor: &mut XorByteCounts, q: &ChunkCols<F>, count: u32) {
    for byte in q.counter.iter().chain(&q.remaining).chain(&q.length_delta) {
        xor.record_count(byte.as_canonical_u32() as u8, 0, 0, count);
    }
}
fn record_merge_ranges(xor: &mut XorByteCounts, q: &MergeCols<F>, count: u32) {
    for value in [&q.start, &q.left_slack, &q.right_slack, &q.end_slack] {
        for byte in &value.low {
            xor.record_count(byte.as_canonical_u32() as u8, 0, 0, count);
        }
    }
}
fn record_canonical(xor: &mut XorByteCounts, q: &CanonicalBytesCols<F>, count: u32) {
    for i in 0..4 {
        xor.record_count(q.bytes[i].as_canonical_u32() as u8, 0, if i == 3 { 2 } else { 0 }, count);
    }
}
