use core::borrow::BorrowMut;
use std::sync::OnceLock;

use p3_field::{AbstractField, Field, PrimeField32};
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use prover_core::engine::trace::{CompressedMatrix, PaddingRow};

use crate::{
    chips::transcript::merkle_path::columns::{MerklePathCols, NUM_MERKLE_PATH_COLS},
    dsl::system::{RecursionMerklePathOp, RecursionMerklePathRow, RecursionRecord},
    seal::config::F,
};

#[derive(Debug, Clone, Copy, Default)]
pub struct MerklePathTraceGenerator;

impl MerklePathTraceGenerator {
    pub fn trace_height(record: &RecursionRecord) -> usize {
        merkle_row_count(record).max(1).next_power_of_two()
    }

    pub fn generate_trace_compressed(record: &RecursionRecord) -> CompressedMatrix<F> {
        let row_count = merkle_row_count(record);
        if row_count == 0 {
            let main = RowMajorMatrix::new(padding_row(), NUM_MERKLE_PATH_COLS);
            return CompressedMatrix::new(main, PaddingRow::None, 1);
        }

        let height = row_count.next_power_of_two();
        let rows: Vec<_> =
            record.proof_records.iter().flat_map(|proof| proof.merkle_path.rows()).collect();
        let mut trace = vec![F::zero(); row_count * NUM_MERKLE_PATH_COLS];
        trace
            .par_chunks_exact_mut(NUM_MERKLE_PATH_COLS)
            .zip(rows.into_par_iter())
            .for_each(|(values, row)| fill_trace_row(values, row));

        let main = RowMajorMatrix::new(trace, NUM_MERKLE_PATH_COLS);
        let padding =
            if row_count < height { PaddingRow::General(padding_row()) } else { PaddingRow::None };
        CompressedMatrix::new(main, padding, height)
    }
}

pub fn merkle_row_count(record: &RecursionRecord) -> usize {
    record.proof_records.iter().map(|proof| proof.merkle_path.row_count()).sum()
}

pub(crate) fn padding_row() -> Vec<F> {
    vec![F::zero(); NUM_MERKLE_PATH_COLS]
}

pub fn trace_row(row: &RecursionMerklePathRow) -> Vec<F> {
    let mut values = vec![F::zero(); NUM_MERKLE_PATH_COLS];
    fill_trace_row(&mut values, row);
    values
}

fn index_bytes(index: usize) -> [u8; 3] {
    [index as u8, (index >> 8) as u8, ((index >> 16) & 127) as u8]
}

pub(crate) fn fill_trace_row(values: &mut [F], row: &RecursionMerklePathRow) {
    debug_assert_eq!(values.len(), NUM_MERKLE_PATH_COLS);
    let cols: &mut MerklePathCols<F> = values.borrow_mut();

    cols.proof_idx = F::from_canonical_usize(row.proof_idx);
    cols.active = F::from_bool(!row.is_result());
    cols.result = F::from_bool(row.is_result());
    cols.leaf = F::from_bool(row.is_leaf_absorb());
    cols.inject = F::from_bool(matches!(row.op, RecursionMerklePathOp::InjectCompress));
    cols.root = F::from_bool(row.is_last);
    cols.last = F::from_bool(row.is_leaf_absorb() && row.hash_last());
    cols.unit_key = F::from_canonical_usize(row.unit_key);
    cols.commit_id = F::from_canonical_usize(row.commit_id);
    cols.index_bytes = index_bytes(row.cur_idx).map(F::from_canonical_u8);
    cols.index_high_bit = F::from_bool(row.cur_idx >> 23 & 1 != 0);
    cols.left_index = F::from_canonical_usize(row.left_idx);
    cols.level = F::from_canonical_usize(row.level);
    cols.injects = F::from_canonical_usize(row.injects);
    cols.is_level_zero = F::from_bool(row.level == 0);
    // The AIR range-checks both the level and four times the level as bytes.
    static LEVEL_INVERSES: OnceLock<[F; 64]> = OnceLock::new();
    cols.level_inv = LEVEL_INVERSES.get_or_init(|| {
        core::array::from_fn(|level| {
            F::from_canonical_usize(level).try_inverse().unwrap_or(F::zero())
        })
    })[row.level];
    for (i, count) in [row.left_cnt, row.right_cnt].into_iter().enumerate() {
        assert!(count <= 3, "Merkle edge count exceeds deduplicated producer bound");
        cols.edge_count_bits[i] = core::array::from_fn(|bit| F::from_bool(count >> bit & 1 != 0));
    }
    cols.demand_counts = [row.root_cnt, row.absorb_cnt].map(F::from_canonical_usize);
    cols.absorb_low_cnt = cols.absorb_cnt() * cols.leaf;
    cols.absorb_high_cnt = cols.absorb_low_cnt * F::from_bool(row.chunk_mask[8]);
    cols.demand_inverse = (cols.leaf + cols.root + cols.result)
        * (cols.absorb_cnt() + cols.root_cnt()).try_inverse().unwrap_or(F::zero());
    let offset = if row.is_result() { 0 } else { (64 * row.block_idx) as u32 };
    let end = if row.is_result() { 0 } else { offset + row.used_bytes() as u32 };
    cols.offset.populate(F::from_canonical_u32(offset));
    cols.end.populate(F::from_canonical_u32(end));
    cols.length.populate(F::from_canonical_u32(row.length));
    if !row.is_result() {
        cols.position.populate(offset, end, row.length);
    }
    if row.is_leaf_absorb() {
        for i in 0..16 {
            cols.fields[i].populate(row.chunk[i]);
        }
    } else {
        let message = row.message();
        for i in 0..16 {
            cols.fields[i].bytes =
                core::array::from_fn(|j| F::from_canonical_u8(message[4 * i + j]));
        }
    }
    cols.before_h = row.before_h;
    cols.mask = row.chunk_mask.map(F::from_bool);
    cols.output = row.output;
}

/// Register complete compressions and all logical byte-certification requests.
pub fn register_merkle_source_hashes(record: &mut RecursionRecord) {
    use prover_core::protocol::hash::BlakePurpose;
    for proof in &mut record.proof_records {
        for row in proof.merkle_path.rows() {
            let max = crate::chips::transcript::merkle_path::bounds::max_query_multiplicity();
            for value in [
                row.root_cnt,
                max - row.root_cnt,
                row.absorb_cnt,
                max - row.absorb_cnt,
                row.level,
                4 * row.level,
            ] {
                record.range.record_byte(u8::try_from(value).expect("Merkle request range"));
            }
            let message = row.message();
            for (byte, projection) in index_bytes(row.cur_idx).into_iter().zip([0, 0, 2]) {
                record.blake.record_xor(byte, 0, projection, 1);
            }
            if row.is_leaf_absorb() {
                for value in row.chunk {
                    record.blake.record_canonical(value);
                }
            } else {
                // The low three bytes are unconditional; the raw fourth byte
                // is used by nodes, not inactive result rows.
                for (i, byte) in message.into_iter().enumerate() {
                    if i % 4 != 3 || row.is_node() {
                        record.blake.record_xor(byte, 0, 0, 1);
                    }
                }
            }
            let offset = if row.is_result() { 0 } else { (64 * row.block_idx) as u32 };
            let end = if row.is_result() { 0 } else { offset + row.used_bytes() as u32 };
            for value in [offset, end, row.length] {
                record.blake.record_canonical(F::from_canonical_u32(value));
            }
            let mut chunk = [0u8; blake3_air::blake3::chunk::POSITION_LOOKUPS];
            if !row.is_result() {
                chunk[..3].copy_from_slice(&(offset / 1024).to_le_bytes()[..3]);
                chunk[3..7].copy_from_slice(&(row.length - end).to_le_bytes());
                let delta = if row.length > 1024 { row.length - 1025 } else { 1024 - row.length };
                chunk[7..].copy_from_slice(&delta.to_le_bytes());
            }
            for byte in chunk {
                record.blake.record_xor(byte, 0, 0, 1);
            }
            if row.is_result() {
                continue;
            }
            let input = blake3_air::blake3::CompressionInput {
                cv: core::array::from_fn(|i| {
                    row.before_h[2 * i].as_canonical_u32()
                        | row.before_h[2 * i + 1].as_canonical_u32() << 16
                }),
                block: core::array::from_fn(|i| {
                    u32::from_le_bytes(message[4 * i..4 * i + 4].try_into().unwrap())
                }),
                counter: offset / 1024,
                block_len: row.used_bytes() as u8,
                flags: 64
                    | u8::from(offset % 1024 == 0)
                    | if end == row.length || end % 1024 == 0 { 2 } else { 0 }
                    | if end == row.length && row.length <= 1024 { 8 } else { 0 },
            };
            record.blake.record_compression(
                if row.is_leaf_absorb() { BlakePurpose::Leaf } else { BlakePurpose::Node },
                offset % 1024 == 0,
                input,
            );
        }
        // The canonical DAG already selected each leaf once. Move its events;
        // query multiplicity belongs to the outer controller, not this tree.
        for merge in core::mem::take(&mut proof.merkle_path.merges) {
            record.blake.record_merge(merge);
        }
    }
}

pub fn register_merkle_padding(record: &mut RecursionRecord) {
    let rows =
        record.proof_records.iter().map(|proof| proof.merkle_path.rows().len()).sum::<usize>();
    for (projection, count) in padding_xor(rows.max(1).next_power_of_two() - rows) {
        record.blake.record_xor(0, 0, projection, count);
    }
}

pub(crate) fn padding_xor(rows: usize) -> [(usize, u32); 2] {
    let rows = u32::try_from(rows).unwrap();
    [(0, 70 * rows), (2, 4 * rows)]
}

/// Complete registration for a non-inlined source record.
pub fn register_merkle_hashes(record: &mut RecursionRecord) {
    register_merkle_source_hashes(record);
    register_merkle_padding(record);
}
