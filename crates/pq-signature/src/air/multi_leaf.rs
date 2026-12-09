//! `Blake3MultiLeafAir` (94 columns, 3 leaf groups): exact standard BLAKE3 `T_len` streams
//! (`T_14` single-chunk 4 blocks and `T_71` 2-chunk 16 + 2 blocks + 1 root parent).
//!
//! Bus protocol (all 1:1 balanced, strictly degree <= 1 tuples & multiplicities, zero free IDs):
//! - `T_71` (`two_chunk = 1`):
//!   - `XmssSigAir` / `HtLayerAir` sends `SCHEMA_MULTI_LEAF_SUMMARY(pk_seed, adrs16, out_pk)`.
//!   - `is_parent` row receives `SUMMARY` (binding `cv_in = [adrs16 || pk_seed]` and
//!     `cv_out[0..8] == out_pk`), emits 2 x `SCHEMA_MULTI_LEAF_START` (`chunk 0: 0..64`,
//!     `chunk 1: 64..71`), and receives 2 x `SCHEMA_MULTI_LEAF_CHUNK_CV` into `block[0..16]` and
//!     `block[16..32]`.
//! - `T_14` (`two_chunk = 0`):
//!   - `SlhTreeDigestAir` sends `SCHEMA_MULTI_LEAF_START(pk_seed, adrs16, fors_pk, 0, 0, 0, 14)`.
//!   - `is_single_last` row asserts `cv_out[0..8] == out_pk`.
//! - Both chunk types:
//!   - `is_first` receives `SCHEMA_MULTI_LEAF_START` and binds `cv_in = [adrs16 || pk_seed]`.
//!   - Non-last block rows (`block_row - is_last`) send `SCHEMA_MULTI_LEAF_STATE` to non-first
//!     block rows (`block_row - is_first`) with strictly increasing `leaf_idx`.
//!   - Each active slot `j` receives `SCHEMA_MULTI_LEAF(pk_seed, out_pk, leaf_idx + j, block[8j..])`.

use core::borrow::{Borrow, BorrowMut};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use protocol::chip::ChipIdentity;
use prover_core::ir::air::{AirSchema, NativeAir, NativeAirBuilder};

use crate::{
    air::{
        pq_chip_identity, PQ_BUS_KIND, PQ_CHIP_MULTI_LEAF, SCHEMA_MULTI_LEAF,
        SCHEMA_MULTI_LEAF_CHUNK_CV, SCHEMA_MULTI_LEAF_START, SCHEMA_MULTI_LEAF_STATE,
        SCHEMA_MULTI_LEAF_SUMMARY,
    },
    hash::blake3::{emit_blake3_compression_recv, MultiLeafRowEvent},
    spec::{NODE_LIMBS, WOTS_LEN},
};

/// Leaf count of the single-chunk FORS compression.
pub const FORS_LEAF_COUNT: usize = 14;

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct MultiLeafCols<T> {
    pub active: T,
    pub is_first: T,
    pub is_last: T,
    pub is_parent: T,
    pub chunk1: T,
    pub two_chunk: T,
    /// `is_last * (1 - two_chunk)` (degree-1 selector for single-chunk root block).
    pub is_single_last: T,
    /// `is_last * two_chunk` (degree-1 selector for two-chunk leaf CV emission).
    pub emit_chunk_cv: T,
    /// End leaf index of this chunk (`14`, `64`, or `71`).
    pub leaf_count: T,
    pub leaf_idx: T,
    /// Active leaf slots (`0` on `is_parent` and padding rows).
    pub slot_active: [T; 4],
    pub pk_seed: [T; NODE_LIMBS],
    pub out_pk: [T; NODE_LIMBS],
    pub cv_in: [T; 16],
    pub cv_out: [T; 16],
    pub block: [T; 32],
}

pub const MULTI_LEAF_WIDTH: usize = core::mem::size_of::<MultiLeafCols<u8>>();
const _: () = assert!(MULTI_LEAF_WIDTH == 94 && MULTI_LEAF_WIDTH <= 96);

#[derive(Clone, Copy, Debug, Default)]
pub struct Blake3MultiLeafAir;

impl<F: Field> BaseAir<F> for Blake3MultiLeafAir {
    fn width(&self) -> usize {
        MULTI_LEAF_WIDTH
    }
}

impl<F: Field> AirSchema<F> for Blake3MultiLeafAir {
    fn identity(&self) -> ChipIdentity {
        pq_chip_identity(PQ_CHIP_MULTI_LEAF)
    }
    fn max_trace_log_height(&self) -> usize {
        20
    }
}

impl<AB: NativeAirBuilder> NativeAir<AB> for Blake3MultiLeafAir
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        MULTI_LEAF_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        71
    }

    fn build(&self, b: &mut AB) {
        let local: &MultiLeafCols<AB::VarMaybeExt> = b.main().borrow();
        let c = local.clone();
        let one = AB::one_maybe();
        let zero = AB::zero_maybe();
        let kind = AB::VarMaybeExt::from(AB::F::from_canonical_u32(PQ_BUS_KIND));
        let inactive = one.clone() - c.active.clone();
        let block_row = c.active.clone() - c.is_parent.clone();

        // 1. Boolean flags and padding-row zeroing.
        b.assert_zero(c.active.clone() * (c.active.clone() - one.clone()));
        for flag in [
            &c.is_first,
            &c.is_last,
            &c.is_parent,
            &c.chunk1,
            &c.two_chunk,
            &c.is_single_last,
            &c.emit_chunk_cv,
        ] {
            b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
            b.assert_zero(inactive.clone() * flag.clone());
        }
        b.assert_zero(
            c.is_single_last.clone() - c.is_last.clone() * (one.clone() - c.two_chunk.clone()),
        );
        b.assert_zero(c.emit_chunk_cv.clone() - c.is_last.clone() * c.two_chunk.clone());

        b.assert_zero(c.is_parent.clone() * c.is_first.clone());
        b.assert_zero(c.is_parent.clone() * c.is_last.clone());
        b.assert_zero(c.is_parent.clone() * c.chunk1.clone());
        b.assert_zero(c.is_parent.clone() * (one.clone() - c.two_chunk.clone()));
        b.assert_zero((one.clone() - c.two_chunk.clone()) * c.chunk1.clone());

        // 2. Slot masks: active leaf slots only on block rows; zero on parent & padding rows.
        for j in 0..4 {
            b.assert_zero(c.slot_active[j].clone() * (c.slot_active[j].clone() - one.clone()));
            b.assert_zero(inactive.clone() * c.slot_active[j].clone());
            b.assert_zero(c.is_parent.clone() * c.slot_active[j].clone());
        }
        // Every block row has at least slot 0 active; prefix-monotone; non-last blocks are full (4 slots).
        b.assert_zero(block_row.clone() * (one.clone() - c.slot_active[0].clone()));
        b.assert_zero(c.slot_active[1].clone() * (one.clone() - c.slot_active[0].clone()));
        b.assert_zero(c.slot_active[2].clone() * (one.clone() - c.slot_active[1].clone()));
        b.assert_zero(c.slot_active[3].clone() * (one.clone() - c.slot_active[2].clone()));
        b.assert_zero(
            (block_row.clone() - c.is_last.clone()) * (one.clone() - c.slot_active[3].clone()),
        );

        // Unused leaf slots on block rows must be zero-padded for BLAKE3.
        for j in 0..4 {
            let unused_slot = block_row.clone() - c.slot_active[j].clone();
            for k in 0..NODE_LIMBS {
                b.assert_zero(unused_slot.clone() * c.block[8 * j + k].clone());
            }
        }

        // 3. BLAKE3 compression lookup (all inputs strictly degree <= 1).
        let slot_sum = c.slot_active[0].clone()
            + c.slot_active[1].clone()
            + c.slot_active[2].clone()
            + c.slot_active[3].clone();
        let block_len = slot_sum.clone() * AB::F::from_canonical_u32(16)
            + c.is_parent.clone() * AB::F::from_canonical_u32(64);
        let flags = c.active.clone() * AB::F::from_canonical_u32(16)
            + c.is_first.clone()
            + c.is_last.clone() * AB::F::from_canonical_u32(2)
            + c.is_parent.clone() * AB::F::from_canonical_u32(4)
            + (c.is_parent.clone() + c.is_single_last.clone()) * AB::F::from_canonical_u32(8);
        emit_blake3_compression_recv(
            b,
            c.active.clone(),
            &c.cv_in,
            &c.block,
            c.chunk1.clone(),
            zero.clone(),
            block_len,
            flags,
            &c.cv_out,
        );

        // 4. Key binding on `is_first` and `is_parent`: cv_in[8..16] == pk_seed[0..8].
        let is_keyed_in = c.is_first.clone() + c.is_parent.clone();
        for i in 0..NODE_LIMBS {
            b.when(is_keyed_in.clone()).assert_eq(c.cv_in[8 + i].clone(), c.pk_seed[i].clone());
        }
        // Final digest binding on `is_parent` (two-chunk) and `is_single_last` (single-chunk).
        let is_final = c.is_parent.clone() + c.is_single_last.clone();
        for i in 0..NODE_LIMBS {
            b.when(is_final.clone()).assert_eq(c.cv_out[i].clone(), c.out_pk[i].clone());
        }

        // 5. Two-chunk parent row: recv SUMMARY, send 2 x START, recv 2 x CHUNK_CV.
        {
            let mut t = Vec::with_capacity(25);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MULTI_LEAF_SUMMARY)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.cv_in[..8].iter().cloned());
            t.extend(c.out_pk.iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.recv(c.is_parent.clone());
        }
        for (ch, start_l, end_l) in [(0u32, 0u32, 64u32), (1u32, 64u32, WOTS_LEN as u32)] {
            let mut t = Vec::with_capacity(29);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MULTI_LEAF_START)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.cv_in[..8].iter().cloned());
            t.extend(c.out_pk.iter().cloned());
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(ch)));
            t.push(one.clone()); // two_chunk = 1
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(start_l)));
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(end_l)));
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(c.is_parent.clone());
        }
        for (ch, offset) in [(0u32, 0usize), (1u32, 16usize)] {
            let mut t = Vec::with_capacity(34);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MULTI_LEAF_CHUNK_CV)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.out_pk.iter().cloned());
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(ch)));
            t.extend(c.block[offset..offset + 16].iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.recv(c.is_parent.clone());
        }

        // 6. Chunk start (`is_first` receives SCHEMA_MULTI_LEAF_START).
        {
            let mut t = Vec::with_capacity(29);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MULTI_LEAF_START)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.cv_in[..8].iter().cloned());
            t.extend(c.out_pk.iter().cloned());
            t.push(c.chunk1.clone());
            t.push(c.two_chunk.clone());
            t.push(c.leaf_idx.clone());
            t.push(c.leaf_count.clone());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.recv(c.is_first.clone());
        }

        // 7. Chunk continuation state chain & chunk end checks.
        let next_leaf_idx = c.leaf_idx.clone() + slot_sum;
        b.when(c.is_last.clone()).assert_eq(next_leaf_idx.clone(), c.leaf_count.clone());

        {
            let mut t = Vec::with_capacity(38);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MULTI_LEAF_STATE)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.out_pk.iter().cloned());
            t.push(c.chunk1.clone());
            t.push(c.two_chunk.clone());
            t.push(c.leaf_count.clone());
            t.push(c.leaf_idx.clone());
            t.extend(c.cv_in.iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.recv(block_row.clone() - c.is_first.clone());
        }
        {
            let mut t = Vec::with_capacity(38);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MULTI_LEAF_STATE)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.out_pk.iter().cloned());
            t.push(c.chunk1.clone());
            t.push(c.two_chunk.clone());
            t.push(c.leaf_count.clone());
            t.push(next_leaf_idx);
            t.extend(c.cv_out.iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(block_row - c.is_last.clone());
        }

        // 8. Two-chunk last block sends its chunk CV to the parent row.
        {
            let mut t = Vec::with_capacity(34);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MULTI_LEAF_CHUNK_CV)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.out_pk.iter().cloned());
            t.push(c.chunk1.clone());
            t.extend(c.cv_out.iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.send(c.emit_chunk_cv);
        }

        // 9. Receive each active leaf slot on SCHEMA_MULTI_LEAF.
        for j in 0..4 {
            let mut t = Vec::with_capacity(26);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MULTI_LEAF)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.out_pk.iter().cloned());
            t.push(c.leaf_idx.clone() + AB::VarMaybeExt::from(AB::F::from_canonical_usize(j)));
            t.extend(c.block[8 * j..8 * (j + 1)].iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.recv(c.slot_active[j].clone());
        }
    }
}

/// Write one `MultiLeafRowEvent` into a `MultiLeafCols<F>` row.
#[inline]
pub fn write_multi_leaf_row<F: PrimeField32>(row: &mut [F], ev: &MultiLeafRowEvent) {
    let cols: &mut MultiLeafCols<F> = row.borrow_mut();
    cols.active = F::one();
    cols.is_first = F::from_bool(ev.is_first);
    cols.is_last = F::from_bool(ev.is_last);
    cols.is_parent = F::from_bool(ev.is_parent);
    cols.chunk1 = F::from_bool(ev.chunk1);
    cols.two_chunk = F::from_bool(ev.two_chunk);
    cols.is_single_last = F::from_bool(ev.is_last && !ev.two_chunk);
    cols.emit_chunk_cv = F::from_bool(ev.is_last && ev.two_chunk);
    cols.leaf_count = F::from_canonical_u32(ev.leaf_count);
    cols.leaf_idx = F::from_canonical_u32(ev.leaf_idx);
    for j in 0..4 {
        cols.slot_active[j] = F::from_canonical_u8(ev.slot_active[j]);
    }
    cols.pk_seed = ev.pk_seed.map(F::from_canonical_u16);
    cols.out_pk = ev.out_pk.map(F::from_canonical_u16);
    cols.cv_in = ev.cv_in.map(F::from_canonical_u16);
    cols.cv_out = ev.cv_out.map(F::from_canonical_u16);
    cols.block = ev.block.map(F::from_canonical_u16);
}
