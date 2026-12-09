//! Canonical largest-power-of-two BLAKE3 batch aggregation AIR (`BatchAggAir`, 75 columns).
//!
//! Binds every verified `(pk_seed, pk_root, msg_digest)` leaf entry into a deterministic binary
//! Merkle root (`batch_commitment`) with exact `sig_count`, anchored at row 0 (`is_first_row()`).
//! Child/parent linkage uses `SCHEMA_BATCH_NODE(subtree_count, digest)` only: counts strictly
//! increase (`parent = left + right`, `right >= 1`), so the merge forest is acyclic without any
//! node identifier.
//!
//! `CommonMessage` leaves hash only the public key (`H_ManifestLeaf(pk.seed || pk.root)`, 32-byte
//! block) after checking `msg_digest == common_msg_digest`, so `batch_commitment` is a static
//! validator-set root that a contract can reuse across messages.

use core::borrow::Borrow;
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use protocol::chip::ChipIdentity;
use prover_core::{
    ir::air::{AirSchema, NativeAir, NativeAirBuilder},
    protocol::hash::BlakePurpose,
    schema::statement::{self, Stage},
};

use crate::{
    air::{
        pq_chip_identity, PQ_BUS_KIND, PQ_CHIP_BATCH_AGG, PQ_CHIP_BATCH_AGG_REC,
        SCHEMA_BATCH_ENTRY, SCHEMA_BATCH_NODE,
    },
    hash::blake3::{emit_blake3_compression_recv, emit_u8_pair_range, FLAGS_DERIVE_SINGLE},
    spec::{
        bytes32_to_limbs, pq_application_id, PQ_PROTOCOL_VERSION, PQ_PUBLIC_LEN,
        PV_BATCH_COMMITMENT, PV_COMMON_MSG_DIGEST, PV_COMMON_MSG_FLAG, PV_SCHEME_TAG, PV_SIG_COUNT,
        PV_VERSION,
    },
};

/// Supports single-leaf batches up to `2^16 = 65,536` signatures per proof unit.
pub const POW2_BITS: usize = 17;

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct BatchAggCols<T> {
    pub active: T,
    pub is_leaf: T,
    /// `is_leaf * common_msg_flag` (degree-1 witness for the 32-byte pure public-key leaf block).
    pub common_leaf: T,
    pub left_count: T,
    pub right_count: T,
    /// One-hot power-of-two witness for `left_count = 2^k` (merge rows only).
    pub pow2_bits: [T; POW2_BITS],
    pub rc_lo: T,
    pub rc_hi: T,
    pub rc_xor: T,
    pub diff_lo: T,
    pub diff_hi: T,
    pub diff_xor: T,
    /// 64-byte BLAKE3 block (`32 x u16` LE limbs).
    pub block: [T; 32],
    pub digest: [T; 16],
}

pub const BATCH_AGG_WIDTH: usize = core::mem::size_of::<BatchAggCols<u8>>();
const _: () = assert!(BATCH_AGG_WIDTH <= 96);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchPublicLayout {
    Direct,
    Recursive,
}

#[derive(Clone, Copy, Debug)]
pub struct BatchAggAir {
    pub scheme_tag: u32,
    pub layout: BatchPublicLayout,
}

impl BatchAggAir {
    pub const fn with_layout(scheme_tag: u32, layout: BatchPublicLayout) -> Self {
        Self { scheme_tag, layout }
    }
}

impl<F: Field> BaseAir<F> for BatchAggAir {
    fn width(&self) -> usize {
        BATCH_AGG_WIDTH
    }
}

impl<F: Field> AirSchema<F> for BatchAggAir {
    fn identity(&self) -> ChipIdentity {
        match self.layout {
            BatchPublicLayout::Direct => pq_chip_identity(PQ_CHIP_BATCH_AGG),
            BatchPublicLayout::Recursive => pq_chip_identity(PQ_CHIP_BATCH_AGG_REC),
        }
    }
    fn max_trace_log_height(&self) -> usize {
        17
    }
}

impl<AB: NativeAirBuilder> NativeAir<AB> for BatchAggAir
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        BATCH_AGG_WIDTH
    }
    fn num_public_values(&self) -> usize {
        match self.layout {
            BatchPublicLayout::Direct => PQ_PUBLIC_LEN,
            BatchPublicLayout::Recursive => statement::WIDTH,
        }
    }
    fn required_max_beta_power(&self) -> usize {
        71
    }

    fn build(&self, b: &mut AB) {
        let local: &BatchAggCols<AB::VarMaybeExt> = b.main().borrow();
        let c = local.clone();
        let one = AB::one_maybe();
        let zero = AB::zero_maybe();
        let kind = AB::VarMaybeExt::from(AB::F::from_canonical_u32(PQ_BUS_KIND));
        let public: Vec<AB::VarMaybeExt> = b.public().iter().cloned().map(Into::into).collect();
        let first_row = b.is_first_row();
        let is_merge = c.active.clone() - c.is_leaf.clone();

        b.assert_zero(c.active.clone() * (c.active.clone() - one.clone()));
        b.assert_zero(c.is_leaf.clone() * (c.is_leaf.clone() - one.clone()));
        b.assert_zero((one.clone() - c.active.clone()) * c.is_leaf.clone());
        // Exactly one root, anchored at row 0 (may be a leaf when `sig_count == 1`).
        b.when(first_row.clone()).assert_eq(c.active.clone(), one.clone());

        // Public binding at row 0.
        let (common_flag, common_offset) = match self.layout {
            BatchPublicLayout::Direct => {
                b.when(first_row.clone()).assert_eq(
                    public[PV_VERSION].clone(),
                    AB::F::from_canonical_u32(PQ_PROTOCOL_VERSION),
                );
                b.when(first_row.clone()).assert_eq(
                    public[PV_SCHEME_TAG].clone(),
                    AB::F::from_canonical_u32(self.scheme_tag),
                );
                b.when(first_row.clone()).assert_eq(
                    c.left_count.clone() + c.right_count.clone(),
                    public[PV_SIG_COUNT].clone(),
                );
                for i in 0..16 {
                    b.when(first_row.clone())
                        .assert_eq(c.digest[i].clone(), public[PV_BATCH_COMMITMENT + i].clone());
                }
                let flag = public[PV_COMMON_MSG_FLAG].clone();
                b.when(first_row.clone()).assert_zero(flag.clone() * (flag.clone() - one.clone()));
                for i in 0..16 {
                    b.when(first_row.clone()).assert_zero(
                        (one.clone() - flag.clone()) * public[PV_COMMON_MSG_DIGEST + i].clone(),
                    );
                }
                (flag, PV_COMMON_MSG_DIGEST)
            }
            BatchPublicLayout::Recursive => {
                let app_id = pq_application_id(self.scheme_tag);
                b.when(first_row.clone()).assert_eq(
                    public[statement::VERSION_COLUMN].clone(),
                    AB::F::from_canonical_u16(statement::VERSION),
                );
                b.when(first_row.clone()).assert_eq(
                    public[statement::STAGE_COLUMN].clone(),
                    AB::F::from_canonical_u16(Stage::Fold.tag()),
                );
                b.when(first_row.clone()).assert_zero(public[statement::COMPLETE].clone());
                for i in 0..16 {
                    b.when(first_row.clone())
                        .assert_eq(c.digest[i].clone(), public[statement::OUTPUT + i].clone());
                    b.when(first_row.clone()).assert_eq(
                        public[statement::APPLICATION + i].clone(),
                        AB::F::from_canonical_u32(app_id[i].as_canonical_u32()),
                    );
                    b.when(first_row.clone()).assert_zero(public[statement::FOLD_KEY + i].clone());
                }
                b.when(first_row.clone()).assert_eq(
                    c.left_count.clone() + c.right_count.clone(),
                    public[statement::EXIT].clone(),
                );
                b.when(first_row.clone()).assert_zero(public[statement::EXIT + 1].clone());
                let flag = public[statement::NODE].clone();
                b.when(first_row.clone()).assert_zero(flag.clone() * (flag.clone() - one.clone()));
                for i in 1..16 {
                    b.when(first_row.clone()).assert_zero(public[statement::NODE + i].clone());
                }
                for i in 0..16 {
                    b.when(first_row.clone()).assert_zero(
                        (one.clone() - flag.clone()) * public[statement::CONTEXT + i].clone(),
                    );
                }
                (flag, statement::CONTEXT)
            }
        };

        // Leaf rows: count 1 (`left_count = 1, right_count = 0`).
        // In `MultiMessage` mode `public[common_offset..+16] == 0` and `block[16..32] == msg_digest`.
        // In `CommonMessage` mode `common_leaf == is_leaf`, `block[16..32] == 0` (32-byte pure
        // public-key block), and the `SCHEMA_BATCH_ENTRY` lookup receives `block[16+i] +
        // public[common_offset+i] == common_msg_digest[i]`, binding every signature to the
        // public message digest without exposing `public` to the signature chips.
        b.when(c.is_leaf.clone()).assert_eq(c.left_count.clone(), one.clone());
        b.when(c.is_leaf.clone()).assert_zero(c.right_count.clone());
        b.assert_zero(c.common_leaf.clone() * (c.common_leaf.clone() - one.clone()));
        b.assert_zero(c.common_leaf.clone() - c.is_leaf.clone() * common_flag.clone());
        for i in 0..16 {
            b.when(c.common_leaf.clone()).assert_zero(c.block[16 + i].clone());
        }

        // Merge rows: canonical largest-power-of-two invariant.
        let mut pow2_sum = zero.clone();
        let mut pow2_val = zero.clone();
        for k in 0..POW2_BITS {
            b.assert_zero(c.pow2_bits[k].clone() * (c.pow2_bits[k].clone() - one.clone()));
            pow2_sum += c.pow2_bits[k].clone();
            pow2_val += c.pow2_bits[k].clone() * AB::F::from_canonical_u32(1 << k);
        }
        b.when(is_merge.clone()).assert_eq(pow2_sum, one.clone());
        b.when(is_merge.clone()).assert_eq(c.left_count.clone(), pow2_val);
        b.when(is_merge.clone()).assert_eq(
            c.right_count.clone() - one.clone(),
            c.rc_lo.clone() + c.rc_hi.clone() * AB::F::from_canonical_u32(256),
        );
        b.when(is_merge.clone()).assert_eq(
            c.left_count.clone() - c.right_count.clone(),
            c.diff_lo.clone() + c.diff_hi.clone() * AB::F::from_canonical_u32(256),
        );
        emit_u8_pair_range(b, is_merge.clone(), c.rc_lo.clone(), c.rc_hi.clone(), c.rc_xor.clone());
        emit_u8_pair_range(
            b,
            is_merge.clone(),
            c.diff_lo.clone(),
            c.diff_hi.clone(),
            c.diff_xor.clone(),
        );

        // BLAKE3 derive-key compression (`ManifestLeaf` for leaves, `ManifestNode` for merges).
        let leaf_key = bytes32_to_limbs(BlakePurpose::ManifestLeaf.key());
        let node_key = bytes32_to_limbs(BlakePurpose::ManifestNode.key());
        let cv: [AB::VarMaybeExt; 16] = core::array::from_fn(|i| {
            c.is_leaf.clone() * AB::F::from_canonical_u16(leaf_key[i])
                + is_merge.clone() * AB::F::from_canonical_u16(node_key[i])
        });
        let block_len = AB::VarMaybeExt::from(AB::F::from_canonical_u8(64))
            - c.common_leaf.clone() * AB::VarMaybeExt::from(AB::F::from_canonical_u32(32));
        emit_blake3_compression_recv(
            b,
            c.active.clone(),
            &cv,
            &c.block,
            zero.clone(),
            zero.clone(),
            block_len,
            AB::VarMaybeExt::from(AB::F::from_canonical_u8(FLAGS_DERIVE_SINGLE)),
            &c.digest,
        );

        // Leaf receives the verified signature entry `(pk_seed, pk_root, msg_digest)`.
        {
            let mut t = Vec::with_capacity(33);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_BATCH_ENTRY)));
            for i in 0..16 {
                t.push(c.block[i].clone());
            }
            for i in 0..16 {
                t.push(c.block[16 + i].clone() + public[common_offset + i].clone());
            }
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.recv(c.is_leaf.clone());
        }
        // Merge receives both children.
        for (id, count, slice) in
            [(0usize, c.left_count.clone(), 0usize), (1, c.right_count.clone(), 16)]
        {
            let mut t = Vec::with_capacity(19);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_BATCH_NODE)));
            t.push(count);
            t.extend(c.block[slice..slice + 16].iter().cloned());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.recv(is_merge.clone());
            let _ = id;
        }
        // Non-root active rows send their node.
        {
            let mut t = Vec::with_capacity(19);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_BATCH_NODE)));
            t.push(c.left_count.clone() + c.right_count.clone());
            t.extend(c.digest.iter().cloned());
            let d = b.lookup_denominator(kind, t);
            b.retain_precomputed(d);
            b.send(c.active.clone() - first_row.clone());
        }
    }
}
