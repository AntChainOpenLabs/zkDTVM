//! Single-level `MerkleStepAir<H, const HAS_TREE: bool>` (XMSS 74 cols / SLH 81 cols, `<= 96`).
//!
//! Advances one Merkle authentication step per row for any tree height (`XMSS`, `FORS`, or
//! `SLH-DSA Hypertree`):
//! - Byte-level LSB halving `idx = 2 * p + d0` over 24-bit indices (`3 x emit_u8_pair_range`);
//! - Zero `sibling` column: commits `left[8]` and `right[8]` directly, constrains
//!   `(active - d0) * (left - node) + d0 * (right - node) == 0`, passes `left, right` directly
//!   to `H::emit_h`, and authenticates the sibling via `NodeRangeAir` with `d0` / `active - d0`;
//! - Anchored directly by `target_root`: `is_end` asserts `height + 1 == end_h`, `p_b == end_idx`,
//!   and `next_node == target_root` in place (eliminating `SCHEMA_MERKLE_END` and any `path_id`).

use core::{borrow::Borrow, marker::PhantomData};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use protocol::chip::ChipIdentity;
use prover_core::ir::air::{AirSchema, NativeAir, NativeAirBuilder};

use crate::{
    air::{
        node_range::emit_node_range, pq_chip_identity, PQ_BUS_KIND, PQ_CHIP_MERKLE_STEP,
        PQ_CHIP_MERKLE_STEP_XMSS, SCHEMA_MERKLE_STEP, SCHEMA_MERKLE_VERIFY,
    },
    hash::{blake3::emit_u8_pair_range, PqHashCircuit},
    spec::{ADRS_DOMAIN, ADRS_TREE, NODE_LIMBS},
};

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct MerkleStepXmssCols<T> {
    pub active: T,
    pub is_start: T,
    pub is_end: T,
    pub pk_seed: [T; NODE_LIMBS],
    pub height: T,
    pub idx_b: [T; 3],
    pub p_b: [T; 3],
    pub d0: T,
    pub byte_xors: [T; 3],
    pub end_h: T,
    pub end_idx: [T; 3],
    pub node: [T; NODE_LIMBS],
    pub left: [T; NODE_LIMBS],
    pub right: [T; NODE_LIMBS],
    pub next_node: [T; NODE_LIMBS],
    pub out_hi: [T; NODE_LIMBS],
    pub target_root: [T; NODE_LIMBS],
}

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct MerkleStepSlhCols<T> {
    pub active: T,
    pub is_start: T,
    pub is_end: T,
    pub pk_seed: [T; NODE_LIMBS],
    /// Address context `[layer, tree_l1, tree_l2, tree_l3, l4, l5]`.
    /// Note: `ADRS_TREE` has `kp = 0`, so `l4 = tree[6], l5 = 0`; `ADRS_FORS_TREE` carries `kp`.
    pub ctx: [T; 6],
    pub adrs_type: T,
    pub height: T,
    pub idx_b: [T; 3],
    pub p_b: [T; 3],
    pub d0: T,
    pub byte_xors: [T; 3],
    pub end_h: T,
    pub end_idx: [T; 3],
    pub node: [T; NODE_LIMBS],
    pub left: [T; NODE_LIMBS],
    pub right: [T; NODE_LIMBS],
    pub next_node: [T; NODE_LIMBS],
    pub out_hi: [T; NODE_LIMBS],
    pub target_root: [T; NODE_LIMBS],
}

pub const MERKLE_STEP_XMSS_WIDTH: usize = core::mem::size_of::<MerkleStepXmssCols<u8>>();
pub const MERKLE_STEP_SLH_WIDTH: usize = core::mem::size_of::<MerkleStepSlhCols<u8>>();
const _: () = assert!(MERKLE_STEP_XMSS_WIDTH == 74 && MERKLE_STEP_XMSS_WIDTH <= 96);
const _: () = assert!(MERKLE_STEP_SLH_WIDTH == 81 && MERKLE_STEP_SLH_WIDTH <= 96);

#[derive(Clone, Copy, Debug, Default)]
pub struct MerkleStepAir<H: PqHashCircuit, const HAS_TREE: bool> {
    _hash: PhantomData<H>,
}

impl<H: PqHashCircuit, const HAS_TREE: bool> MerkleStepAir<H, HAS_TREE> {
    pub const fn new() -> Self {
        Self { _hash: PhantomData }
    }

    pub const fn col_width() -> usize {
        if HAS_TREE {
            MERKLE_STEP_SLH_WIDTH
        } else {
            MERKLE_STEP_XMSS_WIDTH
        }
    }
}

impl<F: Field, H: PqHashCircuit, const HAS_TREE: bool> BaseAir<F> for MerkleStepAir<H, HAS_TREE> {
    fn width(&self) -> usize {
        Self::col_width()
    }
}

impl<F: Field, H: PqHashCircuit, const HAS_TREE: bool> AirSchema<F> for MerkleStepAir<H, HAS_TREE> {
    fn identity(&self) -> ChipIdentity {
        let id = if HAS_TREE { PQ_CHIP_MERKLE_STEP } else { PQ_CHIP_MERKLE_STEP_XMSS };
        pq_chip_identity(id)
    }

    fn max_trace_log_height(&self) -> usize {
        20
    }
}

#[allow(clippy::too_many_arguments)]
fn build_merkle_step<AB: NativeAirBuilder, H: PqHashCircuit>(
    b: &mut AB,
    active: AB::VarMaybeExt,
    is_start: AB::VarMaybeExt,
    is_end: AB::VarMaybeExt,
    pk_seed: &[AB::VarMaybeExt; NODE_LIMBS],
    ctx: &[AB::VarMaybeExt; 6],
    adrs_type: AB::VarMaybeExt,
    height: AB::VarMaybeExt,
    idx_b: &[AB::VarMaybeExt; 3],
    p_b: &[AB::VarMaybeExt; 3],
    d0: AB::VarMaybeExt,
    byte_xors: &[AB::VarMaybeExt; 3],
    end_h: AB::VarMaybeExt,
    end_idx: &[AB::VarMaybeExt; 3],
    node: &[AB::VarMaybeExt; NODE_LIMBS],
    left: &[AB::VarMaybeExt; NODE_LIMBS],
    right: &[AB::VarMaybeExt; NODE_LIMBS],
    next_node: &[AB::VarMaybeExt; NODE_LIMBS],
    out_hi: &[AB::VarMaybeExt; NODE_LIMBS],
    target_root: &[AB::VarMaybeExt; NODE_LIMBS],
) where
    AB::F: PrimeField32,
{
    let one = AB::one_maybe();
    let kind = AB::VarMaybeExt::from(AB::F::from_canonical_u32(PQ_BUS_KIND));

    // 1. Boolean flags and padding-row zeroing.
    b.assert_zero(active.clone() * (active.clone() - one.clone()));
    for flag in [&is_start, &is_end, &d0] {
        b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
        b.assert_zero((one.clone() - active.clone()) * flag.clone());
    }

    // 2. Byte-checked 24-bit LSB halving: idx = 2 * p + d0 (max 33.5M << p).
    for k in 0..3 {
        emit_u8_pair_range(
            b,
            active.clone(),
            idx_b[k].clone(),
            p_b[k].clone(),
            byte_xors[k].clone(),
        );
    }
    let idx_val = idx_b[0].clone()
        + idx_b[1].clone() * AB::F::from_canonical_u32(256)
        + idx_b[2].clone() * AB::F::from_canonical_u32(65_536);
    let p_val = p_b[0].clone()
        + p_b[1].clone() * AB::F::from_canonical_u32(256)
        + p_b[2].clone() * AB::F::from_canonical_u32(65_536);
    b.when(active.clone()).assert_eq(idx_val, p_val * AB::F::from_canonical_u32(2) + d0.clone());

    // 3. Conditional child selection (degree 2):
    //    d0 == 0 -> left == node, right is sibling;
    //    d0 == 1 -> right == node, left is sibling.
    let active_minus_d0 = active.clone() - d0.clone();
    for i in 0..NODE_LIMBS {
        b.assert_zero(
            active_minus_d0.clone() * (left[i].clone() - node[i].clone())
                + d0.clone() * (right[i].clone() - node[i].clone()),
        );
    }

    // 4. Authenticate the witness sibling node via NodeRangeAir (affine multiplicities).
    emit_node_range(b, d0.clone(), left);
    emit_node_range(b, active_minus_d0, right);

    // 5. Evaluate H(pk_seed, Adrs16(adrs_type, ctx, height + 1, p), left, right) -> next_node.
    let next_h = height.clone() + one.clone();
    let adrs: [AB::VarMaybeExt; 8] = [
        AB::VarMaybeExt::from(AB::F::from_canonical_u32(ADRS_DOMAIN as u32))
            + adrs_type.clone()
            + ctx[0].clone() * AB::F::from_canonical_u32(256),
        ctx[1].clone(),
        ctx[2].clone(),
        ctx[3].clone(),
        ctx[4].clone(),
        ctx[5].clone(),
        next_h.clone() + p_b[0].clone() * AB::F::from_canonical_u32(256),
        p_b[1].clone() + p_b[2].clone() * AB::F::from_canonical_u32(256),
    ];
    H::emit_h(b, active.clone(), pk_seed, &adrs, left, right, next_node, out_hi);

    // 6. Bus helper for SCHEMA_MERKLE_VERIFY / SCHEMA_MERKLE_STEP (39 fields).
    let make_tuple = |schema: u32,
                      h: AB::VarMaybeExt,
                      cur_idx: &[AB::VarMaybeExt; 3],
                      cur_node: &[AB::VarMaybeExt; NODE_LIMBS]| {
        let mut t = Vec::with_capacity(39);
        t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(schema)));
        t.extend(pk_seed.iter().cloned());
        t.extend(ctx.iter().cloned());
        t.push(adrs_type.clone());
        t.push(h);
        t.extend(cur_idx.iter().cloned());
        t.extend(cur_node.iter().cloned());
        t.push(end_h.clone());
        t.extend(end_idx.iter().cloned());
        t.extend(target_root.iter().cloned());
        t
    };

    // Start rows receive SCHEMA_MERKLE_VERIFY; continuation rows receive SCHEMA_MERKLE_STEP.
    {
        let d = b.lookup_denominator(
            kind.clone(),
            make_tuple(SCHEMA_MERKLE_VERIFY, height.clone(), idx_b, node),
        );
        b.retain_precomputed(d);
        b.recv(is_start.clone());
    }
    {
        let d =
            b.lookup_denominator(kind.clone(), make_tuple(SCHEMA_MERKLE_STEP, height, idx_b, node));
        b.retain_precomputed(d);
        b.recv(active.clone() - is_start);
    }

    // Non-end rows send SCHEMA_MERKLE_STEP; end rows check root/height/index in place.
    {
        let d = b.lookup_denominator(
            kind,
            make_tuple(SCHEMA_MERKLE_STEP, next_h.clone(), p_b, next_node),
        );
        b.retain_precomputed(d);
        b.send(active - is_end.clone());
    }
    b.when(is_end.clone()).assert_eq(next_h, end_h.clone());
    for k in 0..3 {
        b.when(is_end.clone()).assert_eq(p_b[k].clone(), end_idx[k].clone());
    }
    for i in 0..NODE_LIMBS {
        b.when(is_end.clone()).assert_eq(next_node[i].clone(), target_root[i].clone());
    }
}

impl<AB: NativeAirBuilder, H: PqHashCircuit, const HAS_TREE: bool> NativeAir<AB>
    for MerkleStepAir<H, HAS_TREE>
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        Self::col_width()
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        H::HASH_MAX_BETA_POWER.max(42)
    }

    fn build(&self, b: &mut AB) {
        if HAS_TREE {
            let local: &MerkleStepSlhCols<AB::VarMaybeExt> = b.main().borrow();
            let c = local.clone();
            build_merkle_step::<AB, H>(
                b,
                c.active,
                c.is_start,
                c.is_end,
                &c.pk_seed,
                &c.ctx,
                c.adrs_type,
                c.height,
                &c.idx_b,
                &c.p_b,
                c.d0,
                &c.byte_xors,
                c.end_h,
                &c.end_idx,
                &c.node,
                &c.left,
                &c.right,
                &c.next_node,
                &c.out_hi,
                &c.target_root,
            );
        } else {
            let local: &MerkleStepXmssCols<AB::VarMaybeExt> = b.main().borrow();
            let c = local.clone();
            let zero = AB::zero_maybe();
            let ctx = [zero.clone(), zero.clone(), zero.clone(), zero.clone(), zero.clone(), zero];
            let adrs_type = AB::VarMaybeExt::from(AB::F::from_canonical_u32(ADRS_TREE as u32));
            build_merkle_step::<AB, H>(
                b,
                c.active,
                c.is_start,
                c.is_end,
                &c.pk_seed,
                &ctx,
                adrs_type,
                c.height,
                &c.idx_b,
                &c.p_b,
                c.d0,
                &c.byte_xors,
                c.end_h,
                &c.end_idx,
                &c.node,
                &c.left,
                &c.right,
                &c.next_node,
                &c.out_hi,
                &c.target_root,
            );
        }
    }
}
