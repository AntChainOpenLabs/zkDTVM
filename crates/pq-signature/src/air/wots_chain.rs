//! `WotsChainAir<H, const HAS_TREE: bool>` (Head + Tail; XMSS 79 cols / SLH 83 cols, `<= 96`).
//!
//! Executes one complete `w = 4` WOTS+C chain per row using fixed hash steps `k in {0, 1, 2}`:
//! - Three monotone booleans `s0 <= s1 <= s2 <= active` define `digit = 3 * active - (s0 + s1 + s2)`
//!   in `{0, 1, 2, 3}` without any lookup table.
//! - Four state slots `x[0..4]` hold the chain progression so `x[3]` is always the chain tip
//!   (saving 8 columns), and step `k` executes `H::emit_f` with multiplicity `s_k` and constant
//!   `hash_step = k` matching `spec::wots::wots_pk_from_sig`.
//! - The witness signature input sits at `x[digit]` and is range-authenticated exactly once via
//!   `NodeRangeAir` using the affine one-hot selectors `(s0, s1 - s0, s2 - s1, active - s2)`.

use core::{borrow::Borrow, marker::PhantomData};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use protocol::chip::ChipIdentity;
use prover_core::ir::air::{AirSchema, NativeAir, NativeAirBuilder};

use crate::{
    air::{
        node_range::emit_node_range, pq_chip_identity, PQ_BUS_KIND, PQ_CHIP_SLH_WOTS_CHAIN,
        PQ_CHIP_SLH_WOTS_CHAIN_TAIL, PQ_CHIP_WOTS_CHAIN, PQ_CHIP_WOTS_CHAIN_TAIL,
        SCHEMA_MULTI_LEAF, SCHEMA_WOTS_DIGIT,
    },
    hash::PqHashCircuit,
    spec::{ADRS_DOMAIN, ADRS_WOTS_HASH, NODE_LIMBS},
};

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct WotsChainXmssCols<T> {
    pub active: T,
    pub s0: T,
    pub s1: T,
    pub s2: T,
    pub pk_seed: [T; NODE_LIMBS],
    /// XMSS key-pair address limbs `[l4, l5]` (`layer = 0, tree = 0`).
    pub kp_ctx: [T; 2],
    pub out_pk: [T; NODE_LIMBS],
    pub chain_idx: T,
    pub x: [[T; NODE_LIMBS]; 4],
    pub hi: [[T; NODE_LIMBS]; 3],
}

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct WotsChainSlhCols<T> {
    pub active: T,
    pub s0: T,
    pub s1: T,
    pub s2: T,
    pub pk_seed: [T; NODE_LIMBS],
    /// Full address context `[layer, tree_l1, tree_l2, tree_l3, l4, l5]`.
    pub ctx: [T; 6],
    pub out_pk: [T; NODE_LIMBS],
    pub chain_idx: T,
    pub x: [[T; NODE_LIMBS]; 4],
    pub hi: [[T; NODE_LIMBS]; 3],
}

pub const WOTS_CHAIN_XMSS_WIDTH: usize = core::mem::size_of::<WotsChainXmssCols<u8>>();
pub const WOTS_CHAIN_SLH_WIDTH: usize = core::mem::size_of::<WotsChainSlhCols<u8>>();
const _: () = assert!(WOTS_CHAIN_XMSS_WIDTH == 79 && WOTS_CHAIN_XMSS_WIDTH <= 96);
const _: () = assert!(WOTS_CHAIN_SLH_WIDTH == 83 && WOTS_CHAIN_SLH_WIDTH <= 96);

#[derive(Clone, Copy, Debug)]
pub struct WotsChainAir<H: PqHashCircuit, const HAS_TREE: bool> {
    pub is_tail: bool,
    _hash: PhantomData<H>,
}

impl<H: PqHashCircuit, const HAS_TREE: bool> WotsChainAir<H, HAS_TREE> {
    pub const fn head() -> Self {
        Self { is_tail: false, _hash: PhantomData }
    }

    pub const fn tail() -> Self {
        Self { is_tail: true, _hash: PhantomData }
    }

    pub const fn col_width() -> usize {
        if HAS_TREE {
            WOTS_CHAIN_SLH_WIDTH
        } else {
            WOTS_CHAIN_XMSS_WIDTH
        }
    }
}

impl<F: Field, H: PqHashCircuit, const HAS_TREE: bool> BaseAir<F> for WotsChainAir<H, HAS_TREE> {
    fn width(&self) -> usize {
        Self::col_width()
    }
}

impl<F: Field, H: PqHashCircuit, const HAS_TREE: bool> AirSchema<F> for WotsChainAir<H, HAS_TREE> {
    fn identity(&self) -> ChipIdentity {
        let id = match (HAS_TREE, self.is_tail) {
            (false, false) => PQ_CHIP_WOTS_CHAIN,
            (false, true) => PQ_CHIP_WOTS_CHAIN_TAIL,
            (true, false) => PQ_CHIP_SLH_WOTS_CHAIN,
            (true, true) => PQ_CHIP_SLH_WOTS_CHAIN_TAIL,
        };
        pq_chip_identity(id)
    }

    fn max_trace_log_height(&self) -> usize {
        20
    }
}

#[allow(clippy::too_many_arguments)]
fn build_wots_chain<AB: NativeAirBuilder, H: PqHashCircuit>(
    b: &mut AB,
    active: AB::VarMaybeExt,
    s: [AB::VarMaybeExt; 3],
    pk_seed: &[AB::VarMaybeExt; NODE_LIMBS],
    ctx: &[AB::VarMaybeExt; 6],
    out_pk: &[AB::VarMaybeExt; NODE_LIMBS],
    chain_idx: AB::VarMaybeExt,
    x: &[[AB::VarMaybeExt; NODE_LIMBS]; 4],
    hi: &[[AB::VarMaybeExt; NODE_LIMBS]; 3],
) where
    AB::F: PrimeField32,
{
    let one = AB::one_maybe();
    let zero = AB::zero_maybe();
    let kind = AB::VarMaybeExt::from(AB::F::from_canonical_u32(PQ_BUS_KIND));

    // 1. Booleanity & monotone ladder: 0 <= s0 <= s1 <= s2 <= active <= 1.
    b.assert_zero(active.clone() * (active.clone() - one.clone()));
    for sk in &s {
        b.assert_zero(sk.clone() * (sk.clone() - one.clone()));
    }
    b.assert_zero(s[0].clone() * (one.clone() - s[1].clone()));
    b.assert_zero(s[1].clone() * (one.clone() - s[2].clone()));
    b.assert_zero(s[2].clone() * (one.clone() - active.clone()));

    let digit = active.clone() * AB::F::from_canonical_u32(3)
        - (s[0].clone() + s[1].clone() + s[2].clone());

    // 2. Receive SCHEMA_WOTS_DIGIT(pk_seed[8], ctx[6], out_pk[8], chain_idx, digit).
    {
        let mut t = Vec::with_capacity(25);
        t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_WOTS_DIGIT)));
        t.extend(pk_seed.iter().cloned());
        t.extend(ctx.iter().cloned());
        t.extend(out_pk.iter().cloned());
        t.push(chain_idx.clone());
        t.push(digit);
        let d = b.lookup_denominator(kind.clone(), t);
        b.retain_precomputed(d);
        b.recv(active.clone());
    }

    // 3. Authenticate the witness signature input node x[digit] exactly once via NodeRangeAir.
    emit_node_range(b, s[0].clone(), &x[0]);
    emit_node_range(b, s[1].clone() - s[0].clone(), &x[1]);
    emit_node_range(b, s[2].clone() - s[1].clone(), &x[2]);
    emit_node_range(b, active.clone() - s[2].clone(), &x[3]);

    // 4. Execute WOTS+C hash steps k in {0, 1, 2} with fixed step index `k` and multiplicity `s[k]`.
    let adrs0 =
        AB::VarMaybeExt::from(AB::F::from_canonical_u32((ADRS_DOMAIN | ADRS_WOTS_HASH) as u32))
            + ctx[0].clone() * AB::F::from_canonical_u32(256);
    for k in 0..3 {
        let adrs_k: [AB::VarMaybeExt; 8] = [
            adrs0.clone(),
            ctx[1].clone(),
            ctx[2].clone(),
            ctx[3].clone(),
            ctx[4].clone(),
            ctx[5].clone(),
            chain_idx.clone() + AB::VarMaybeExt::from(AB::F::from_canonical_u32((k as u32) * 256)),
            zero.clone(),
        ];
        H::emit_f(b, s[k].clone(), pk_seed, &adrs_k, &x[k], &x[k + 1], &hi[k]);
    }

    // 5. Send the chain tip x[3] to Blake3MultiLeafAir.
    {
        let mut t = Vec::with_capacity(26);
        t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_MULTI_LEAF)));
        t.extend(pk_seed.iter().cloned());
        t.extend(out_pk.iter().cloned());
        t.push(chain_idx);
        t.extend(x[3].iter().cloned());
        let d = b.lookup_denominator(kind, t);
        b.retain_precomputed(d);
        b.send(active);
    }
}

impl<AB: NativeAirBuilder, H: PqHashCircuit, const HAS_TREE: bool> NativeAir<AB>
    for WotsChainAir<H, HAS_TREE>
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
        H::HASH_MAX_BETA_POWER.max(28)
    }

    fn build(&self, b: &mut AB) {
        if HAS_TREE {
            let local: &WotsChainSlhCols<AB::VarMaybeExt> = b.main().borrow();
            let c = local.clone();
            build_wots_chain::<AB, H>(
                b,
                c.active,
                [c.s0, c.s1, c.s2],
                &c.pk_seed,
                &c.ctx,
                &c.out_pk,
                c.chain_idx,
                &c.x,
                &c.hi,
            );
        } else {
            let local: &WotsChainXmssCols<AB::VarMaybeExt> = b.main().borrow();
            let c = local.clone();
            let zero = AB::zero_maybe();
            let ctx = [
                zero.clone(),
                zero.clone(),
                zero.clone(),
                zero,
                c.kp_ctx[0].clone(),
                c.kp_ctx[1].clone(),
            ];
            build_wots_chain::<AB, H>(
                b,
                c.active,
                [c.s0, c.s1, c.s2],
                &c.pk_seed,
                &ctx,
                &c.out_pk,
                c.chain_idx,
                &c.x,
                &c.hi,
            );
        }
    }
}
