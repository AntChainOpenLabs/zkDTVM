//! `WotsThirdAir` (55 columns, 2 leaf groups, 3 rows per WOTS+C instance).
//!
//! Splits the 18-byte (`9 x u16` limb) WOTS+C message digest into three thirds:
//! - third 0 (`t0 = 1`): limbs `0..3` -> 24 digits (`0..24`), all 24 sent to `WotsChainAir`;
//! - third 1 (`t1 = 1`): limbs `3..6` -> 24 digits (`24..48`), all 24 sent to `WotsChainAir`;
//! - third 2 (`t2 = 1`): limbs `6..9` -> 23 active digits (`48..71`) sent to `WotsChainAir`,
//!   while the unused 72nd 2-bit slot `digits[23]` is range-constrained to `{0, 1, 2, 3}` via
//!   two boolean bits (`d23_b0, d23_b1`) and excluded from `part_sum`.
//!
//! Soundness:
//! - Every sent digit `0..71` is forced into `{0, 1, 2, 3}` by `WotsChainAir`'s monotone booleans;
//! - Slot `23` is forced into `{0, 1, 2, 3}` by `d23_b0, d23_b1`;
//! - Therefore `sum_{m=0..8} 4^m * digits[8j + m] < 65536 << p` is unique modulo `p`, and
//!   `part_sum <= 72` so `sum0 + sum1 + sum2 <= 213 << p` never wraps.

use core::borrow::Borrow;
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use protocol::chip::ChipIdentity;
use prover_core::ir::air::{AirSchema, NativeAir, NativeAirBuilder};

use crate::{
    air::{
        pq_chip_identity, PQ_BUS_KIND, PQ_CHIP_WOTS_THIRD, SCHEMA_WOTS_DIGIT, SCHEMA_WOTS_THIRD,
    },
    spec::NODE_LIMBS,
};

#[repr(C)]
#[derive(AlignedBorrow, Clone, Debug)]
pub struct WotsThirdCols<T> {
    /// One-hot third selector (`active = t0 + t1 + t2`).
    pub t0: T,
    pub t1: T,
    pub t2: T,
    pub pk_seed: [T; NODE_LIMBS],
    /// Address context `[layer, tree_l1, tree_l2, tree_l3, l4, l5]` (`0` in `[0..4]` for XMSS).
    pub ctx: [T; 6],
    pub out_pk: [T; NODE_LIMBS],
    /// Three `u16` limbs belonging to this third.
    pub limbs: [T; 3],
    /// 24 little-endian 2-bit digits (`digits[8*j + m]` is bits `2m..2m+2` of `limbs[j]`).
    pub digits: [T; 24],
    /// Boolean bits pinning `digits[23] = d23_b0 + 2 * d23_b1` in `{0, 1, 2, 3}`.
    pub d23_b0: T,
    pub d23_b1: T,
    /// Partial step sum `sum (3 - d_k)` over the active digits of this third.
    pub part_sum: T,
}

pub const WOTS_THIRD_WIDTH: usize = core::mem::size_of::<WotsThirdCols<u8>>();
const _: () = assert!(WOTS_THIRD_WIDTH == 55 && WOTS_THIRD_WIDTH <= 96);

#[derive(Clone, Copy, Debug, Default)]
pub struct WotsThirdAir;

impl<F: Field> BaseAir<F> for WotsThirdAir {
    fn width(&self) -> usize {
        WOTS_THIRD_WIDTH
    }
}

impl<F: Field> AirSchema<F> for WotsThirdAir {
    fn identity(&self) -> ChipIdentity {
        pq_chip_identity(PQ_CHIP_WOTS_THIRD)
    }
    fn max_trace_log_height(&self) -> usize {
        20
    }
}

impl<AB: NativeAirBuilder> NativeAir<AB> for WotsThirdAir
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        WOTS_THIRD_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        32
    }

    fn build(&self, b: &mut AB) {
        let local: &WotsThirdCols<AB::VarMaybeExt> = b.main().borrow();
        let c = local.clone();
        let one = AB::one_maybe();
        let zero = AB::zero_maybe();
        let kind = AB::VarMaybeExt::from(AB::F::from_canonical_u32(PQ_BUS_KIND));

        // 1. One-hot third selector: t0, t1, t2 in {0, 1} and active = t0 + t1 + t2 in {0, 1}.
        let active = c.t0.clone() + c.t1.clone() + c.t2.clone();
        let t01 = c.t0.clone() + c.t1.clone();
        b.assert_zero(c.t0.clone() * (c.t0.clone() - one.clone()));
        b.assert_zero(c.t1.clone() * (c.t1.clone() - one.clone()));
        b.assert_zero(c.t2.clone() * (c.t2.clone() - one.clone()));
        b.assert_zero(active.clone() * (active.clone() - one.clone()));

        // 2. Pin digits[23] in {0, 1, 2, 3} so third 2's unused top 2 bits cannot overflow.
        b.assert_zero(c.d23_b0.clone() * (c.d23_b0.clone() - one.clone()));
        b.assert_zero(c.d23_b1.clone() * (c.d23_b1.clone() - one.clone()));
        b.when(active.clone()).assert_eq(
            c.digits[23].clone(),
            c.d23_b0.clone() + c.d23_b1.clone() * AB::F::from_canonical_u32(2),
        );

        // 3. Reconstruct each u16 limb from its 8 little-endian 2-bit digits.
        for j in 0..3 {
            let mut acc = zero.clone();
            for m in 0..8 {
                let weight = 1u32 << (2 * m);
                acc += c.digits[8 * j + m].clone() * AB::F::from_canonical_u32(weight);
            }
            b.when(active.clone()).assert_eq(c.limbs[j].clone(), acc);
        }

        // 4. Degree-2 partial step sum:
        //    active * part_sum == sum_{k=0..23} active * (3 - d_k) + (t0 + t1) * (3 - d_23).
        let three = AB::VarMaybeExt::from(AB::F::from_canonical_u32(3));
        let mut digit_sum_0_22 = zero.clone();
        for k in 0..23 {
            digit_sum_0_22 += c.digits[k].clone();
        }
        let expected_0_22 = active.clone()
            * (AB::VarMaybeExt::from(AB::F::from_canonical_u32(69)) - digit_sum_0_22);
        let expected_23 = t01.clone() * (three - c.digits[23].clone());
        b.assert_zero(active.clone() * c.part_sum.clone() - expected_0_22 - expected_23);

        // 5. Receive SCHEMA_WOTS_THIRD(pk_seed[8], ctx[6], out_pk[8], third_id, limbs[3], part_sum).
        let third_id = c.t1.clone() + c.t2.clone() * AB::F::from_canonical_u32(2);
        {
            let mut t = Vec::with_capacity(28);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_WOTS_THIRD)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.ctx.iter().cloned());
            t.extend(c.out_pk.iter().cloned());
            t.push(third_id);
            t.extend(c.limbs.iter().cloned());
            t.push(c.part_sum.clone());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            b.recv(active.clone());
        }

        // 6. Send SCHEMA_WOTS_DIGIT(pk_seed[8], ctx[6], out_pk[8], base + k, digits[k]).
        //    Digits 0..23 send with multiplicity `active`; digit 23 sends only for thirds 0 and 1.
        let base = c.t1.clone() * AB::F::from_canonical_u32(24)
            + c.t2.clone() * AB::F::from_canonical_u32(48);
        for k in 0..24 {
            let mut t = Vec::with_capacity(25);
            t.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(SCHEMA_WOTS_DIGIT)));
            t.extend(c.pk_seed.iter().cloned());
            t.extend(c.ctx.iter().cloned());
            t.extend(c.out_pk.iter().cloned());
            t.push(base.clone() + AB::VarMaybeExt::from(AB::F::from_canonical_usize(k)));
            t.push(c.digits[k].clone());
            let d = b.lookup_denominator(kind.clone(), t);
            b.retain_precomputed(d);
            let mult = if k < 23 { active.clone() } else { t01.clone() };
            b.send(mult);
        }
    }
}
