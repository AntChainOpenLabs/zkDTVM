use curves::params::{ArrayLength, FixedArray};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::NativeAirBuilder;
use rv32::byte::ByteRecord;

use crate::bytes::air::{bitvec_precompute_lc, u16_range_precompute_lc};

/// Strict comparison of equal-length little-endian limbs.
/// The delta is stored separately from the flags for limbs 1 through N.
#[derive(AlignedBorrow, Clone, Debug)]
#[repr(C)]
pub struct FieldLtU16<T, N: ArrayLength> {
    pub delta: T,
    pub flags: FixedArray<T, N>,
}

impl<T: Default, N: ArrayLength> Default for FieldLtU16<T, N> {
    fn default() -> Self {
        Self { delta: T::default(), flags: FixedArray::default() }
    }
}

impl<F: Field, N: ArrayLength> FieldLtU16<F, N> {
    pub fn populate(&mut self, left: &[u16], right: &[u16], bytes: &mut impl ByteRecord) {
        debug_assert_eq!(left.len(), N::LEN + 1);
        debug_assert_eq!(right.len(), N::LEN + 1);
        let index =
            left.iter().zip(right).rposition(|(a, b)| a != b).expect("strict limb comparison");
        let delta = right[index] - left[index] - 1;
        self.delta = F::from_canonical_u16(delta);
        self.flags.fill(F::zero());
        if index != 0 {
            self.flags[index - 1] = F::one();
        }
        for (group, flags) in self.flags.chunks(16).enumerate() {
            let bit = index.wrapping_sub(1 + group * 16);
            bytes.add_bit_vec_lookup(if bit < flags.len() { 1 << bit } else { 0 });
        }
        bytes.add_u16_range_check(delta);
    }
}

impl<T: AbstractField, N: ArrayLength> FieldLtU16<T, N> {
    pub fn precompute<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, builder: &mut AB) {
        for flags in self.flags.chunks(16) {
            bitvec_precompute_lc(builder, flags.to_vec());
        }
        u16_range_precompute_lc(builder, self.delta.clone());
    }

    pub fn eval<AB: NativeAirBuilder<VarMaybeExt = T>>(
        &self,
        builder: &mut AB,
        left: &[T],
        right: &[T],
        active: T,
    ) {
        assert_eq!(left.len(), N::LEN + 1);
        assert_eq!(right.len(), N::LEN + 1);
        let mut visited = AB::zero_maybe();
        let mut difference = AB::zero_maybe();
        for index in (1..left.len()).rev() {
            let flag = self.flags[index - 1].clone();
            visited = visited + flag.clone();
            let limb = right[index].clone() - left[index].clone();
            builder
                .assert_zero(active.clone() * (AB::one_maybe() - visited.clone()) * limb.clone());
            difference = difference + flag * limb;
        }
        let first = AB::one_maybe() - visited;
        builder.assert_zero(first.clone() * (first.clone() - AB::one_maybe()));
        difference = difference + first * (right[0].clone() - left[0].clone());
        builder.assert_zero(active * (difference - self.delta.clone() - AB::one_maybe()));
    }

    pub fn lookup<AB: NativeAirBuilder<VarMaybeExt = T>>(builder: &mut AB, active: T) {
        for _ in 0..N::LEN.div_ceil(16) + 1 {
            builder.send(active.clone());
        }
    }
}
