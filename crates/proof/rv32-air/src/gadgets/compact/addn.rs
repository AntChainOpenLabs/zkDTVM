use std::marker::PhantomData;

use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use rv32::byte::ByteRecord;

use crate::gadgets::compact::CompactWord;

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct AddNOperationWithoutResult<T, const N: usize> {
    _p: PhantomData<T>,
}

impl<F: Field, const N: usize> AddNOperationWithoutResult<F, N> {
    pub fn populate(record: &mut impl ByteRecord, input: impl IntoIterator<Item = u32>) -> u32 {
        let (result, sum) = input.into_iter().fold((0u32, [0u32; 2]), |acc, input| {
            (acc.0.wrapping_add(input), [acc.1[0] + (input & 0xFFFFu32), acc.1[1] + (input >> 16)])
        });

        let mut carry = 0u32;
        let carry: [_; 2] = std::array::from_fn(|i| {
            carry = (sum[i] + carry) >> 16;
            carry as u8
        });

        if N > 2 {
            record.add_u8_range_checks(&carry);
        }

        result
    }
}

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct AddNOperation<T, const N: usize> {
    pub value: CompactWord<T>,
}

impl<F: Field, const N: usize> AddNOperation<F, N> {
    pub fn populate(
        &mut self,
        record: &mut impl ByteRecord,
        input: impl IntoIterator<Item = u32>,
    ) -> u32 {
        let result = AddNOperationWithoutResult::<F, N>::populate(record, input);
        self.value = result.into();
        for i in 0..2 {
            record.add_u16_range_check(((result >> (16 * i)) & 0xFFFFu32) as u16);
        }
        result
    }
}

// NativeAir three-phase helpers for AddNOperation{WithoutResult}

use crate::bytes::air::{
    slice_u16_range_lookup, slice_u16_range_precompute_lc, slice_u8_range_lookup,
    slice_u8_range_precompute_lc,
};
use prover_core::ir::air::NativeAirBuilder as _;

fn add_n_carries<AB: prover_core::ir::air::NativeAirBuilder>(
    input: &[CompactWord<AB::VarMaybeExt>],
    result: CompactWord<AB::VarMaybeExt>,
) -> [AB::VarMaybeExt; 2] {
    let sum = input.iter().fold([AB::zero_maybe(), AB::zero_maybe()], |[acc0, acc1], word| {
        [acc0 + word[0].clone(), acc1 + word[1].clone()]
    });
    let divisor = AB::VarMaybeExt::from(AB::F::from_canonical_u32(1u32 << 16).inverse());

    let carry_0 = (sum[0].clone() - result[0].clone()) * divisor.clone();
    let carry_1 = (sum[1].clone() + carry_0.clone() - result[1].clone()) * divisor;
    [carry_0, carry_1]
}

pub fn add_n_without_result_precompute_lc<AB: prover_core::ir::air::NativeAirBuilder>(
    builder: &mut AB,
    input: &[CompactWord<AB::VarMaybeExt>],
    result: CompactWord<AB::VarMaybeExt>,
) {
    if input.len() > 2 {
        let carry = add_n_carries::<AB>(input, result);
        slice_u8_range_precompute_lc(builder, &carry);
    }
}

pub fn add_n_without_result_gate_constraints<AB: prover_core::ir::air::NativeAirBuilder>(
    builder: &mut AB,
    input: &[CompactWord<AB::VarMaybeExt>],
    result: CompactWord<AB::VarMaybeExt>,
    is_real: AB::VarMaybeExt,
) {
    if input.len() == 2 {
        let carry = add_n_carries::<AB>(input, result);
        for limb in carry {
            builder.when(is_real.clone()).assert_zero(limb.clone() * (AB::one_maybe() - limb));
        }
    }
}

pub fn add_n_without_result_lookup<AB: prover_core::ir::air::NativeAirBuilder>(
    builder: &mut AB,
    is_real: AB::VarMaybeExt,
    n: usize,
) {
    if n > 2 {
        slice_u8_range_lookup(builder, is_real, 1);
    }
}

pub fn add_n_precompute_lc<AB: prover_core::ir::air::NativeAirBuilder>(
    builder: &mut AB,
    input: &[CompactWord<AB::VarMaybeExt>],
    result: CompactWord<AB::VarMaybeExt>,
) {
    add_n_without_result_precompute_lc(builder, input, result.clone());
    slice_u16_range_precompute_lc(builder, &result.0);
}

pub fn add_n_lookup<AB: prover_core::ir::air::NativeAirBuilder>(
    builder: &mut AB,
    is_real: AB::VarMaybeExt,
    n: usize,
) {
    add_n_without_result_lookup(builder, is_real.clone(), n);
    slice_u16_range_lookup(builder, is_real, 2);
}
