//! NativeAir adaptation of ShaExtendAir.

use core::borrow::Borrow;

use p3_field::AbstractField;
use prover_core::ir::air::NativeAirBuilder;

use crate::{
    gadgets::compact::{
        add_n_without_result_lookup, add_n_without_result_precompute_lc, compact_word_to_arr,
        fixed_rotate_right_gate_constraints, fixed_rotate_right_lookup,
        fixed_rotate_right_precompute_lc, fixed_rotate_right_result,
        fixed_shift_right_gate_constraints, fixed_shift_right_lookup,
        fixed_shift_right_precompute_lc, word_to_compact, xor_n_lookup, xor_n_precompute_lc,
        CompactWord,
    },
    precompiles::sha256::extend::ShaExtendCols,
};

#[derive(Clone, Copy, Default)]
pub struct ShaExtendAir;

fn shift_result_compact<AB: NativeAirBuilder>(
    cols: &crate::gadgets::compact::FixedShiftRightOperation<AB::VarMaybeExt>,
    input: CompactWord<AB::VarMaybeExt>,
    rotation: usize,
) -> CompactWord<AB::VarMaybeExt> {
    let num_bytes_to_rotate = rotation / 16;
    let num_bits_to_rotate = rotation % 16;
    let split = AB::VarMaybeExt::from(AB::F::from_canonical_u32(1u32 << num_bits_to_rotate));
    let glue = AB::VarMaybeExt::from(AB::F::from_canonical_u32(1u32 << (16 - num_bits_to_rotate)));
    let lower_bits_1 = if num_bytes_to_rotate + 1 < 2 {
        input[num_bytes_to_rotate + 1].clone() - cols.higher_bits[1].clone() * split
    } else {
        AB::zero_maybe()
    };
    CompactWord([cols.higher_bits[0].clone() + lower_bits_1 * glue, cols.higher_bits[1].clone()])
}

impl ShaExtendAir {
    pub(crate) fn eval<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        reserved_row: &[AB::VarMaybeExt],
    ) {
        let local_binding = reserved_row;
        let local: &ShaExtendCols<AB::VarMaybeExt> =
            local_binding[..size_of::<ShaExtendCols<u8>>()].borrow();

        let is_real = local.is_real.clone();
        builder.assert_zero(is_real.clone() * (AB::one_maybe() - is_real.clone()));

        eval_computation(builder, local);
    }
}

// Shared SHA-256 extension precompute helpers.
pub(crate) fn precompute_computation<AB: NativeAirBuilder>(
    builder: &mut AB,
    local: &ShaExtendCols<AB::VarMaybeExt>,
) {
    let w_i_minus_15 = CompactWord(local.w_i_minus_15.0.clone());
    let w_i_minus_2 = CompactWord(local.w_i_minus_2.0.clone());
    let w_i_minus_16 = CompactWord(local.w_i_minus_16.0.clone());
    let w_i_minus_7 = CompactWord(local.w_i_minus_7.0.clone());
    let w_i = CompactWord(local.w_i.0.clone());

    fixed_rotate_right_precompute_lc(builder, &local.w_i_minus_15_rr_7, w_i_minus_15.clone(), 7);
    fixed_rotate_right_precompute_lc(builder, &local.w_i_minus_15_rr_18, w_i_minus_15.clone(), 18);
    fixed_shift_right_precompute_lc(builder, &local.w_i_minus_15_rs_3, w_i_minus_15.clone(), 3);

    let s0_inputs = [
        compact_word_to_arr::<AB>(
            &fixed_rotate_right_result::<AB>(&local.w_i_minus_15_rr_7, &w_i_minus_15, 7),
            &local.w_i_minus_15_rr_7_witness,
        ),
        compact_word_to_arr::<AB>(
            &fixed_rotate_right_result::<AB>(&local.w_i_minus_15_rr_18, &w_i_minus_15, 18),
            &local.w_i_minus_15_rr_18_witness,
        ),
        compact_word_to_arr::<AB>(
            &shift_result_compact::<AB>(&local.w_i_minus_15_rs_3, w_i_minus_15, 3),
            &local.w_i_minus_15_rs_3_witness,
        ),
    ];
    let s0_results = [local.s0.value[0].0.clone(), local.s0.value[1].0.clone()];
    let s0_acc = [s0_inputs[0].clone(), s0_results[0].clone()];
    let s0_rhs = [s0_inputs[1].clone(), s0_inputs[2].clone()];
    xor_n_precompute_lc(builder, &s0_results, &s0_acc, &s0_rhs);

    fixed_rotate_right_precompute_lc(builder, &local.w_i_minus_2_rr_17, w_i_minus_2.clone(), 17);
    fixed_rotate_right_precompute_lc(builder, &local.w_i_minus_2_rr_19, w_i_minus_2.clone(), 19);
    fixed_shift_right_precompute_lc(builder, &local.w_i_minus_2_rs_10, w_i_minus_2.clone(), 10);

    let s1_inputs = [
        compact_word_to_arr::<AB>(
            &fixed_rotate_right_result::<AB>(&local.w_i_minus_2_rr_17, &w_i_minus_2, 17),
            &local.w_i_minus_2_rr_17_witness,
        ),
        compact_word_to_arr::<AB>(
            &fixed_rotate_right_result::<AB>(&local.w_i_minus_2_rr_19, &w_i_minus_2, 19),
            &local.w_i_minus_2_rr_19_witness,
        ),
        compact_word_to_arr::<AB>(
            &shift_result_compact::<AB>(&local.w_i_minus_2_rs_10, w_i_minus_2, 10),
            &local.w_i_minus_2_rs_10_witness,
        ),
    ];
    let s1_results = [local.s1.value[0].0.clone(), local.s1.value[1].0.clone()];
    let s1_acc = [s1_inputs[0].clone(), s1_results[0].clone()];
    let s1_rhs = [s1_inputs[1].clone(), s1_inputs[2].clone()];
    xor_n_precompute_lc(builder, &s1_results, &s1_acc, &s1_rhs);

    let s0 = word_to_compact::<AB>(&local.s0.value[1]);
    let s1 = word_to_compact::<AB>(&local.s1.value[1]);
    let add_inputs = [w_i_minus_16, s0, w_i_minus_7, s1];
    add_n_without_result_precompute_lc(builder, &add_inputs, w_i);
}

pub(super) fn eval_computation<AB: NativeAirBuilder>(
    builder: &mut AB,
    local: &ShaExtendCols<AB::VarMaybeExt>,
) {
    let w_i_minus_15 = CompactWord(local.w_i_minus_15.0.clone());
    let w_i_minus_2 = CompactWord(local.w_i_minus_2.0.clone());

    fixed_rotate_right_gate_constraints(builder, &local.w_i_minus_15_rr_7, w_i_minus_15.clone(), 7);
    fixed_rotate_right_gate_constraints(
        builder,
        &local.w_i_minus_15_rr_18,
        w_i_minus_15.clone(),
        18,
    );
    fixed_shift_right_gate_constraints(builder, &local.w_i_minus_15_rs_3, w_i_minus_15, 3);
    fixed_rotate_right_gate_constraints(builder, &local.w_i_minus_2_rr_17, w_i_minus_2.clone(), 17);
    fixed_rotate_right_gate_constraints(builder, &local.w_i_minus_2_rr_19, w_i_minus_2.clone(), 19);
    fixed_shift_right_gate_constraints(builder, &local.w_i_minus_2_rs_10, w_i_minus_2, 10);
}

pub(crate) fn lookup_computation<AB: NativeAirBuilder>(builder: &mut AB, is_real: AB::VarMaybeExt) {
    fixed_rotate_right_lookup(builder, is_real.clone(), 7);
    fixed_rotate_right_lookup(builder, is_real.clone(), 18);
    fixed_shift_right_lookup(builder, is_real.clone(), 3);
    xor_n_lookup(builder, is_real.clone(), 3);

    fixed_rotate_right_lookup(builder, is_real.clone(), 17);
    fixed_rotate_right_lookup(builder, is_real.clone(), 19);
    fixed_shift_right_lookup(builder, is_real.clone(), 10);
    xor_n_lookup(builder, is_real.clone(), 3);

    add_n_without_result_lookup(builder, is_real, 4);
}
