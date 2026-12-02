//! SHA-256 compression round constraints. The controller binds the first and
//! final states and owns request memory access.

use crate::precompiles::ram::{ram_lookup, retain_hash_link, RamBindings};
use core::borrow::Borrow;

use p3_field::AbstractField;
use prover_core::{
    ir::air::{NativeAirBuilder, RowColumn},
    InteractionKind,
};

use crate::{
    bytes::air::{
        bitvec_lookup, bitvec_precompute_lc, slice_u16_range_lookup, slice_u16_range_precompute_lc,
    },
    gadgets::compact::{
        add_n_lookup, add_n_precompute_lc, add_n_without_result_gate_constraints, and_n_lookup,
        and_n_precompute_lc, compact_word_to_arr, fixed_rotate_right_gate_constraints,
        fixed_rotate_right_lookup, fixed_rotate_right_precompute_lc, fixed_rotate_right_result,
        word_to_compact, xor_n_lookup, xor_n_precompute_lc, CompactWord,
    },
};

use super::{
    columns::{ShaCompressCols, NUM_SHA_COMPRESS_COLS},
    SHA_COMPRESS_K,
};

/// The round relation carries four selectors and eight two-limb state words.
const MAX_LOOKUP_VALUES: usize = 20;

/// Constraints for one SHA-256 compression round.
#[derive(Clone, Copy, Default)]
pub struct ShaCompressAir;

impl ShaCompressAir {
    pub(crate) fn required_max_beta_power(&self) -> usize {
        MAX_LOOKUP_VALUES + 1
    }

    pub(crate) fn projection_columns(&self) -> Vec<RowColumn> {
        (0..NUM_SHA_COMPRESS_COLS).map(RowColumn::Main).collect()
    }

    // Phase 1: precompute_lc

    pub(crate) fn precompute_lc<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        main: &[AB::VarMaybeExt],
        ram: &mut RamBindings<'_, AB>,
    ) {
        let local: &ShaCompressCols<AB::VarMaybeExt> =
            main[..size_of::<ShaCompressCols<u8>>()].borrow();

        let step_lo = local.step_lo.clone();
        let step_hi = local.step_hi.clone();
        let w_ptr = local.w_ptr.clone();
        let i = round_index::<AB>(main);

        // #1: recv(ShaCompress) — [step_lo, step_hi, w_ptr, i, a, b, c, d, e, f, g, h]
        let mut recv_values = vec![step_lo.clone(), step_hi.clone(), w_ptr.clone(), i.clone()];
        // Add a-h as compact words (2 limbs each)
        for word in [&local.a, &local.b, &local.c, &local.d, &local.e, &local.f, &local.g, &local.h]
        {
            recv_values.push(word.0[0].clone());
            recv_values.push(word.0[1].clone());
        }
        retain_hash_link(builder, InteractionKind::ShaCompress, recv_values);

        // #2: send(ShaCompress) — [step_lo, step_hi, w_ptr, i+1, new_a, b, c, d, new_e, f, g, h]
        let i_plus_one = i.clone() + AB::VarMaybeExt::from(AB::F::one());
        let mut send_values = vec![step_lo.clone(), step_hi.clone(), w_ptr.clone(), i_plus_one];
        // new_a = next_a.value, new_e = d_add_temp1.value
        for word in [
            &local.next_a.value,
            &local.a,
            &local.b,
            &local.c,
            &local.d_add_temp1.value,
            &local.e,
            &local.f,
            &local.g,
        ] {
            send_values.push(word.0[0].clone());
            send_values.push(word.0[1].clone());
        }
        retain_hash_link(builder, InteractionKind::ShaCompress, send_values);

        // #3: memory_read — w[i] access
        let addr = w_ptr + i * AB::VarMaybeExt::from(AB::F::from_canonical_u32(4));
        ram.bind_limbs(builder, addr, local.w.0.clone(), local.w.0.clone());
        slice_u16_range_precompute_lc(builder, &local.w.0);
        precompute_computation(builder, local);
    }

    // Phase 2: eval — gate constraints

    pub(crate) fn eval<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        reserved_row: &[AB::VarMaybeExt],
        _precomputed_row: &[AB::VarExt],
    ) {
        let local_binding = reserved_row;
        let local: &ShaCompressCols<AB::VarMaybeExt> =
            local_binding[..size_of::<ShaCompressCols<u8>>()].borrow();

        eval_selection(builder, local);
        eval_computation(builder, local);
    }

    // Phase 3: lookup — declare send/recv multiplicities

    pub(crate) fn lookup<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        reserved_row: &[AB::VarMaybeExt],
        _check_before: bool,
    ) {
        let local_binding = reserved_row;
        let local: &ShaCompressCols<AB::VarMaybeExt> =
            local_binding[..size_of::<ShaCompressCols<u8>>()].borrow();

        let is_real = local.is_real.clone();

        // #1: recv(ShaCompress)
        builder.recv(is_real.clone());

        // #2: send(ShaCompress)
        builder.send(is_real.clone());

        // #3: memory_read
        ram_lookup(builder, is_real.clone(), false);
        slice_u16_range_lookup(builder, is_real.clone(), 2);

        lookup_computation(builder, is_real);
    }
}

pub(crate) fn round_index<AB: NativeAirBuilder>(row: &[AB::VarMaybeExt]) -> AB::VarMaybeExt {
    let local: &ShaCompressCols<AB::VarMaybeExt> = row[..NUM_SHA_COMPRESS_COLS].borrow();
    local
        .round_digits
        .iter()
        .enumerate()
        .flat_map(|(j, flags)| {
            flags.iter().enumerate().map(move |(digit, flag)| {
                flag.clone() * AB::F::from_canonical_usize((digit + 1) << (2 * j))
            })
        })
        .sum()
}

fn selectors<AB: NativeAirBuilder>(
    local: &ShaCompressCols<AB::VarMaybeExt>,
) -> [[AB::VarMaybeExt; 4]; 3] {
    core::array::from_fn(|j| {
        let flags = &local.round_digits[j];
        let sum = flags.iter().cloned().sum::<AB::VarMaybeExt>();
        std::array::from_fn(|i| {
            if i == 0 {
                local.is_real.clone() - sum.clone()
            } else {
                flags[i - 1].clone()
            }
        })
    })
}

fn compact_sum<AB: NativeAirBuilder>(
    left: [AB::VarMaybeExt; 4],
    right: [AB::VarMaybeExt; 4],
) -> CompactWord<AB::VarMaybeExt> {
    let base = AB::F::from_canonical_u32(256);
    CompactWord(std::array::from_fn(|i| {
        left[2 * i].clone()
            + right[2 * i].clone()
            + (left[2 * i + 1].clone() + right[2 * i + 1].clone()) * base
    }))
}

fn majority<AB: NativeAirBuilder>(
    local: &ShaCompressCols<AB::VarMaybeExt>,
) -> CompactWord<AB::VarMaybeExt> {
    let a = compact_word_to_arr::<AB>(&local.a, &local.a_witness);
    let b = compact_word_to_arr::<AB>(&local.b, &local.b_witness);
    let xor = &local.a_xor_b.value[0].0;
    let half = AB::F::two().inverse();
    compact_sum::<AB>(
        std::array::from_fn(|i| (a[i].clone() + b[i].clone() - xor[i].clone()) * half),
        local.c_and_a_xor_b.value[0].0.clone(),
    )
}

// Shared SHA-256 compression precompute helpers.
pub(super) fn precompute_computation<AB: NativeAirBuilder>(
    builder: &mut AB,
    local: &ShaCompressCols<AB::VarMaybeExt>,
) {
    bitvec_precompute_lc(builder, selectors::<AB>(local).into_iter().flatten().collect());
    // Operation precompute_lc calls

    // FixedRotateRight operations
    fixed_rotate_right_precompute_lc::<AB>(
        builder,
        &local.e_rr_6,
        CompactWord([local.e.0[0].clone(), local.e.0[1].clone()]),
        6,
    );
    fixed_rotate_right_precompute_lc::<AB>(
        builder,
        &local.e_rr_11,
        CompactWord([local.e.0[0].clone(), local.e.0[1].clone()]),
        11,
    );
    fixed_rotate_right_precompute_lc::<AB>(
        builder,
        &local.e_rr_25,
        CompactWord([local.e.0[0].clone(), local.e.0[1].clone()]),
        25,
    );
    fixed_rotate_right_precompute_lc::<AB>(
        builder,
        &local.a_rr_2,
        CompactWord([local.a.0[0].clone(), local.a.0[1].clone()]),
        2,
    );
    fixed_rotate_right_precompute_lc::<AB>(
        builder,
        &local.a_rr_13,
        CompactWord([local.a.0[0].clone(), local.a.0[1].clone()]),
        13,
    );
    fixed_rotate_right_precompute_lc::<AB>(
        builder,
        &local.a_rr_22,
        CompactWord([local.a.0[0].clone(), local.a.0[1].clone()]),
        22,
    );

    // XorN operations
    // S1: e_rr_6 ^ e_rr_11 ^ e_rr_25 (N=3, so 2 intermediate results)
    let e_rr_6_result = fixed_rotate_right_result::<AB>(&local.e_rr_6, &local.e, 6);
    let e_rr_11_result = fixed_rotate_right_result::<AB>(&local.e_rr_11, &local.e, 11);
    let e_rr_25_result = fixed_rotate_right_result::<AB>(&local.e_rr_25, &local.e, 25);
    let e_rr_6_arr = compact_word_to_arr::<AB>(&e_rr_6_result, &local.e_rr_6_witness);
    let e_rr_11_arr = compact_word_to_arr::<AB>(&e_rr_11_result, &local.e_rr_11_witness);
    let e_rr_25_arr = compact_word_to_arr::<AB>(&e_rr_25_result, &local.e_rr_25_witness);
    // s1.value has 2 Word results: [e_rr_6 ^ e_rr_11, prev ^ e_rr_25]
    let s1_result_0: [AB::VarMaybeExt; 4] = local.s1.value[0].0.clone();
    let s1_result_1: [AB::VarMaybeExt; 4] = local.s1.value[1].0.clone();
    xor_n_precompute_lc::<AB>(
        builder,
        &[s1_result_0.clone(), s1_result_1],
        &[e_rr_6_arr, s1_result_0.clone()],
        &[e_rr_11_arr, e_rr_25_arr],
    );

    // S0: a_rr_2 ^ a_rr_13 ^ a_rr_22 (N=3, so 2 intermediate results)
    let a_rr_2_result = fixed_rotate_right_result::<AB>(&local.a_rr_2, &local.a, 2);
    let a_rr_13_result = fixed_rotate_right_result::<AB>(&local.a_rr_13, &local.a, 13);
    let a_rr_22_result = fixed_rotate_right_result::<AB>(&local.a_rr_22, &local.a, 22);
    let a_rr_2_arr = compact_word_to_arr::<AB>(&a_rr_2_result, &local.a_rr_2_witness);
    let a_rr_13_arr = compact_word_to_arr::<AB>(&a_rr_13_result, &local.a_rr_13_witness);
    let a_rr_22_arr = compact_word_to_arr::<AB>(&a_rr_22_result, &local.a_rr_22_witness);
    let s0_result_0: [AB::VarMaybeExt; 4] = local.s0.value[0].0.clone();
    let s0_result_1: [AB::VarMaybeExt; 4] = local.s0.value[1].0.clone();
    xor_n_precompute_lc::<AB>(
        builder,
        &[s0_result_0.clone(), s0_result_1],
        &[a_rr_2_arr, s0_result_0.clone()],
        &[a_rr_13_arr, a_rr_22_arr],
    );

    // AndN operations (N=2 for all, so 1 result each)
    // e & f
    let e_arr = compact_word_to_arr::<AB>(&local.e, &local.e_witness);
    let f_arr = compact_word_to_arr::<AB>(&local.f, &local.f_witness);
    let e_and_f_result: [AB::VarMaybeExt; 4] = local.e_and_f.value[0].0.clone();
    and_n_precompute_lc::<AB>(builder, &[e_and_f_result], std::slice::from_ref(&e_arr), &[f_arr]);

    // e_not & g
    let e_not_arr: [AB::VarMaybeExt; 4] = std::array::from_fn(|idx| {
        AB::VarMaybeExt::from(AB::F::from_canonical_u32(u8::MAX as u32)) - e_arr[idx].clone()
    });
    let g_arr = compact_word_to_arr::<AB>(&local.g, &local.g_witness);
    let e_not_and_g_result: [AB::VarMaybeExt; 4] = local.e_not_and_g.value[0].0.clone();
    and_n_precompute_lc::<AB>(builder, &[e_not_and_g_result], &[e_not_arr], &[g_arr]);

    let a_arr = compact_word_to_arr::<AB>(&local.a, &local.a_witness);
    let b_arr = compact_word_to_arr::<AB>(&local.b, &local.b_witness);
    let c_arr = compact_word_to_arr::<AB>(&local.c, &local.c_witness);
    let xor = local.a_xor_b.value[0].0.clone();
    xor_n_precompute_lc::<AB>(builder, std::slice::from_ref(&xor), &[a_arr], &[b_arr]);
    and_n_precompute_lc::<AB>(builder, &[local.c_and_a_xor_b.value[0].0.clone()], &[c_arr], &[xor]);

    // AddN operations
    // temp1 = h + s1 + ch + k + w (N=5)
    let h_compact = CompactWord([local.h.0[0].clone(), local.h.0[1].clone()]);
    let s1_final = word_to_compact::<AB>(&local.s1.value[1]);
    // The two AND terms have disjoint set bits, so their byte sums have no carry.
    let ch_final =
        compact_sum::<AB>(local.e_and_f.value[0].0.clone(), local.e_not_and_g.value[0].0.clone());
    let k_compact = CompactWord([local.k.0[0].clone(), local.k.0[1].clone()]);
    let w_compact = local.w.clone();
    add_n_precompute_lc::<AB>(
        builder,
        &[h_compact, s1_final, ch_final, k_compact, w_compact],
        CompactWord([local.temp1.value.0[0].clone(), local.temp1.value.0[1].clone()]),
    );

    // d_add_temp1 = d + temp1 (N=2)
    let d_compact = CompactWord([local.d.0[0].clone(), local.d.0[1].clone()]);
    let temp1_compact =
        CompactWord([local.temp1.value.0[0].clone(), local.temp1.value.0[1].clone()]);
    add_n_precompute_lc::<AB>(
        builder,
        &[d_compact, temp1_compact.clone()],
        CompactWord([local.d_add_temp1.value.0[0].clone(), local.d_add_temp1.value.0[1].clone()]),
    );

    add_n_precompute_lc::<AB>(
        builder,
        &[temp1_compact, word_to_compact::<AB>(&local.s0.value[1]), majority::<AB>(local)],
        local.next_a.value.clone(),
    );
}

pub(super) fn eval_selection<AB: NativeAirBuilder>(
    builder: &mut AB,
    local: &ShaCompressCols<AB::VarMaybeExt>,
) {
    let is_real = local.is_real.clone();
    let one = AB::one_maybe();

    // is_real boolean gate (replaces implicit BitVec enforcement)
    builder.assert_zero(is_real.clone() * (one - is_real.clone()));

    let [low, middle, high] = selectors::<AB>(local);
    for flags in [&low, &middle, &high] {
        // Booleanity comes from the 16-slot BitVec request; the missing
        // selector is formed so each active group sums to exactly one.
        for flag in flags {
            builder.assert_zero((AB::one_maybe() - is_real.clone()) * flag.clone());
        }
    }
    let one_hot: [AB::VarMaybeExt; 64] = std::array::from_fn(|i| {
        low[i & 3].clone() * middle[(i >> 2) & 3].clone() * high[i >> 4].clone()
    });

    // Verify k[0] (low 16 bits)
    let k_low: AB::VarMaybeExt = one_hot
        .iter()
        .zip(SHA_COMPRESS_K.iter())
        .map(|(b, k)| b.clone() * AB::VarMaybeExt::from(AB::F::from_canonical_u32(k & 0xFFFF)))
        .fold(AB::zero_maybe(), |acc, x| acc + x);
    builder.assert_zero(local.k.0[0].clone() - k_low);

    // Verify k[1] (high 16 bits)
    let k_high: AB::VarMaybeExt = one_hot
        .iter()
        .zip(SHA_COMPRESS_K.iter())
        .map(|(b, k)| b.clone() * AB::VarMaybeExt::from(AB::F::from_canonical_u32(k >> 16)))
        .fold(AB::zero_maybe(), |acc, x| acc + x);
    builder.assert_zero(local.k.0[1].clone() - k_high);
}

pub(super) fn eval_computation<AB: NativeAirBuilder>(
    builder: &mut AB,
    local: &ShaCompressCols<AB::VarMaybeExt>,
) {
    let is_real = local.is_real.clone();
    // ── Compression operations ──

    // S1 calculation: e_rr_6 ^ e_rr_11 ^ e_rr_25
    fixed_rotate_right_gate_constraints::<AB>(
        builder,
        &local.e_rr_6,
        CompactWord([local.e.0[0].clone(), local.e.0[1].clone()]),
        6,
    );
    fixed_rotate_right_gate_constraints::<AB>(
        builder,
        &local.e_rr_11,
        CompactWord([local.e.0[0].clone(), local.e.0[1].clone()]),
        11,
    );
    fixed_rotate_right_gate_constraints::<AB>(
        builder,
        &local.e_rr_25,
        CompactWord([local.e.0[0].clone(), local.e.0[1].clone()]),
        25,
    );

    // S0 calculation: a_rr_2 ^ a_rr_13 ^ a_rr_22
    fixed_rotate_right_gate_constraints::<AB>(
        builder,
        &local.a_rr_2,
        CompactWord([local.a.0[0].clone(), local.a.0[1].clone()]),
        2,
    );
    fixed_rotate_right_gate_constraints::<AB>(
        builder,
        &local.a_rr_13,
        CompactWord([local.a.0[0].clone(), local.a.0[1].clone()]),
        13,
    );
    fixed_rotate_right_gate_constraints::<AB>(
        builder,
        &local.a_rr_22,
        CompactWord([local.a.0[0].clone(), local.a.0[1].clone()]),
        22,
    );

    // The only two-input addition uses boolean carries. The three- and
    // five-input additions certify their carries in the Byte table.
    add_n_without_result_gate_constraints::<AB>(
        builder,
        &[local.d.clone(), local.temp1.value.clone()],
        local.d_add_temp1.value.clone(),
        is_real,
    );
}

pub(super) fn lookup_computation<AB: NativeAirBuilder>(builder: &mut AB, is_real: AB::VarMaybeExt) {
    bitvec_lookup(builder, is_real.clone());
    for rotation in [6, 11, 25, 2, 13, 22] {
        fixed_rotate_right_lookup::<AB>(builder, is_real.clone(), rotation);
    }
    xor_n_lookup::<AB>(builder, is_real.clone(), 3); // S1
    xor_n_lookup::<AB>(builder, is_real.clone(), 3); // S0
    and_n_lookup::<AB>(builder, is_real.clone(), 2); // e & f
    and_n_lookup::<AB>(builder, is_real.clone(), 2); // !e & g
    xor_n_lookup::<AB>(builder, is_real.clone(), 2); // a ^ b
    and_n_lookup::<AB>(builder, is_real.clone(), 2); // c & (a ^ b)
    add_n_lookup::<AB>(builder, is_real.clone(), 5);
    add_n_lookup::<AB>(builder, is_real.clone(), 2);
    add_n_lookup::<AB>(builder, is_real, 3);
}

use p3_air::BaseAir;
use p3_field::Field;

impl<F: Field> BaseAir<F> for ShaCompressAir {
    fn width(&self) -> usize {
        NUM_SHA_COMPRESS_COLS
    }
}
