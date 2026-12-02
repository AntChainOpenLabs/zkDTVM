use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use rv32::byte::ByteRecord;

use crate::gadgets::compact::CompactWord;

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct FixedShiftRightOperation<T> {
    /// The higher bits.
    pub higher_bits: [T; 2],
}

impl<F: Field> FixedShiftRightOperation<F> {
    pub fn populate(&mut self, record: &mut impl ByteRecord, input: u32, rotation: usize) -> u32 {
        let result = input >> rotation;

        let num_bytes_to_rotate = rotation / 16;
        let num_bits_to_rotate = rotation % 16;

        let input = [input & 0xFFFFu32, input >> 16];
        let input: [_; 2] = std::array::from_fn(|i| {
            if num_bytes_to_rotate + i < 2 {
                input[num_bytes_to_rotate + i]
            } else {
                0
            }
        });

        let lower_mask = (1u32 << num_bits_to_rotate) - 1;
        for i in 0..2 {
            let lower_bits = input[i] & lower_mask;
            let higher_bits = input[i] >> num_bits_to_rotate;

            self.higher_bits[i] = F::from_canonical_u32(higher_bits);

            if num_bits_to_rotate >= 2 {
                record.add_bit_range_check(lower_bits as u16, num_bits_to_rotate as u8);
            }
            if num_bits_to_rotate == 0 {
                record.add_u16_range_check(higher_bits as u16);
            } else if num_bits_to_rotate <= 14 {
                record.add_bit_range_check(higher_bits as u16, (16 - num_bits_to_rotate) as u8);
            }
        }

        result
    }
}

// NativeAir three-phase helpers for FixedShiftRightOperation

use crate::bytes::air::{
    bit_range_lookup, bit_range_precompute_lc, slice_u16_range_lookup, u16_range_precompute_lc,
};

pub fn fixed_shift_right_precompute_lc<AB: prover_core::ir::air::NativeAirBuilder>(
    builder: &mut AB,
    cols: &FixedShiftRightOperation<AB::VarMaybeExt>,
    input: CompactWord<AB::VarMaybeExt>,
    rotation: usize,
) {
    let num_bytes_to_rotate = rotation / 16;
    let num_bits_to_rotate = rotation % 16;
    let multiplier = AB::VarMaybeExt::from(AB::F::from_canonical_u32(1u32 << num_bits_to_rotate));

    for i in 0..2 {
        let input_limb = if num_bytes_to_rotate + i < 2 {
            input[num_bytes_to_rotate + i].clone()
        } else {
            AB::zero_maybe()
        };
        let lower_bits = input_limb - cols.higher_bits[i].clone() * multiplier.clone();

        if num_bits_to_rotate >= 2 {
            bit_range_precompute_lc(
                builder,
                lower_bits,
                AB::VarMaybeExt::from(AB::F::from_canonical_u32(num_bits_to_rotate as u32)),
            );
        }

        if num_bits_to_rotate == 0 {
            u16_range_precompute_lc(builder, cols.higher_bits[i].clone());
        } else if num_bits_to_rotate < 15 {
            bit_range_precompute_lc(
                builder,
                cols.higher_bits[i].clone(),
                AB::VarMaybeExt::from(AB::F::from_canonical_u32((16 - num_bits_to_rotate) as u32)),
            );
        }
    }
}

pub fn fixed_shift_right_gate_constraints<AB: prover_core::ir::air::NativeAirBuilder>(
    builder: &mut AB,
    cols: &FixedShiftRightOperation<AB::VarMaybeExt>,
    input: CompactWord<AB::VarMaybeExt>,
    rotation: usize,
) {
    let num_bytes_to_rotate = rotation / 16;
    let num_bits_to_rotate = rotation % 16;
    let multiplier = AB::VarMaybeExt::from(AB::F::from_canonical_u32(1u32 << num_bits_to_rotate));

    for i in 0..2 {
        let input_limb = if num_bytes_to_rotate + i < 2 {
            input[num_bytes_to_rotate + i].clone()
        } else {
            AB::zero_maybe()
        };
        let lower_bits = input_limb - cols.higher_bits[i].clone() * multiplier.clone();

        if num_bits_to_rotate == 0 {
            builder.assert_zero(lower_bits);
        } else if num_bits_to_rotate == 1 {
            builder.assert_zero(lower_bits.clone() * (AB::one_maybe() - lower_bits));
        }

        if num_bits_to_rotate == 15 {
            let higher = cols.higher_bits[i].clone();
            builder.assert_zero(higher.clone() * (AB::one_maybe() - higher));
        }
    }
}

pub fn fixed_shift_right_lookup<AB: prover_core::ir::air::NativeAirBuilder>(
    builder: &mut AB,
    is_real: AB::VarMaybeExt,
    rotation: usize,
) {
    let num_bits_to_rotate = rotation % 16;
    for _ in 0..2 {
        if num_bits_to_rotate >= 2 {
            bit_range_lookup(builder, is_real.clone());
        }

        if num_bits_to_rotate == 0 {
            slice_u16_range_lookup(builder, is_real.clone(), 1);
        } else if num_bits_to_rotate < 15 {
            bit_range_lookup(builder, is_real.clone());
        }
    }
}
