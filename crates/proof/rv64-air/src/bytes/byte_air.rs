//! NativeAir adaptation of the ByteChipAir.
//!
//! The ByteChipAir is the **receiving** side of all byte lookup interactions.
//! It has a preprocessed trace (65536 rows) containing all byte operation results,
//! and a Main trace of one multiplicity column per physical slot.
//! LogUp enforces the lookups into this table.

use core::borrow::Borrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field};
use p3_matrix::Matrix;
use prover_core::{
    ir::air::{NativeAir, NativeAirBuilder, RowColumn},
    InteractionKind,
};
use rv64::ByteOpcode;

use super::columns::{BytePreprocessedCols, NUM_BYTE_MULT_COLS};

const MAX_LOOKUP_VALUES: usize = 16; // BitVec has 16 values

#[derive(Default, Clone, Copy)]
pub struct ByteChipAir;

impl<AB: NativeAirBuilder> NativeAir<AB> for ByteChipAir {
    fn width(&self) -> usize {
        NUM_BYTE_MULT_COLS
    }

    fn required_max_beta_power(&self) -> usize {
        MAX_LOOKUP_VALUES + 1
    }

    fn build(&self, builder: &mut AB) {
        {
            let prep = builder.preprocessed().to_vec();
            let local: &BytePreprocessedCols<AB::VarMaybeExt> = prep.as_slice().borrow();

            let from_bits = |bits: &[AB::VarMaybeExt]| {
                bits.iter()
                    .enumerate()
                    .map(|(i, bit)| bit.clone() * AB::F::from_canonical_u32(1 << i))
                    .sum::<AB::VarMaybeExt>()
            };
            let first = from_bits(&local.bit_vec[..8]);
            let second = from_bits(&local.bit_vec[8..]);
            let zero = AB::zero_maybe();
            let byte_kind =
                AB::VarMaybeExt::from(AB::F::from_canonical_usize(InteractionKind::Byte as usize));
            let bitvec_kind = AB::VarMaybeExt::from(AB::F::from_canonical_usize(
                InteractionKind::BitVec as usize,
            ));

            // Helper closure for Byte-kind interactions.
            // Payload: [opcode, a1, a2, b, c]
            let mut byte_denom = |opcode: ByteOpcode,
                                  a1: AB::VarMaybeExt,
                                  a2: AB::VarMaybeExt,
                                  b: AB::VarMaybeExt,
                                  c: AB::VarMaybeExt| {
                let op = AB::VarMaybeExt::from(AB::F::from_canonical_u8(opcode as u8));
                builder.retain_precomputed(
                    builder.lookup_denominator(byte_kind.clone(), vec![op, a1, a2, b, c]),
                );
            };

            // AND — [AND, and, 0, b, c]
            byte_denom(
                ByteOpcode::AND,
                local.and.clone(),
                zero.clone(),
                first.clone(),
                second.clone(),
            );

            // OR — [OR, or, 0, b, c]
            byte_denom(
                ByteOpcode::OR,
                first.clone() + second.clone() - local.and.clone(),
                zero.clone(),
                first.clone(),
                second.clone(),
            );

            // XOR — [XOR, xor, 0, b, c]
            byte_denom(
                ByteOpcode::XOR,
                local.xor.clone(),
                zero.clone(),
                first.clone(),
                second.clone(),
            );

            // U8Range — [U8Range, 0, 0, b, c]
            byte_denom(
                ByteOpcode::U8Range,
                zero.clone(),
                zero.clone(),
                first.clone(),
                second.clone(),
            );

            // ShrCarry — [ShrCarry, shr, shr_carry, b, c]
            byte_denom(
                ByteOpcode::ShrCarry,
                local.shr.clone(),
                local.shr_carry.clone(),
                first.clone(),
                second.clone(),
            );

            // MSB — [MSB, msb, 0, b, 0]
            byte_denom(
                ByteOpcode::MSB,
                local.bit_vec[7].clone(),
                zero.clone(),
                first.clone(),
                zero.clone(),
            );

            // BitRange — [BitRange, bit_range[0], 0, bit_range[1], 0]
            byte_denom(
                ByteOpcode::BitRange,
                local.bit_range[0].clone(),
                zero.clone(),
                local.bit_range[1].clone(),
                zero.clone(),
            );

            // U16Range — [U16Range, value_u16, 0, 0, 0]
            byte_denom(
                ByteOpcode::U16Range,
                first.clone() * AB::F::from_canonical_u32(256) + second.clone(),
                zero.clone(),
                zero.clone(),
                zero,
            );

            // BitVec — 16 bits with InteractionKind::BitVec
            let bits: Vec<AB::VarMaybeExt> = local.bit_vec.to_vec();
            builder.retain_precomputed(builder.lookup_denominator(bitvec_kind, bits));
            for (i, opcode) in ByteOpcode::XOR_SPLITS.into_iter().enumerate() {
                let low = local.xor_low[i].clone();
                let inverse = AB::F::from_canonical_usize(1 << (i + 1)).inverse();
                let high = (local.xor.clone() - low.clone()) * inverse;
                let op = AB::VarMaybeExt::from(opcode.as_field::<AB::F>());
                let denominator = builder.lookup_denominator(
                    byte_kind.clone(),
                    [op, high, low, first.clone(), second.clone()],
                );
                builder.retain_precomputed(denominator);
            }
            // The public table index is first*256+second. Its low fifteen bits
            // contain five consecutive three-bit inputs.
            let bits: Vec<_> =
                local.bit_vec[8..].iter().chain(&local.bit_vec[..8]).cloned().collect();
            let lanes: Vec<_> = bits[..15].chunks_exact(3).map(from_bits).collect();
            let radix = AB::F::from_canonical_u32(512);
            let a =
                lanes[0].clone() + lanes[1].clone() * radix + lanes[2].clone() * (radix * radix);
            let b = lanes[3].clone() + lanes[4].clone() * radix;
            let opcode = AB::VarMaybeExt::from(ByteOpcode::KeccakChi.as_field::<AB::F>());
            // The high bit of the row is lane 4's fourth bit. The other four
            // high bits select a physical slot, never a different semantic opcode.
            let low = [a, b, local.chi_output[0].clone(), local.chi_output[1].clone()];
            for slot in 0..rv64::byte::CHI_SLOTS as u16 {
                let off = super::chi_top(slot, 0);
                let on = super::chi_top(slot, 1);
                let [a, b, c, d]: [_; 4] = std::array::from_fn(|i| {
                    let offset = AB::F::from_canonical_u32(8 * off[i]);
                    let delta = AB::F::from_canonical_u32(8 * on[i]) - offset;
                    low[i].clone() + AB::VarMaybeExt::from(offset) + bits[15].clone() * delta
                });
                builder.retain_precomputed(
                    builder.lookup_denominator(byte_kind.clone(), [opcode.clone(), a, b, c, d]),
                );
            }
        }
        {
            let reserved_poly = builder.project_columns({
                // Only multiplicity columns needed in lookup().
                (0..NUM_BYTE_MULT_COLS).map(RowColumn::Main)
            });
            let local_binding = reserved_poly.row_slice(0);
            use std::ops::Deref;
            let local: &[AB::VarMaybeExt] = local_binding.deref();

            // One receive per slot, in precompute_lc order.
            for i in 0..NUM_BYTE_MULT_COLS {
                builder.recv(local[i].clone());
            }
        }
    }
}

impl<F: Field> BaseAir<F> for ByteChipAir {
    fn width(&self) -> usize {
        NUM_BYTE_MULT_COLS
    }
}
