pub mod air;
pub mod byte_air;
pub mod columns;
pub mod trace;
pub mod utils;

mod dictionary;
pub(crate) use dictionary::{
    fill_parallel, try_fill_parallel, try_fill_rows, ByteBatch, NoopByteRecord,
};
pub use dictionary::{ByteAir, LOG_HEIGHT, NAME};

pub use rv64::byte::NUM_BYTE_OPS;

use core::borrow::BorrowMut;

use p3_field::Field;
use p3_matrix::dense::RowMajorMatrix;

use self::{
    byte_air::ByteChipAir,
    columns::{BytePreprocessedCols, NUM_BYTE_PREPROCESSED_COLS},
    utils::shr_carry,
};
use crate::{bytes::trace::NUM_ROWS, utils::zeroed_f_vec};

pub fn fixed_prep() -> prover_core::engine::trace::CompressedMatrix<prover_core::KoalaBear> {
    prover_core::engine::trace::CompressedMatrix::from_full_matrix_no_padding(ByteChipAir::trace())
}

/// Five three-bit lanes with digit stride 2^9 in each field pack.
/// The low 15 row bits select the tuple. The high bit is used by `chi_top`.
pub(crate) fn chi_tuple(index: u16) -> [u32; 4] {
    let inputs: [u32; 5] = std::array::from_fn(|i| u32::from(index >> (3 * i)) & 7);
    let outputs = std::array::from_fn(|i| inputs[i] ^ (!inputs[(i + 1) % 5] & inputs[(i + 2) % 5]));
    let pack = |v: [u32; 5]| [v[0] + (v[1] << 9) + (v[2] << 18), v[3] + (v[4] << 9)];
    let [a, b] = pack(inputs);
    let [c, d] = pack(outputs);
    [a, b, c, d]
}

/// The slot supplies the fourth bit of lanes 0–3. The row supplies it for lane 4.
/// Pack those bits with the same radix as the three-bit tuple.
pub(crate) fn chi_top(slot: u16, last: u16) -> [u32; 4] {
    let high = slot | (last << 4);
    chi_tuple((0..5).fold(0, |x, i| x | (((high >> i) & 1) << (3 * i))))
}

pub(crate) fn chi4(row: u16, slot: u16) -> [u32; 4] {
    let low = chi_tuple(row);
    let high = chi_top(slot, row >> 15);
    std::array::from_fn(|i| low[i] + 8 * high[i])
}

impl ByteChipAir {
    /// Precompute the byte operations for each pair of input bytes.
    pub fn trace<F: Field>() -> RowMajorMatrix<F> {
        let mut initial_trace = RowMajorMatrix::new(
            zeroed_f_vec(NUM_ROWS * NUM_BYTE_PREPROCESSED_COLS),
            NUM_BYTE_PREPROCESSED_COLS,
        );

        for index in 0..NUM_ROWS {
            let b = (index >> 8) as u8;
            let c = index as u8;
            let col: &mut BytePreprocessedCols<F> = initial_trace.row_mut(index).borrow_mut();
            let xor = b ^ c;
            let (shifted, carry) = shr_carry(b, c);
            let [_, _, left, right] = chi_tuple(index as u16);
            col.chi_output = [left, right].map(F::from_canonical_u32);
            col.and = F::from_canonical_u8(b & c);
            col.xor = F::from_canonical_u8(xor);
            col.shr = F::from_canonical_u8(shifted);
            col.shr_carry = F::from_canonical_u8(carry);
            col.xor_low =
                core::array::from_fn(|i| F::from_canonical_u8(xor & ((1 << (i + 1)) - 1)));
            let (bits, value) = get_bit_value_from_u32(index as u32);
            col.bit_range = [F::from_canonical_u32(value), F::from_canonical_u32(bits)];
            col.bit_vec = core::array::from_fn(|i| {
                let operand = if i < 8 { b } else { c };
                F::from_bool(operand >> (i & 7) & 1 != 0)
            });
        }

        initial_trace
    }
}

/// Each bit width starts at row `2^width`. Row zero also represents the zero-bit value.
fn get_bit_value_from_u32(index: u32) -> (u32, u32) {
    if index == 0 {
        (0, 0)
    } else {
        let bit_width = index.ilog2();
        let start_index = 1 << bit_width;
        let value = index - start_index;
        (bit_width, value)
    }
}

#[cfg(test)]
#[test]
fn chi4_dictionary_is_bijective() {
    use rv64::{
        byte::{ByteLookupEvent, BYTE_STRIDE},
        ByteOpcode,
    };
    let mut seen = vec![false; BYTE_STRIDE << 16];
    for packed_input in 0..(1u32 << 20) {
        let inputs: [u32; 5] = std::array::from_fn(|i| (packed_input >> (4 * i)) & 15);
        let outputs: [u32; 5] =
            std::array::from_fn(|i| inputs[i] ^ (!inputs[(i + 1) % 5] & inputs[(i + 2) % 5]));
        let row = (0..5).fold((inputs[4] >> 3) << 15, |r, i| r | ((inputs[i] & 7) << (3 * i)));
        let slot = (0..4).fold(0, |s, i| s | ((inputs[i] >> 3) << i));
        let key = ByteLookupEvent::new(
            ByteOpcode::KeccakChi,
            slot as u16,
            0,
            (row >> 8) as u8,
            row as u8,
        )
        .supply_index();
        assert_eq!(key / BYTE_STRIDE, row as usize);
        assert_eq!(key % BYTE_STRIDE, 16 + slot as usize);
        assert!(!std::mem::replace(&mut seen[key], true));
        let pack = |v: &[u32]| v.iter().rev().fold(0, |x, &y| 512 * x + y);
        let expected =
            [pack(&inputs[..3]), pack(&inputs[3..]), pack(&outputs[..3]), pack(&outputs[3..])];
        assert_eq!(chi4(row as u16, slot as u16), expected);
        assert_ne!(chi4(row as u16, slot as u16 ^ 1), expected);
    }
}
