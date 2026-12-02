mod dictionary;
pub(crate) use dictionary::{fill_parallel, try_fill_parallel, try_fill_rows, ByteBatch};
pub use dictionary::{ByteAir, Record, LOG_HEIGHT, NAME};

pub fn fixed_prep() -> prover_core::engine::trace::CompressedMatrix<prover_core::KoalaBear> {
    prover_core::engine::trace::CompressedMatrix::from_full_matrix_no_padding(
        byte_air::ByteChipAir::trace(),
    )
}
pub mod air;
pub mod byte_air;
pub mod columns;
pub mod trace;
pub mod utils;

pub use rv32::byte::NUM_BYTE_OPS;

use core::borrow::BorrowMut;

use p3_field::Field;
use p3_matrix::dense::RowMajorMatrix;

use self::{
    columns::{BytePreprocessedCols, NUM_BYTE_PREPROCESSED_COLS},
    utils::shr_carry,
};
use crate::{bytes::trace::NUM_ROWS, utils::zeroed_f_vec};

/// Five three-bit lanes with digit stride 2^9 in each field pack.
/// The low fifteen index bits determine the tuple throughout the existing 65,536-row table.
pub(crate) fn chi_tuple(index: u16) -> [u32; 4] {
    let inputs: [u32; 5] = std::array::from_fn(|i| u32::from(index >> (3 * i)) & 7);
    let outputs = std::array::from_fn(|i| inputs[i] ^ (!inputs[(i + 1) % 5] & inputs[(i + 2) % 5]));
    let pack = |v: [u32; 5]| [v[0] + (v[1] << 9) + (v[2] << 18), v[3] + (v[4] << 9)];
    let [a, b] = pack(inputs);
    let [c, d] = pack(outputs);
    [a, b, c, d]
}

use byte_air::ByteChipAir;

impl ByteChipAir {
    /// Creates the preprocessed byte trace.
    ///
    /// This function returns a `trace` which is a matrix containing all possible byte operations.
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
/*
0bit 0
1bit 0,1
2bit 0,1,2,3
3bit 0,1,2,3,4,5,6,7
...
*/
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
