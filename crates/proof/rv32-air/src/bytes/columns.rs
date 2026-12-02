use derive::AlignedBorrow;
use std::mem::size_of;

use super::NUM_BYTE_OPS;

/// The number of preprocessed trace columns for `ByteChipAir`.
pub const NUM_BYTE_PREPROCESSED_COLS: usize = size_of::<BytePreprocessedCols<u8>>();

/// The number of multiplicity columns for `ByteChipAir`.
pub const NUM_BYTE_MULT_COLS: usize = NUM_BYTE_OPS;

#[derive(Debug, Clone, Copy, AlignedBorrow)]
#[repr(C)]
pub struct BytePreprocessedCols<T> {
    /// The result of the `AND` operation on `b` and `c`
    pub and: T,

    /// The result of the `XOR` operation on `b` and `c`
    pub xor: T,

    /// The result of `b >> (c & 7)`.
    pub shr: T,
    /// The low `c & 7` bits shifted out of `b`.
    pub shr_carry: T,

    /// Bit Range column pair: (value,bit_range)
    pub bit_range: [T; 2],

    /// Bit decomposition for `BitVec` lookup (bits 0..7 = b, bits 8..15 = c).
    pub bit_vec: [T; 16],
    /// The low 1 through 7 bits of the byte XOR.
    pub xor_low: [T; 7],
    /// Two radix-512 packs for the five three-bit Chi outputs.
    pub chi_output: [T; 2],
}
