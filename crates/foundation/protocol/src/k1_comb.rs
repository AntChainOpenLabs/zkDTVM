//! Fixed negative generator comb for the secp256k1 recovery member.
//!
//! Each of the 256 entries is the negative sum of d_b * [2^(32*b)]G over
//! b = 0..7, where d_b is bit b of its index. The image stores canonical
//! little-endian x || y, with index zero encoding infinity.
//! The rv32-air integration test in k1_recovery_rows.rs checks the full table.

pub const LOG_HEIGHT: usize = 8;
pub const ROWS: usize = 1 << LOG_HEIGHT;
pub const WIDTH: usize = 34;
include!("k1_comb_table.rs");

pub fn row(index: usize) -> [u16; WIDTH] {
    let mut values = [0; WIDTH];
    values[0] = index as u16;
    values[1] = u16::from(index == 0);
    for (output, bytes) in
        values[2..].iter_mut().zip(COORDINATES[64 * index..][..64].chunks_exact(2))
    {
        *output = u16::from_le_bytes(bytes.try_into().unwrap());
    }
    values
}
