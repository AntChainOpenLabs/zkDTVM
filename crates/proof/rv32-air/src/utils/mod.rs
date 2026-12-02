use p3_field::Field;

pub use abi::consts::words_to_bytes_le;

/// Allocates `len` field zeros using the field's own representation of zero.
pub fn zeroed_f_vec<F: Field>(len: usize) -> Vec<F> {
    vec![F::zero(); len]
}
