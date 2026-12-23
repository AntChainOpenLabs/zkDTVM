use p3_field::{AbstractField, Field};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use prover_core::engine::trace::{CompressedMatrix, PaddingRow};

use crate::seal::config::F;

pub(super) fn bits<const N: usize>(n: usize) -> [F; N] {
    core::array::from_fn(|i| F::from_canonical_usize((n >> i) & 1))
}

pub(super) fn unpack<AB: prover_core::ir::air::NativeAirBuilder>(
    bits: &[AB::VarMaybeExt],
) -> AB::VarMaybeExt {
    bits.iter()
        .enumerate()
        .fold(AB::zero_maybe(), |s, (i, v)| s + v.clone() * AB::F::from_canonical_usize(1 << i))
}

pub(super) fn bit_value<T: AbstractField>(bits: &[T]) -> T {
    bits.iter()
        .enumerate()
        .fold(T::zero(), |s, (i, bit)| s + bit.clone() * T::from_canonical_usize(1 << i))
}

pub(super) fn byte_value<T: AbstractField>(bytes: &[T]) -> T {
    bytes
        .iter()
        .enumerate()
        .fold(T::zero(), |s, (i, byte)| s + byte.clone() * T::from_canonical_usize(1 << (8 * i)))
}

pub(crate) fn compressed_values(
    mut values: Vec<F>,
    width: usize,
    height: usize,
) -> CompressedMatrix<F> {
    // WHIR writers use zero padding. Keep the exact prefix and planned domain;
    // BLAKE has a separate owner for its nonzero legal padding descriptor.
    let populated = values
        .chunks_exact(width)
        .rposition(|row| row.iter().any(|v| !v.is_zero()))
        .map_or(0, |i| i + 1);
    values.truncate(populated * width);
    values.shrink_to_fit();
    let main = RowMajorMatrix::new(values, width);
    let padding = if main.height() < height {
        PaddingRow::General(vec![F::zero(); width])
    } else {
        PaddingRow::None
    };
    CompressedMatrix::new(main, padding, height)
}
