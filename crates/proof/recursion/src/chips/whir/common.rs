use p3_field::{AbstractField, Field};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use prover_core::engine::trace::{CompressedMatrix, PaddingRow};

use crate::seal::config::F;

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
