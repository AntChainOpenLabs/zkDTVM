//! Evaluate authenticated original columns at one multilinear point.
use p3_field::{ExtensionField, Field};
use p3_matrix::compressed::CompressedMatrix;
use p3_maybe_rayon::prelude::*;

/// Evaluate the requested original columns together. The caller may share the
/// exact point/height EQ table with other sources in the same phase.
pub fn evaluate_columns<F: Field, E: ExtensionField<F>>(
    source: &CompressedMatrix<F>,
    row_weights: &[E],
    columns: &[usize],
) -> Vec<E> {
    use p3_matrix::compressed::PaddingPosition;
    if columns.is_empty() {
        return Vec::new();
    }
    let stored = source.stored_height();
    let height = source.total_height;
    debug_assert_eq!(row_weights.len(), height);
    let (weights, pad) = match source.padding_position {
        PaddingPosition::Back => row_weights.split_at(stored),
        PaddingPosition::Front => {
            let (pad, weights) = row_weights.split_at(height - stored);
            (weights, pad)
        }
    };
    let width = source.width();
    let mut values = weights
        .par_chunks(2048)
        .enumerate()
        .map(|(block, weights)| {
            let mut out = vec![E::zero(); columns.len()];
            let start = block * 2048 * width;
            let rows = &source.main.values[start..start + weights.len() * width];
            let mut groups = weights.chunks_exact(4);
            for (group, ws) in groups.by_ref().enumerate() {
                let start = 4 * group * width;
                let w = [0, 1, 2, 3].map(|i| ws[i].as_base_slice());
                for (&c, value) in columns.iter().zip(&mut out) {
                    let inputs = [0, 1, 2, 3].map(|i| rows[start + i * width + c]);
                    *value += E::from_base_fn(|j| {
                        F::dot_product(&inputs, &[w[0][j], w[1][j], w[2][j], w[3][j]])
                    });
                }
            }
            for (row, &weight) in
                rows[weights.len() / 4 * 4 * width..].chunks_exact(width).zip(groups.remainder())
            {
                for (&c, value) in columns.iter().zip(&mut out) {
                    *value += weight * row[c];
                }
            }
            out
        })
        .reduce(
            || vec![E::zero(); columns.len()],
            |mut left, right| {
                for (a, b) in left.iter_mut().zip(right) {
                    *a += b;
                }
                left
            },
        );
    if !pad.is_empty() {
        let mass = pad.par_iter().copied().sum::<E>();
        for (&c, value) in columns.iter().zip(&mut values) {
            *value += mass * source.cached_padding_row[c];
        }
    }
    values
}
