use p3_field::Field;
use p3_matrix::dense::RowMajorMatrix;
use prover_core::engine::trace::CompressedMatrix;

use crate::utils::zeroed_f_vec;

use super::{columns::NUM_BYTE_MULT_COLS, ByteChipAir};

pub use ::protocol::native_request::BYTE_ROWS as NUM_ROWS;

impl ByteChipAir {
    pub fn trace_from_counts<F: Field>(counts: &rv64::byte::ByteCounts) -> CompressedMatrix<F> {
        let mut trace =
            RowMajorMatrix::new(zeroed_f_vec(NUM_BYTE_MULT_COLS * NUM_ROWS), NUM_BYTE_MULT_COLS);

        counts.visit_counts(|index, mult| trace.values[index] = F::from_canonical_usize(mult));

        CompressedMatrix::from_full_matrix_no_padding(trace)
    }
}
