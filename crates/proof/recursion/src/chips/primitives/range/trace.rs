use core::borrow::BorrowMut;

use p3_field::AbstractField;
use p3_matrix::dense::RowMajorMatrix;
use prover_core::engine::trace::{CompressedMatrix, PaddingRow};

use crate::{
    chips::primitives::range::air::RangeCheckerCols, dsl::system::RecursionRangePool,
    seal::config::F,
};

#[derive(Debug, Default, Clone, Copy)]
pub struct RangeCheckerTraceGenerator;

impl RangeCheckerTraceGenerator {
    pub fn trace_height(pool: &RecursionRangePool) -> usize {
        pool.unique_count().max(1).next_power_of_two()
    }

    pub fn generate_trace_compressed_from_pool(pool: &RecursionRangePool) -> CompressedMatrix<F> {
        let count = pool.unique_count();
        if count == 0 {
            let main = RowMajorMatrix::new(Self::zero_row(), RangeCheckerCols::<u8, 8>::width());
            return CompressedMatrix::new(main, PaddingRow::None, 1);
        }

        let height = count.max(1).next_power_of_two();
        let width = RangeCheckerCols::<u8, 8>::width();
        let mut trace = Vec::with_capacity(width * count);
        for (value, count) in pool.counts() {
            Self::push_row(&mut trace, value, count);
        }

        let main = RowMajorMatrix::new(trace, width);
        let padding =
            if count < height { PaddingRow::General(Self::zero_row()) } else { PaddingRow::None };
        CompressedMatrix::new(main, padding, height)
    }

    fn zero_row() -> Vec<F> {
        let mut row = Vec::with_capacity(RangeCheckerCols::<u8, 8>::width());
        Self::push_row(&mut row, 0, 0);
        row
    }

    fn push_row(trace: &mut Vec<F>, value: usize, mult: u32) {
        let width = RangeCheckerCols::<u8, 8>::width();
        let mut row = vec![F::zero(); width];
        let cols: &mut RangeCheckerCols<F, 8> = row.as_mut_slice().borrow_mut();
        cols.value = F::from_canonical_usize(value);
        for (i, bit) in cols.bits.iter_mut().enumerate() {
            *bit = F::from_bool(((value >> i) & 1) == 1);
        }
        cols.mult = F::from_canonical_u32(mult);
        trace.extend(row);
    }
}
