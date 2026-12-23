//! Immutable byte transition dictionary for the jump destination scan.

use abi::memory_precompile::jumpdest_transition;
use p3_field::AbstractField;
use p3_matrix::dense::RowMajorMatrix;
pub use prover_core::engine::fixed::{
    JUMPDEST_FSM_HEIGHT as DICTIONARY_LOG_HEIGHT, JUMPDEST_FSM_NAME as DICTIONARY,
};
use prover_core::KoalaBear as F;
use prover_core::{
    engine::trace::{CompressedMatrix, PaddingRow},
    ir::air::NativeAirBuilder,
};

pub const NAME: &str = "Jumpdest";
pub const DICTIONARY_ROWS: usize = 1 << DICTIONARY_LOG_HEIGHT;

fn c<AB: NativeAirBuilder>(v: u32) -> AB::VarMaybeExt {
    AB::F::from_canonical_u32(v).into()
}

fn transition<AB: NativeAirBuilder>(b: &mut AB, tuple: [AB::VarMaybeExt; 4]) {
    let denominator =
        b.lookup_denominator(c::<AB>(::protocol::interaction::JUMPDEST_FSM_BUS), tuple);
    b.retain_precomputed(denominator);
}

pub fn dictionary_precompute<AB: NativeAirBuilder>(b: &mut AB) {
    let tuple: [_; 4] = b.preprocessed().to_vec().try_into().ok().unwrap();
    transition(b, tuple);
}

pub fn dictionary_prep() -> CompressedMatrix<F> {
    // PUSH instructions can leave zero through 32 bytes to skip.
    const SKIP_STATES: usize = 33;
    const BYTE_VALUES: usize = 256;

    let mut values = vec![F::zero(); DICTIONARY_ROWS * 4];
    for (index, row) in values.chunks_exact_mut(4).take(SKIP_STATES * BYTE_VALUES).enumerate() {
        let skip = (index / BYTE_VALUES) as u8;
        let byte = index as u8;
        let (next_skip, is_jumpdest) = jumpdest_transition(skip, byte);
        row.copy_from_slice(
            &[skip, byte, next_skip, u8::from(is_jumpdest)].map(F::from_canonical_u8),
        );
    }
    CompressedMatrix::from_full_matrix_no_padding(RowMajorMatrix::new(values, 4))
}

pub fn trace(counts: Vec<F>) -> CompressedMatrix<F> {
    CompressedMatrix::new(
        RowMajorMatrix::new(counts, 1),
        PaddingRow::Zero { width: 1 },
        DICTIONARY_ROWS,
    )
}
