//! Independent interpolation of the unchanged production table generators.
use p3_field::{AbstractExtensionField, AbstractField};
use p3_matrix::Matrix;
use prover_core::{
    engine::fixed::Table,
    protocol::{Challenge as E, Val as F},
};

#[test]
fn analytic_p_matches_all_original_columns_at_extension_prefixes() {
    let byte = prover_core::engine::trace::CompressedMatrix::from_full_matrix_no_padding(
        rv32_air::bytes::byte_air::ByteChipAir::trace::<F>(),
    );
    use p3_matrix::dense::RowMajorMatrix;
    use prover_core::{
        engine::trace::CompressedMatrix,
        protocol::blake3::{constant_row, CONSTANT_HEIGHT, CONSTANT_PREP_WIDTH},
    };
    let rf = CompressedMatrix::from_full_matrix_no_padding(RowMajorMatrix::new(
        (0..32).map(F::from_canonical_usize).collect(),
        1,
    ));
    let constants = CompressedMatrix::from_full_matrix_no_padding(RowMajorMatrix::new(
        (0..CONSTANT_HEIGHT).flat_map(constant_row::<F>).collect(),
        CONSTANT_PREP_WIDTH,
    ));
    for seed in [3, 29] {
        let point = (0..23)
            .map(|i| E::from_base_fn(|limb| F::from_canonical_usize(seed + 7 * i + 11 * limb)))
            .collect::<Vec<_>>();
        for (table, source, height) in [
            (Table::Byte, &byte, 16),
            (Table::Register, &rf, 5),
            (Table::BlakeConstants, &constants, CONSTANT_HEIGHT.ilog2() as usize),
        ] {
            let mut expected = vec![E::zero(); source.width()];
            for row in 0..source.total_height {
                let weight = (0..height)
                    .map(|i| {
                        if row >> (height - 1 - i) & 1 == 1 {
                            point[i]
                        } else {
                            E::one() - point[i]
                        }
                    })
                    .product::<E>();
                for (column, value) in expected.iter_mut().enumerate() {
                    *value += weight * E::from_base(source.get(row, column));
                }
            }
            assert_eq!(table.evaluate(&point).unwrap(), expected, "{table:?} seed={seed}");
        }
    }
}
