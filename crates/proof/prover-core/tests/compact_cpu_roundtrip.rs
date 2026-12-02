use p3_field::{AbstractExtensionField, AbstractField};
use pcs::whir::{
    mlpcs::MlCommitOptions,
    transcript::{CanObserve, FieldChallenger},
    MlPCS,
};
use prover_core::{
    protocol::{Challenge, ConfigClass, HartSuite, Val},
    ProofProtocol,
};

#[test]
fn compact_cpu_round_trip_with_preterminal_work() {
    use p3_matrix::{dense::RowMajorMatrix, Matrix};
    use pcs::whir::{MlOpeningContext, PairedBatchKind, PairedBatchLayout};
    use std::sync::Arc;

    let suite = HartSuite::default();
    let pcs = suite.pcs();
    let geometry = ConfigClass::Hart.compact_geometry();
    let kind = PairedBatchKind::Main;
    let matrix = Arc::new(p3_matrix::compressed::CompressedMatrix::from_full_matrix_no_padding(
        RowMajorMatrix::new((0..32).map(|i| Val::from_canonical_usize(i * i + 1)).collect(), 2),
    ));
    let point = (0..4)
        .map(|i| Challenge::from_base_fn(|limb| Val::from_canonical_usize(3 + 7 * i + limb)))
        .collect::<Vec<_>>();
    let values = vec![vec![(0..2)
        .map(|col| {
            (0..16)
                .map(|row| {
                    let weight = point
                        .iter()
                        .enumerate()
                        .map(
                            |(i, &r)| {
                                if (row >> (3 - i)) & 1 == 0 {
                                    Challenge::one() - r
                                } else {
                                    r
                                }
                            },
                        )
                        .product::<Challenge>();
                    weight * matrix.get(row, col)
                })
                .sum::<Challenge>()
        })
        .collect::<Vec<_>>()]];
    let dims = vec![vec![matrix.dimensions()]];
    let context = MlOpeningContext {
        layouts: vec![PairedBatchLayout::with_geometry(kind, &dims[0], geometry).unwrap()],
        active_sources: vec![vec![0]],
    };
    let (commit, data) = pcs.commit_with_options(
        vec![matrix.as_ref()],
        MlCommitOptions::paired_with_geometry(kind, geometry),
    );
    let mut prover = suite.challenger();
    prover.observe(commit.clone());
    let mut verifier = prover.clone();
    let proof =
        pcs.open(vec![vec![matrix]], vec![data], &point, &values, &context, &mut prover).unwrap();
    assert_eq!(proof.compact_folding_witnesses.len(), 2);
    pcs.verify(vec![commit], &dims, &point, &values, &proof, &context, &mut verifier).unwrap();
    assert_eq!(
        prover.sample_ext_element::<Challenge>(),
        verifier.sample_ext_element::<Challenge>()
    );
}
