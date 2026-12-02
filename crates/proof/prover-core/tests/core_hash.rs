//! Protocol qualification: independent vectors plus actual MMCS and default WHIR proofs.
use p3_field::{AbstractExtensionField, AbstractField, PrimeField32};
use p3_matrix::{compressed::CompressedMatrix, dense::RowMajorMatrix, Dimensions};
use pcs::{
    merkle::{CryptographicHasher, Mmcs, PseudoCompressionFunction},
    utils::mlpoly::MultilinearPolynomial,
    whir::{
        mlpcs::MlPCS,
        transcript::{CanObserve, CanSample},
    },
};
use prover_core::{
    protocol::{
        hash::*, transcript::ByteChallenger, ByteChallengeMmcs, ByteValMmcs, Challenge, Val,
    },
    ProofProtocol,
};

fn hash(domain: MerkleDomain, bytes: &[u8]) -> [u8; 32] {
    let mut state = domain.purpose().hasher();
    state.update(bytes);
    *state.finalize().as_bytes()
}
fn vectors() {
    let lengths = [
        0, 1, 55, 56, 57, 63, 64, 65, 127, 128, 129, 135, 136, 137, 255, 256, 257, 1015, 1016,
        1017, 1023, 1024, 1025, 2040, 2048, 4097,
    ];
    for domain in [MerkleDomain::Leaf, MerkleDomain::Node] {
        for len in lengths {
            let payload: Vec<_> = (0..len).map(|i| (i % 251) as u8).collect();
            let expected = blake3::derive_key(domain.purpose().context(), &payload);
            assert_eq!(hash(domain, &payload), expected);
            for chunk in [1, 7, 64, 127, 1024] {
                let mut state = domain.purpose().hasher();
                state.update(&[]);
                for part in payload.chunks(chunk) {
                    state.update(part);
                }
                state.update(&[]);
                assert_eq!(*state.finalize().as_bytes(), expected);
            }
            assert_ne!(hash(MerkleDomain::Leaf, &payload), hash(MerkleDomain::Node, &payload));
        }
    }
    for count in [0usize, 1, 15, 16, 17, 63, 64, 65, 255, 256, 257, 1025] {
        let words: Vec<u32> = (0..count).map(|i| (17 * i + 1) as u32).collect();
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let fields = words.into_iter().map(Val::from_canonical_u32);
        assert_eq!(
            <FieldLeafHasher as CryptographicHasher<Val, [u8; 32]>>::hash_iter(
                &FieldLeafHasher::default(),
                fields
            ),
            hash(MerkleDomain::Leaf, &bytes)
        );
    }
    let vals = [Val::zero(), Val::one(), Val::from_canonical_u32(2130706432)];
    let bytes = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 127];
    assert_eq!(
        <FieldLeafHasher as CryptographicHasher<Val, [u8; 32]>>::hash_iter(
            &FieldLeafHasher::default(),
            vals
        ),
        hash(MerkleDomain::Leaf, &bytes)
    );
    let digest = ByteDigest::from(std::array::from_fn(|i| (i * 7) as u8));
    let fields = commitment_fields(&digest);
    assert_eq!(fields.len(), 19);
    let recovered: Vec<_> =
        fields[3..].iter().flat_map(|v| (v.as_canonical_u32() as u16).to_le_bytes()).collect();
    assert_eq!(recovered.as_slice(), <ByteDigest as AsRef<[u8; 32]>>::as_ref(&digest));
    let mut actual = ByteChallenger::new();
    let mut manual = actual.clone();
    actual.observe(digest);
    manual.observe_slice(&fields);
    assert_eq!(CanSample::<Val>::sample(&mut actual), CanSample::<Val>::sample(&mut manual));
}

fn mmcs() {
    let mmcs = ByteValMmcs::new(Default::default(), Default::default());
    // Non-height order and two equal-height matrices exercise stable row concatenation.
    let input = vec![
        RowMajorMatrix::new(vec![Val::from_canonical_u32(90), Val::from_canonical_u32(91)], 1),
        RowMajorMatrix::new((1..=8).map(Val::from_canonical_u32).collect(), 2),
        RowMajorMatrix::new((11..=14).map(Val::from_canonical_u32).collect(), 1),
    ];
    let dims = [
        Dimensions { width: 1, height: 2 },
        Dimensions { width: 2, height: 4 },
        Dimensions { width: 1, height: 4 },
    ];
    let (root, data) = mmcs.commit(input);
    let leaf = |words: &[u32]| {
        hash(MerkleDomain::Leaf, &words.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
    };
    let node =
        |a: [u8; 32], b: [u8; 32]| hash(MerkleDomain::Node, &[a.as_slice(), b.as_slice()].concat());
    let leaves: Vec<_> = (0..4).map(|i| leaf(&[1 + 2 * i, 2 + 2 * i, 11 + i])).collect();
    let left = node(node(leaves[0], leaves[1]), leaf(&[90]));
    let right = node(node(leaves[2], leaves[3]), leaf(&[91]));
    assert_eq!(root, ByteDigest::from(node(left, right)));
    assert_eq!(NodeCompressor::default().compress([left, right]), node(left, right));
    for index in 0..4 {
        let (rows, path) = mmcs.open_batch(index, &data);
        mmcs.verify_batch(&root, &dims, index, &rows, &path).unwrap();
        let mut bad = path.clone();
        bad[0][0] ^= 1;
        assert!(mmcs.verify_batch(&root, &dims, index, &rows, &bad).is_err());
        let mut bad = rows.clone();
        bad[0][0] += Val::one();
        assert!(mmcs.verify_batch(&root, &dims, index, &bad, &path).is_err());
        let mut bad = dims;
        bad[0].height = 4;
        assert!(mmcs.verify_batch(&root, &bad, index, &rows, &path).is_err());
        let mut bad: [u8; 32] = root.clone().into();
        bad[0] ^= 1;
        assert!(mmcs.verify_batch(&bad.into(), &dims, index, &rows, &path).is_err());
    }
    let ext = ByteChallengeMmcs::new(mmcs);
    let values = [
        Challenge::from_base_slice(&[1, 2, 3, 4, 5].map(Val::from_canonical_u32)),
        Challenge::from_base_slice(&[6, 7, 8, 9, 10].map(Val::from_canonical_u32)),
    ];
    let (root, _) = ext.commit_matrix(RowMajorMatrix::new(values.to_vec(), 2));
    assert_eq!(root, ByteDigest::from(leaf(&(1..=10).collect::<Vec<_>>())));
}

#[test]
fn blake3_contract() {
    vectors();
    mmcs();
}

#[test]
fn canonical_field_wire_rejects_reduction() {
    #[derive(serde::Deserialize)]
    struct Payload(
        #[serde(deserialize_with = "prover_core::protocol::canonical::deserialize::<Val, _, _>")]
        Challenge,
    );
    let valid = bincode::serialize(&[0u32, 1, 2130706432, 5, 6]).unwrap();
    let payload: Payload = bincode::deserialize(&valid).unwrap();
    assert_eq!(
        <Challenge as AbstractExtensionField<Val>>::as_base_slice(&payload.0)[2].as_canonical_u32(),
        2130706432
    );
    for value in [2130706433u32, 2130706434, u32::MAX] {
        let mut invalid = valid.clone();
        invalid[4..8].copy_from_slice(&value.to_le_bytes());
        assert!(bincode::deserialize::<Payload>(&invalid).is_err());
    }
}

#[test]
fn compact_native_pcs() {
    for inactive_height in [8, 16, 256] {
        compact_fixture(inactive_height);
    }
}
fn compact_fixture(inactive_height: usize) {
    use p3_matrix::{compressed::PaddingRow, Matrix};
    use pcs::whir::{MlCommitOptions, MlOpeningContext, PairedBatchKind, PairedBatchLayout};
    let suite = prover_core::protocol::HartSuite::default();
    let pcs = suite.pcs();
    let make = |height: usize, width: usize, seed: usize| {
        CompressedMatrix::new(
            RowMajorMatrix::new(
                (0..(height - 1) * width).map(|i| Val::from_canonical_usize(seed + i)).collect(),
                width,
            ),
            PaddingRow::General(
                (0..width).map(|i| Val::from_canonical_usize(seed + 1000 + i)).collect(),
            ),
            height,
        )
    };
    let batches = vec![
        vec![make(inactive_height, 3, 10), make(4, 3, 20)],
        vec![make(8, 3, 30), make(8, 2, 40), make(4, 1, 50)],
        vec![make(8, 15, 60), make(8, 10, 70), make(4, 5, 80)],
    ];
    let dimensions = batches
        .iter()
        .map(|batch| batch.iter().map(|m| m.dimensions()).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let kinds = [PairedBatchKind::Preprocessed, PairedBatchKind::Main, PairedBatchKind::P];
    let layouts = kinds
        .iter()
        .zip(&dimensions)
        .map(|(&kind, dims)| PairedBatchLayout::new(kind, dims).unwrap())
        .collect::<Vec<_>>();
    let active_sources = vec![vec![1], vec![0, 1, 2], vec![0, 1, 2]];
    let context =
        MlOpeningContext { layouts: layouts.clone(), active_sources: active_sources.clone() };
    let point = (0..3)
        .map(|i| {
            Challenge::from_base_slice(
                &(0..5).map(|j| Val::from_canonical_usize(5 + i + 3 * j)).collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    // Direct base-coordinate polynomial evaluation, followed by extension basis
    // multiplication. This does not reconstitute non-base coefficient claims.
    let values = batches
        .iter()
        .zip(&active_sources)
        .enumerate()
        .map(|(batch, (matrices, active))| {
            let e = if batch == 2 { 5 } else { 1 };
            active
                .iter()
                .map(|&source| {
                    let matrix = &matrices[source];
                    (0..matrix.width() / e)
                        .map(|column| {
                            (0..e)
                                .map(|ell| {
                                    let poly = MultilinearPolynomial::new(
                                        (0..matrix.height())
                                            .map(|row| matrix.row_slice(row)[column * e + ell])
                                            .collect::<Vec<_>>(),
                                    );
                                    let mut basis = [Val::zero(); 5];
                                    basis[ell] = Val::one();
                                    Challenge::from_base_slice(&basis)
                                        * poly.evaluate_mix(
                                            &point[..matrix.height().ilog2() as usize],
                                        )
                                })
                                .sum()
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut roots = Vec::new();
    let mut data = Vec::new();
    for (batch, &kind) in batches.iter().zip(&kinds) {
        let (root, tree) =
            pcs.commit_with_options(batch.iter().collect(), MlCommitOptions::paired(kind));
        roots.push(root);
        data.push(tree);
    }
    let proof = pcs
        .open(
            (batches.clone())
                .into_iter()
                .map(|batch| batch.into_iter().map(std::sync::Arc::new).collect())
                .collect(),
            data,
            &point,
            &values,
            &context,
            &mut suite.challenger(),
        )
        .unwrap();
    let verify = |proof: &_, dims: &_, values: &_, context: &_| {
        pcs.verify(roots.clone(), dims, &point, values, proof, context, &mut suite.challenger())
    };
    let trace = verify(&proof, &dimensions, &values, &context).unwrap();
    let preparation = trace.paired.as_ref().unwrap();
    for block in &preparation.blocks {
        let pool = &layouts[block.batch_idx].pools()[block.matrix_idx];
        let q = &preparation.coefficients[&pool.physical_log_height]
            .iter()
            .find(|(index, _)| *index == (block.batch_idx, block.matrix_idx))
            .unwrap()
            .1;
        let lanes = 1 << pool.tail_log_height;
        assert!(q[block.block_idx * lanes..(block.block_idx + 1) * lanes]
            .iter()
            .all(|&w| w == if block.active { block.gamma } else { Challenge::zero() }));
    }
    let h = inactive_height.ilog2() as usize + 3;
    assert_eq!(preparation.point.len(), h); // inactive tallest preprocessing remains in H
    assert_eq!(proof.iopp_oracles.len(), (h - h.min(6)).div_ceil(3));
    assert_eq!(proof.sumcheck_transcript.uni_polys.len(), h);
    assert_eq!(proof.final_poly.len(), 64);
    assert!(proof.stack_log_height.is_none() && proof.stacking_reduction.is_none());
    assert!(proof.ood_values.is_empty() && proof.round_iopp.is_none());
    assert!(preparation.blocks.iter().any(|block| !block.active));
    assert!(preparation.blocks.iter().any(|block| block
        .sources
        .iter()
        .flatten()
        .any(|source| source.0 != block.sources[0].unwrap().0)));
    let bad = {
        let mut proof = proof.clone();
        proof.query_openings.pruned.as_mut().unwrap().query_to_unique_slot[0][0] ^= 1;
        proof
    };
    assert!(verify(&bad, &dimensions, &values, &context).is_err());
    let bytes = bincode::serialize(&proof).unwrap();
    let loaded = bincode::deserialize(&bytes).unwrap();
    verify(&loaded, &dimensions, &values, &context).unwrap();
    let mut bad_values = values.clone();
    bad_values[2][0][0] += Challenge::one();
    assert!(verify(&proof, &dimensions, &bad_values, &context).is_err());
    // A second admitted packet uses the identical setup-owned prep root/layout.
    let next_active = vec![vec![1], vec![0, 1, 2]];
    let next_context =
        MlOpeningContext { layouts: layouts[..2].to_vec(), active_sources: next_active };
    let mut next_roots = Vec::new();
    let mut next_data = Vec::new();
    for (batch, &kind) in batches[..2].iter().zip(&kinds[..2]) {
        let (root, tree) =
            pcs.commit_with_options(batch.iter().collect(), MlCommitOptions::paired(kind));
        next_roots.push(root);
        next_data.push(tree);
    }
    assert_eq!(roots[0], next_roots[0]);
    let next_proof = pcs
        .open(
            (batches[..2].to_vec())
                .into_iter()
                .map(|batch| batch.into_iter().map(std::sync::Arc::new).collect())
                .collect(),
            next_data,
            &point,
            &values[..2],
            &next_context,
            &mut suite.challenger(),
        )
        .unwrap();
    pcs.verify(
        next_roots,
        &dimensions[..2],
        &point,
        &values[..2],
        &next_proof,
        &next_context,
        &mut suite.challenger(),
    )
    .unwrap();
}
