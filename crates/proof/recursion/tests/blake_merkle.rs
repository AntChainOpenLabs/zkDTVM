//! Production Merkle controller proof with canonical leaves, mixed-height injection,
//! a partial final block, shared-node multiplicities, and implicit trace padding.
use core::borrow::BorrowMut;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use prover_core::{
    engine::trace::{CompressedMatrix, PaddingRow},
    ir::{
        air::{NativeAir, NativeAirBuilder},
        symbolic::SymbolicAirBuilder,
    },
    protocol::hash::{digest_limbs, BlakePurpose},
};
use recursion::{
    chips::{
        interaction_full_air::record_check::{check_row, Key},
        primitives::{bus::RangeCheckerBus, range::RangeCheckerAir},
        transcript::{
            blake3::BlakeAir,
            merkle_path::{
                bus::MerkleCommitmentRootBus, trace::register_merkle_hashes, MerklePathAir,
            },
        },
        RecursionAirRows,
    },
    dsl::system::{
        RecursionMerklePathRow, RecursionProgram, RecursionProofRecord, RecursionRecord,
    },
    seal::config::F,
};
#[derive(Clone)]
enum Air {
    Hash(BlakeAir),
    Range(RangeCheckerAir<8>),
    Merkle,
    Demand,
}
struct Program {
    fixed: RowMajorMatrix<F>,
    base: RecursionProgram<F>,
}
#[derive(Clone)]
struct Record {
    inner: RecursionRecord,
    counts: Vec<F>,
}

impl BaseAir<F> for Air {
    fn width(&self) -> usize {
        match self {
            Self::Hash(a) => BaseAir::<F>::width(a),
            Self::Range(a) => BaseAir::<F>::width(a),
            Self::Merkle => BaseAir::<F>::width(&MerklePathAir),
            Self::Demand => 2,
        }
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for Air {
    fn width(&self) -> usize {
        BaseAir::<F>::width(self)
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        70
    }
    fn build(&self, b: &mut AB) {
        match self {
            Self::Hash(a) => a.build(b),
            Self::Range(a) => a.build(b),
            Self::Merkle => MerklePathAir.build(b),
            Self::Demand => {
                let p = b.preprocessed().to_vec();
                let v = |i: usize| p[i].clone().into();
                let leaf = recursion::chips::interaction_full_air::RecursionNativeAirBus::new(
                    recursion::chips::interaction_registry::MERKLE_LEAF_BLOCK_SCHEMA,
                )
                .denominator_for_proof(
                    b,
                    v(2),
                    (3..16).map(v).collect::<Vec<AB::VarMaybeExt>>(),
                );
                let root = MerkleCommitmentRootBus::new().denominator(
                    b,
                    v(2),
                    v(3),
                    core::array::from_fn(|i| v(16 + i)),
                );
                b.retain_precomputed(leaf);
                b.retain_precomputed(root);
                let bus = |schema, payload: Vec<AB::VarMaybeExt>| {
                    recursion::chips::interaction_full_air::RecursionNativeAirBus::new(schema)
                        .denominator_for_proof(b, v(2), payload)
                };
                let shape = bus(
                    recursion::chips::interaction_registry::MERKLE_ROOT_SHAPE_SCHEMA,
                    vec![v(3), v(32), v(36)],
                );
                let route = bus(
                    recursion::chips::interaction_registry::MERKLE_LEAF_ROUTE_SCHEMA,
                    vec![v(3), v(4), v(5), v(35), v(33), v(36)],
                );
                let inject = bus(
                    recursion::chips::interaction_registry::MERKLE_INJECT_LEVEL_SCHEMA,
                    vec![v(3), v(35)],
                );
                b.retain_precomputed(shape);
                b.retain_precomputed(route);
                b.retain_precomputed(inject);
                let m = b.main().to_vec();
                b.assert_eq(m[0].clone(), v(0));
                b.assert_eq(m[1].clone(), v(1));
                b.send(m[0].clone());
                b.send(m[1].clone());
                b.recv(m[1].clone());
                b.recv(v(34));
                b.recv(v(37));
            }
        }
    }
}
impl Air {
    fn generate_preprocessed_trace(&self, p: &Program) -> Option<CompressedMatrix<F>> {
        match self {
            Self::Hash(a) => a.generate_preprocessed_trace(&p.base),
            Self::Demand => {
                Some(CompressedMatrix::new(p.fixed.clone(), PaddingRow::None, p.fixed.height()))
            }
            Self::Merkle | Self::Range(_) => None,
        }
    }

    fn generate_trace(&self, r: &Record) -> CompressedMatrix<F> {
        match self {
            Self::Hash(a) => a.generate_trace(&r.inner),
            Self::Range(a) => a.generate_trace(&r.inner),
            Self::Merkle => MerklePathAir.generate_trace(&r.inner),
            Self::Demand => CompressedMatrix::new(
                RowMajorMatrix::new(r.counts.clone(), 2),
                PaddingRow::None,
                r.counts.len() / 2,
            ),
        }
    }
}
fn fields(start: usize, n: usize) -> Vec<F> {
    (start..start + n).map(F::from_canonical_usize).collect()
}
fn chunks(values: &[F]) -> Vec<([F; 8], [bool; 8])> {
    values
        .chunks(8)
        .map(|chunk| {
            (
                core::array::from_fn(|i| chunk.get(i).copied().unwrap_or(F::zero())),
                core::array::from_fn(|i| i < chunk.len()),
            )
        })
        .collect()
}
fn leaf_hash(values: &[F]) -> [F; 16] {
    {
        let mut state = BlakePurpose::Leaf.hasher();
        for value in values {
            state.update(&value.as_canonical_u32().to_le_bytes());
        }
        digest_limbs(&*state.finalize().as_bytes())
    }
}
fn exact_merkle_report(p: &Program, r: &Record) -> (usize, std::collections::BTreeMap<Key, F>) {
    let mut sums = std::collections::BTreeMap::new();
    let mut gates = 0;
    let range = Air::Range(RangeCheckerAir::new(RangeCheckerBus::new()));
    for air in BlakeAir::ALL.into_iter().map(Air::Hash).chain([Air::Merkle, range, Air::Demand]) {
        let prep = air.generate_preprocessed_trace(p);
        let trace = air.generate_trace(r);
        for i in 0..trace.total_height {
            let row = trace.row_slice(i);
            let fixed = prep.as_ref().map(|m| m.row_slice(i));
            let (failed, terms) =
                check_row(&air, row.as_ref(), fixed.as_ref().map_or(&[], |r| r.as_ref()));
            gates += failed;
            for (key, value) in terms {
                *sums.entry(key).or_insert(F::zero()) += value;
            }
        }
    }
    sums.retain(|_, value| !value.is_zero());
    (gates, sums)
}
fn composed_fixture(rows: Vec<RecursionMerklePathRow>, fixed: Vec<[F; 38]>) -> (Program, Record) {
    let mut proof = RecursionProofRecord::default();
    for row in rows {
        proof.merkle_path.push_row(row);
    }
    let mut inner = RecursionRecord::from_raw_parts(vec![proof], None);
    register_merkle_hashes(&mut inner);
    let height = fixed.len().max(1).next_power_of_two();
    let mut fixed: Vec<F> = fixed.into_iter().flatten().collect();
    fixed.resize(height * 38, F::zero());
    let counts = fixed.chunks_exact(38).flat_map(|r| [r[0], r[1]]).collect();
    (
        Program { fixed: RowMajorMatrix::new(fixed, 38), base: RecursionProgram::default() },
        Record { inner, counts },
    )
}
fn leaf_demands(commit: usize, values: &[F], multiplicity: usize) -> Vec<[F; 38]> {
    chunks(values)
        .into_iter()
        .enumerate()
        .map(|(i, (chunk, mask))| {
            let mut p = [F::zero(); 38];
            p[0] = F::from_canonical_usize(multiplicity);
            p[3] = F::from_canonical_usize(commit);
            p[4] = F::from_canonical_u32(40);
            p[6] = F::from_canonical_usize(i);
            p[7] = F::from_canonical_u32(
                mask.iter().enumerate().fold(0, |s, (j, &b)| s | ((b as u32) << j)),
            );
            p[8..16].copy_from_slice(&chunk);
            p[33] = F::from_canonical_usize(values.len());
            p[34] = F::from_bool(i + 1 == values.len().div_ceil(8));
            p
        })
        .collect()
}
fn root_demand(commit: usize, digest: [F; 16], multiplicity: usize) -> [F; 38] {
    let mut p = [F::zero(); 38];
    p[1] = F::from_canonical_usize(multiplicity);
    p[3] = F::from_canonical_usize(commit);
    p[32] = F::one();
    p[16..32].copy_from_slice(&digest);
    p
}
#[test]
fn inactive_rows_do_not_emit_merkle_or_hash_requests() {
    use recursion::chips::transcript::merkle_path::{MerklePathCols, MerklePathTraceGenerator};
    let padding = MerklePathTraceGenerator::generate_trace_compressed(&RecursionRecord::default());
    let mut row = padding.main.values;
    let (gates, before) = check_row(&MerklePathAir, &row, &[]);
    assert_eq!(gates, 0);

    let q: &mut MerklePathCols<F> = row.as_mut_slice().borrow_mut();
    assert_eq!(q.active, F::zero());
    for field in &mut q.fields {
        field.bytes = [1, 2, 3, 255].map(F::from_canonical_u8);
    }
    let (gates, after) = check_row(&MerklePathAir, &row, &[]);
    assert_eq!(gates, 0);
    let xor_kind = recursion::chips::transcript::blake3::BLAKE_BUSES.xor.kind;
    let nonzero = |terms: Vec<(Key, F)>| {
        terms
            .into_iter()
            .filter(|(key, count)| key.0 != xor_kind && *count != F::zero())
            .collect::<Vec<_>>()
    };
    assert_eq!(nonzero(before), nonzero(after));
}

#[test]
fn merkle_path_closes_with_hash_and_range_providers() {
    let mut a = fields(1, 65);
    a[0] = F::from_canonical_u32(F::ORDER_U32 - 1);
    a[1] = F::from_canonical_u32(0x7effffff);
    let b = fields(100, 5);
    let mut rows =
        RecursionMerklePathRow::leaf_rows(0, 40, 2, (0, 0), 0, &chunks(&a), &mut Vec::new());
    let injected =
        RecursionMerklePathRow::leaf_rows(0, 39, 2, (1, 0), 0, &chunks(&b), &mut Vec::new());
    assert_eq!(rows.last().unwrap().output, leaf_hash(&a));
    assert_eq!(injected.last().unwrap().output, leaf_hash(&b));
    let mut sibling_bytes = core::array::from_fn::<_, 32, _>(|i| 128 + i as u8);
    sibling_bytes[..2].copy_from_slice(&[0, 1]);
    let sibling = digest_limbs(&sibling_bytes);
    let mut branch =
        RecursionMerklePathRow::path_compress(0, 2, 0, 0, leaf_hash(&a), sibling, false);
    branch.cur_idx = branch.next_idx;
    let injection =
        RecursionMerklePathRow::inject_compress(0, 2, 1, 0, branch.output, leaf_hash(&b), false);
    let mut root =
        RecursionMerklePathRow::path_compress(0, 2, 2, 0, injection.output, sibling, true);
    root.cur_idx = root.next_idx;
    root.injects = 1;
    root.root_cnt = 1;
    rows.extend(injected);
    rows.extend([branch, injection, root]);
    let mut fixed = leaf_demands(2, &a, 1);
    let mut injected_demands = leaf_demands(2, &b, 1);
    for row in &mut injected_demands {
        row[4] = F::from_canonical_usize(39);
        row[35] = F::one();
    }
    injected_demands[0][37] = F::one();
    fixed.extend(injected_demands);
    let mut root_entry = root_demand(2, root.output, 1);
    root_entry[32] = F::from_canonical_usize(3);
    root_entry[36] = F::one();
    fixed.push(root_entry);
    let (program, record) = composed_fixture(rows, fixed);
    assert_eq!(exact_merkle_report(&program, &record), (0, Default::default()));
}

#[test]
fn union_leaf_counter_crosses_byte_boundaries_without_aliasing() {
    use recursion::chips::transcript::merkle_path::{columns::MerklePathCols, trace::trace_row};
    for bits in [8, 16, 24] {
        let mut block = RecursionMerklePathRow::leaf_rows(
            0,
            40,
            2,
            (0, 0),
            0,
            &chunks(&[F::one(); 16]),
            &mut Vec::new(),
        )[0];
        block.block_idx = (1usize << bits) / 64 - 1;
        block.length = 1 << bits;
        let mut row = trace_row(&block);
        assert_eq!(check_row(&MerklePathAir, &row, &[]).0, 0);
        let q: &mut MerklePathCols<F> = row.as_mut_slice().borrow_mut();
        assert_eq!(q.end.value().as_canonical_u32(), 1 << bits);
        assert_eq!(q.end.bytes[bits / 8], F::one());
        q.end.bytes[bits / 8] = F::zero();
        assert_ne!(check_row(&MerklePathAir, &row, &[]).0, 0);
    }
    let mut block = RecursionMerklePathRow::leaf_rows(
        0,
        40,
        2,
        (0, 0),
        0,
        &chunks(&[F::one(); 16]),
        &mut Vec::new(),
    )[0];
    block.block_idx = (F::ORDER_U32 as usize - 65) / 64;
    block.length = F::ORDER_U32 - 1;
    let mut row = trace_row(&block);
    assert_eq!(check_row(&MerklePathAir, &row, &[]).0, 0);
    let q: &mut MerklePathCols<F> = row.as_mut_slice().borrow_mut();
    assert_eq!(q.end.value().as_canonical_u32(), F::ORDER_U32 - 1);
    // An integer representation of p+63 aliases 63 in the field; byte
    // canonicality still rejects this apparent completion.
    q.offset.bytes = (F::ORDER_U32 - 1).to_le_bytes().map(F::from_canonical_u8);
    q.end.bytes = (F::ORDER_U32 + 63).to_le_bytes().map(F::from_canonical_u8);
    assert_ne!(check_row(&MerklePathAir, &row, &[]).0, 0);
}

#[test]
fn real_registry_exports_the_finite_provider() {
    use recursion::chips::{machine::VerificationAir, transcript::blake3::BLAKE_BUSES};
    let providers = VerificationAir::for_original(
        &Default::default(),
        recursion::seal::config::ChildVerifierConfig::Core,
    )
    .into_iter()
    .filter_map(|air| {
        <VerificationAir as NativeAir<SymbolicAirBuilder<F>>>::finite_lookup_provider(&air)
    })
    .collect::<Vec<_>>();
    assert_eq!(providers, vec![BLAKE_BUSES.xor.provider()]);
}
