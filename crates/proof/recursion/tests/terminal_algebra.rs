use p3_field::{AbstractExtensionField, AbstractField, Field};
use p3_matrix::{
    compressed::{CompressedMatrix, PaddingRow},
    dense::RowMajorMatrix,
    Matrix,
};
use prover_core::{
    engine::{
        endpoint::Circuit,
        gkr,
        rows::{self, RowChip},
        sumcheck::SumcheckTranscript,
    },
    ir::{
        air::NativeAirBuilder,
        program::{compile, Affine, Known, RowVar, Source},
        symbolic::{LookupInfo, SymbolicAirBuilder},
    },
};
use recursion::seal::config::{EF, F};
use std::collections::BTreeMap;

#[derive(Clone)]
struct Tape(EF);
impl SumcheckTranscript<EF> for Tape {
    fn observe(&mut self, value: EF) {
        self.0 = (self.0 + value + EF::two()).square() + ext(19);
    }
    fn sample(&mut self) -> EF {
        self.0 = self.0.cube() + ext(31);
        self.0
    }
}
fn ext(x: usize) -> EF {
    EF::from_base_fn(|i| F::from_canonical_usize(x + 13 * i))
}

fn prove_seal_leaves(
    depth: usize,
    leaf: impl Fn(usize) -> [EF; 2] + Sync,
    tape: &mut Tape,
) -> Result<(gkr::GkrProof<EF>, gkr::InputClaim<EF>), &'static str> {
    struct Source<L> {
        leaf: L,
        runs: [gkr::LeafRun<EF>; 1],
    }
    impl<L: Fn(usize) -> [EF; 2] + Sync> gkr::LeafSource<EF> for Source<L> {
        fn runs(&self) -> &[gkr::LeafRun<EF>] {
            &self.runs
        }
        fn read(&self, _: usize, offset: usize, len: usize) -> gkr::LeafBlock<EF> {
            let rows = (offset..offset + len).map(&self.leaf).collect::<Vec<_>>();
            gkr::LeafBlock {
                multiplicity: gkr::Multiplicity::Extension(rows.iter().map(|r| r[0]).collect()),
                denominators: gkr::Denominators::Literal(rows.iter().map(|r| r[1]).collect()),
            }
        }
    }
    gkr::prove_seal::<F, EF>(
        depth,
        &mut Source { leaf, runs: [gkr::LeafRun { start: 0, len: 1 << depth, constant: None }] },
        tape,
    )
}
fn equality(point: &[EF], index: usize) -> EF {
    point
        .iter()
        .enumerate()
        .map(|(i, &q)| if index >> (point.len() - 1 - i) & 1 == 1 { q } else { EF::one() - q })
        .product()
}
fn mle(matrix: &CompressedMatrix<F>, column: usize, point: &[EF]) -> EF {
    (0..matrix.total_height).map(|i| equality(point, i) * matrix.get(i, column)).sum()
}
fn known(k: Known, pair: [EF; 2]) -> EF {
    match k {
        Known::Alpha => pair[0],
        Known::BetaPower(i) => pair[1].exp_u64(i as u64),
        Known::First | Known::Last => EF::zero(),
        _ => panic!("unused known value"),
    }
}
fn add_affine(target: &mut Affine<EF>, other: Affine<EF>) {
    target.constant += other.constant;
    let mut terms = target.terms.iter().copied().collect::<BTreeMap<_, _>>();
    for (v, c) in other.terms {
        *terms.entry(v).or_insert(EF::zero()) += c;
    }
    target.terms = terms.into_iter().collect();
}

#[test]
fn mixed_height_gkr_joint_endpoint_matches_independent_oracles() {
    let mut symbolic = SymbolicAirBuilder::<F>::new_empty();
    symbolic.with_main_width(3);
    symbolic.width_max_beta_power(2);
    let x = symbolic.main[0].clone();
    let m = symbolic.main[1].clone();
    let y = symbolic.main[2].clone();
    let denominator = symbolic.lookup_denominator(
        F::from_canonical_u32(10).into(),
        [F::from_canonical_u32(20).into(), x.clone()],
    );
    symbolic.precomputed_lc_output.push(denominator);
    symbolic.lookup_infos.push(LookupInfo { multiplicity: m, is_send: true });
    symbolic.gate.push(x.clone() * x - y);
    let program = compile(&symbolic).unwrap();
    let matrix = |entries: &[(u32, u32)]| {
        CompressedMatrix::new(
            RowMajorMatrix::new(
                entries
                    .iter()
                    .flat_map(|&(x, m)| [x, m, x * x])
                    .map(F::from_canonical_u32)
                    .collect(),
                3,
            ),
            PaddingRow::None,
            entries.len(),
        )
    };
    let a = matrix(&[(3, 1), (7, 2), (3, 3), (7, 4)]);
    let b = matrix(&[(3, 4), (7, 6)]);
    let pair = [ext(7), ext(11)];
    let denominator = |x: F| {
        pair[0]
            + F::from_canonical_u32(10)
            + pair[1] * F::from_canonical_u32(20)
            + pair[1].square() * x
    };
    let leaf = |i| {
        let (matrix, row, sign) = if i < 4 {
            (&a, i, EF::one())
        } else if i < 6 {
            (&b, i - 4, -EF::one())
        } else {
            return [EF::zero(), EF::one()];
        };
        let m = sign * matrix.get(row, 1);
        let x = matrix.get(row, 0);
        [m, denominator(x)]
    };
    let rational: EF = (0..6)
        .map(|i| {
            let [numerator, denominator] = leaf(i);
            numerator / denominator
        })
        .sum();
    assert!(rational.is_zero());
    let mut prover_tape = Tape(ext(1));
    let mut verifier_tape = prover_tape.clone();
    let (gkr_proof, input) = prove_seal_leaves(3, leaf, &mut prover_tape).unwrap();
    let checked = gkr::verify_seal(3, &gkr_proof, &mut verifier_tape).unwrap();
    assert_eq!(input.point, checked.point);
    assert_eq!(input.weights, checked.weights);
    assert_eq!(input.claim, checked.claim);
    let independent: EF = (0..8)
        .map(|i| {
            let l = leaf(i);
            equality(&input.point, i) * l.iter().zip(input.weights).map(|(&a, b)| a * b).sum::<EF>()
        })
        .sum();
    assert_eq!(input.claim, independent);
    let mut corrupted = gkr_proof.clone();
    corrupted.layers[1].children[3] += EF::one();
    assert!(gkr::verify_seal(3, &corrupted, &mut Tape(ext(1))).is_err());
    let pole = |i| if i == 0 { [EF::zero(); 2] } else { leaf(i) };
    assert!(prove_seal_leaves(3, pole, &mut Tape(ext(1))).is_err());
    // Zero multiplicity cannot hide a denominator pole.
    for multiplicity in [EF::zero(), EF::one(), -EF::one()] {
        let pole = |i| if i == 0 { [multiplicity, EF::zero()] } else { leaf(i) };
        assert!(prove_seal_leaves(3, pole, &mut Tape(ext(1))).is_err());
    }
    let invalid = |i| {
        let mut value = leaf(i);
        if i == 0 {
            value[0] += EF::one();
        }
        value
    };
    assert!(prove_seal_leaves(3, invalid, &mut Tape(ext(1))).is_err());

    let gate_alpha = prover_tape.sample();
    assert_eq!(gate_alpha, verifier_tape.sample());
    let t = (0..2).map(|_| prover_tape.sample()).collect::<Vec<_>>();
    for &value in &t {
        assert_eq!(value, verifier_tape.sample());
    }
    let eta = prover_tape.sample();
    assert_eq!(eta, verifier_tape.sample());
    let mut bindings = Vec::new();
    for (h, offset, sign) in [(2, 0, EF::one()), (1, 4, -EF::one())] {
        let prefix = 3 - h;
        let scale = equality(&input.point[..prefix], offset >> h);
        let mut affine = Affine { constant: EF::zero(), terms: Vec::new() };
        for f in 0..1 {
            let mut part = program.affine(
                &[
                    (program.lookups[0].multiplicity, scale * sign * input.weights[2 * f]),
                    (program.lookups[0].denominator, scale * input.weights[2 * f + 1]),
                ],
                |k| known(k, pair),
            );
            part.constant -= scale * input.weights[2 * f + 1];
            add_affine(&mut affine, part);
        }
        bindings.push(affine);
    }
    let gate_weights = [[EF::one()], [gate_alpha]];
    let mut chips = vec![
        RowChip::new(
            &program,
            &a,
            None,
            bindings[0].clone(),
            input.point[1..].to_vec(),
            &gate_weights[0],
        ),
        RowChip::new(
            &program,
            &b,
            None,
            bindings[1].clone(),
            input.point[2..].to_vec(),
            &gate_weights[1],
        ),
    ];
    let initial = input.claim - input.weights[1];
    assert!(!initial.is_zero());
    let (joint, u, claim) =
        rows::prove(&mut chips, initial, &t, eta, &[], &mut prover_tape).unwrap();
    let (vu, vc) = rows::verify(2, 3, initial, &joint, &mut verifier_tape).unwrap();
    assert_eq!(u, vu);
    assert_eq!(claim, vc);
    let z = (0..3)
        .map(|c| mle(&a, c, &u))
        .chain((0..3).map(|c| mle(&b, c, &u[..1])))
        .collect::<Vec<_>>();
    for (i, chip) in chips.iter().enumerate() {
        assert_eq!(chip.terminal_sources().1, z[3 * i..3 * i + 3]);
    }
    let mut circuit = Circuit::new(6);
    let mut gate_maps = Vec::new();
    for i in 0..2 {
        gate_maps.push(circuit.append(
            &program,
            |s| match s {
                Source::Main(c) => 3 * i + c,
                _ => unreachable!(),
            },
            |k| known(k, pair),
        ));
    }
    let mut coefficients = circuit.weights();
    let mut endpoint_claim = claim;
    let eq_t =
        t.iter().zip(&u).map(|(&t, &u)| t * u + (EF::one() - t) * (EF::one() - u)).product::<EF>();
    for i in 0..2 {
        coefficients[gate_maps[i][program.gates[0]]] +=
            eta * eq_t * if i == 0 { EF::one() } else { gate_alpha };
        let h = if i == 0 { 2 } else { 1 };
        let eq_q = input.point[3 - h..]
            .iter()
            .zip(&u[..h])
            .map(|(&q, &u)| q * u + (EF::one() - q) * (EF::one() - u))
            .product::<EF>();
        let scale = eq_q / EF::from_canonical_usize(1usize << (2 - h));
        endpoint_claim -= scale * bindings[i].constant;
        for &(v, c) in &bindings[i].terms {
            match v {
                RowVar::Source(Source::Main(col)) => coefficients[3 * i + col] += scale * c,
                _ => panic!(),
            }
        }
    }
    let values = circuit.evaluate(&z);
    assert_eq!(coefficients.iter().zip(&values).map(|(&a, &b)| a * b).sum::<EF>(), endpoint_claim);
    let (endpoint, coeffs, ell) =
        circuit.prove(coefficients.clone(), endpoint_claim, &values, &mut prover_tape);
    let (verified, verified_ell) = circuit
        .verify(coefficients.clone(), endpoint_claim, &endpoint, &mut verifier_tape)
        .unwrap();
    assert_eq!(verified, coeffs);
    assert_eq!(verified_ell, ell);
    assert_eq!(ell, coeffs.iter().zip(&z).map(|(&a, &b)| a * b).sum());
    assert_eq!(prover_tape.0, verifier_tape.0);
    let false_initial = endpoint_claim + EF::one();
    let (_, false_coeffs, false_ell) =
        circuit.prove(coefficients, false_initial, &values, &mut Tape(ext(77)));
    assert_ne!(false_ell, false_coeffs.iter().zip(&z).map(|(&a, &b)| a * b).sum());
}

#[test]
fn sparse_endpoint_preserves_shared_skip_depth_aliases_and_selectors() {
    use prover_core::ir::symbolic::{SymbolicExpression, SymbolicVar};
    let mut s = SymbolicAirBuilder::<F>::new_empty();
    s.with_main_width(3);
    s.with_preprocessed_width(1);
    s.width_max_beta_power(0);
    let var = |v| SymbolicExpression::<SymbolicVar, F>::Variable(v);
    let x = s.main[0].clone();
    let y = s.main[1].clone();
    let prep = s.preprocessed()[0].clone();
    let z = s.main[2].clone();
    s.precomputed_lc_output
        .push(x.clone() + y.clone() * F::two() + prep.clone() - F::from_canonical_u32(3));
    let affine = var(SymbolicVar::Precomputed(0));
    let shared = x.clone() * y.clone();
    let second = affine * x.clone();
    let first = s.is_first_row();
    let last = s.is_last_row();
    s.gate.push(
        second.clone() * (shared.clone() + z.clone()) * shared.clone()
            + second
            + shared.clone() * shared
            + prep.clone() * y.clone()
            + first * prep
            - last * z,
    );
    let program = compile(&s).unwrap();
    let point = [ext(31), ext(41), ext(53)];
    let first = point.iter().map(|&r| EF::one() - r).product::<EF>();
    let last = point.iter().copied().product::<EF>();
    let known = |k| match k {
        Known::First => first,
        Known::Last => last,
        Known::BetaPower(0) => EF::one(),
        _ => panic!("unused known"),
    };
    // All five limbs are nonzero; none of these original coordinates is Boolean.
    let values = [ext(3), ext(7), ext(11), ext(19)];
    let source = |s| match s {
        Source::Main(c) => values[c],
        Source::Prep(0) => values[3],
        _ => unreachable!(),
    };
    let mut evaluated = Vec::new();
    program.evaluate(source, known, &mut evaluated);
    let (x, y, z, p) = (values[0], values[1], values[2], values[3]);
    let a = x + EF::two() * y + p - EF::from_canonical_u32(3);
    let shared = x * y;
    let second = a * x;
    let oracle =
        second * (shared + z) * shared + second + shared.square() + p * y + first * p - last * z;
    assert_eq!(evaluated[program.gates[0]], oracle);
    let mut circuit = Circuit::new(4);
    let ids = circuit.append(
        &program,
        |s| match s {
            Source::Main(c) => c,
            Source::Prep(0) => 3,
            _ => unreachable!(),
        },
        known,
    );
    assert!(circuit.layer_widths().len() >= 3);
    let mut weights = circuit.weights();
    weights[ids[program.gates[0]]] = ext(61);
    weights[0] = ext(67);
    let claim = oracle * ext(61) + values[0] * ext(67);
    let all = circuit.evaluate(&values);
    let mut prover = Tape(ext(79));
    let mut verifier = prover.clone();
    let (proof, a, ell) = circuit.prove(weights.clone(), claim, &all, &mut prover);
    let (checked, checked_ell) =
        circuit.verify(weights.clone(), claim, &proof, &mut verifier).unwrap();
    assert_eq!(a, checked);
    assert_eq!(ell, checked_ell);
    assert_eq!(prover.0, verifier.0);
    assert_eq!(ell, a.iter().zip(values).map(|(&a, z)| a * z).sum());
    for mutation in 0..3 {
        let mut bad = proof.clone();
        match mutation {
            0 => bad.layers[0].subtotal += EF::one(),
            1 => bad.layers[0].children[0] += EF::one(),
            _ => bad.layers.last_mut().unwrap().children[1] += EF::one(),
        }
        if let Ok((a, ell)) = circuit.verify(weights.clone(), claim, &bad, &mut Tape(ext(79))) {
            assert_ne!(ell, a.iter().zip(values).map(|(&a, z)| a * z).sum());
        }
    }
    let (_, a, ell) = circuit.prove(weights, claim + EF::one(), &all, &mut Tape(ext(79)));
    assert_ne!(ell, a.iter().zip(values).map(|(&a, z)| a * z).sum());
}

#[test]
fn joint_rounds_match_literal_mle_with_padding_and_phase_changes() {
    use prover_core::ir::symbolic::{SymbolicExpression, SymbolicVar};
    let mut symbolic = SymbolicAirBuilder::<F>::new_empty();
    symbolic.with_main_width(3);
    symbolic.with_preprocessed_width(1);
    symbolic.with_public_width(1);
    symbolic.width_max_beta_power(1);
    let x = symbolic.main[0].clone();
    let y = symbolic.main[1].clone();
    let z = symbolic.main[2].clone();
    let denom = symbolic.lookup_denominator(F::from_canonical_u32(1).into(), [x.clone()]);
    symbolic.precomputed_lc_output.push(denom);
    symbolic.lookup_infos.push(LookupInfo { multiplicity: z.clone(), is_send: true });
    let gate = SymbolicExpression::ConstantExt(ext(41)) * (x.clone() * x.clone() * x - y)
        + (symbolic.preprocessed[0].clone() - z.clone())
            * SymbolicExpression::Variable(SymbolicVar::IsFirstRow)
        + (z - symbolic.public[0].clone()) * SymbolicExpression::Variable(SymbolicVar::IsLastRow);
    symbolic.gate.push(gate.clone());
    symbolic.gate.push(gate);
    let program = compile(&symbolic).unwrap();
    let mut short_symbolic = symbolic.clone();
    short_symbolic.gate = vec![short_symbolic.main[0].clone() - short_symbolic.main[1].clone(); 2];
    let short_program = compile(&short_symbolic).unwrap();
    assert!(short_program.gate_degree() < program.gate_degree());
    let programs = [&program, &short_program];
    let public = [F::from_canonical_u32(11)];
    let cubic_row = |a: u32, c: u32| {
        let x = F::from_canonical_u32(a);
        [x, x.cube(), F::from_canonical_u32(c)]
    };
    let linear_row = |a: u32, c: u32| {
        let x = F::from_canonical_u32(a);
        [x, x, F::from_canonical_u32(c)]
    };
    let mains = [
        CompressedMatrix::new(
            RowMajorMatrix::new(
                [cubic_row(7, 43), cubic_row(13, 19), cubic_row(23, 31)]
                    .into_iter()
                    .flatten()
                    .collect(),
                3,
            ),
            PaddingRow::General(cubic_row(29, 11).to_vec()),
            4,
        ),
        CompressedMatrix::new(
            RowMajorMatrix::new(linear_row(37, 41).to_vec(), 3),
            PaddingRow::General(linear_row(47, 53).to_vec()),
            2,
        ),
    ];
    let preps = [
        CompressedMatrix::new(
            RowMajorMatrix::new(vec![F::from_canonical_u32(43)], 1),
            PaddingRow::General(vec![F::from_canonical_u32(60)]),
            4,
        ),
        CompressedMatrix::new(
            RowMajorMatrix::new(vec![F::from_canonical_u32(53)], 1),
            PaddingRow::General(vec![F::from_canonical_u32(70)]),
            2,
        ),
    ];
    let heights = [2, 1];
    let qs = [vec![ext(61), ext(67)], vec![ext(71)]];
    let bindings = (0..2)
        .map(|i| Affine {
            constant: ext(79 + i),
            terms: vec![
                (RowVar::Source(Source::Main(0)), ext(83 + i)),
                (RowVar::Source(Source::Main(2)), ext(89 + i)),
                (RowVar::Source(Source::Prep(0)), ext(97 + i)),
                (RowVar::First, ext(101 + i)),
                (RowVar::Last, ext(103 + i)),
            ],
        })
        .collect::<Vec<_>>();
    let weights = [vec![ext(107), ext(109)], vec![ext(113), ext(127)]];
    let t = vec![ext(131), ext(137), ext(139)];
    let eta = ext(149);
    // Independently expand the complete global polynomial over the original matrices.
    // Short chips use constant extension; normalization belongs only to their binding term.
    let polynomial = |point: &[EF]| -> EF {
        (0..2)
            .map(|i| {
                let u = &point[..heights[i]];
                let first: EF = u.iter().map(|&x| EF::one() - x).product();
                let last: EF = u.iter().copied().product();
                let main = (0..3).map(|c| mle(&mains[i], c, u)).collect::<Vec<_>>();
                let prep = mle(&preps[i], 0, u);
                let gate = if i == 0 {
                    ext(41) * (main[0].cube() - main[1])
                        + (prep - main[2]) * first
                        + (main[2] - public[0]) * last
                } else {
                    main[0] - main[1]
                };
                let binding = bindings[i].evaluate(|v| match v {
                    RowVar::Source(Source::Main(c)) => main[c],
                    RowVar::Source(Source::Prep(0)) => prep,
                    RowVar::First => first,
                    RowVar::Last => last,
                    _ => unreachable!(),
                });
                eta * prover_core::engine::multilinear::eq(&t, point)
                    * weights[i].iter().copied().sum::<EF>()
                    * gate
                    + prover_core::engine::multilinear::eq(&qs[i], u) * binding
                        / EF::from_canonical_usize(1usize << (3 - heights[i]))
            })
            .sum()
    };
    let boolean = |index: usize, bits: usize| {
        (0..bits).map(|i| EF::from_bool((index >> (bits - 1 - i)) & 1 != 0)).collect::<Vec<_>>()
    };
    let initial: EF = (0..8).map(|i| polynomial(&boolean(i, 3))).sum();
    let mut rows = (0..2)
        .map(|i| {
            RowChip::new(
                programs[i],
                &mains[i],
                Some(&preps[i]),
                bindings[i].clone(),
                qs[i].clone(),
                &weights[i],
            )
        })
        .collect::<Vec<_>>();
    let mut tape = Tape(ext(151));
    let mut oracle_tape = tape.clone();
    let (proof, u, claim) = rows::prove(&mut rows, initial, &t, eta, &public, &mut tape).unwrap();
    let mut suffix = Vec::new();
    for (round, messages) in proof.rounds.iter().enumerate() {
        let idx = 2 - round;
        for (x, &message) in messages.iter().enumerate() {
            let expected: EF = (0..1usize << idx)
                .map(|row| {
                    let mut point = boolean(row, idx);
                    point.push(EF::from_canonical_usize(x));
                    point.extend(suffix.iter().copied());
                    polynomial(&point)
                })
                .sum();
            assert_eq!(message, expected, "literal joint round {round}, interpolation {x}");
            oracle_tape.observe(message);
        }
        suffix.insert(0, oracle_tape.sample());
    }
    assert_eq!(u, suffix);
    assert_eq!(claim, polynomial(&u));
    assert_eq!(tape.sample(), oracle_tape.sample());
    for i in 0..2 {
        let (prep, main) = rows[i].terminal_sources();
        assert_eq!(prep, vec![mle(&preps[i], 0, &u[..heights[i]])]);
        for c in 0..3 {
            assert_eq!(main[c], mle(&mains[i], c, &u[..heights[i]]));
        }
    }
}

use prover_core::schema::manifest::{
    physical,
    tree::{Digest, NativeHasher},
};

fn subtree_oracle(start: usize, count: usize) -> Digest<F> {
    if count == 1 {
        return [F::from_canonical_usize(start); 16];
    }
    let left = physical::left_count(count);
    let right = count - left;
    physical::branch(
        &mut NativeHasher,
        F::from_canonical_usize(left),
        F::from_canonical_usize(right),
        &subtree_oracle(start, left),
        &subtree_oracle(start + left, right),
    )
    .unwrap()
}

#[test]
fn interval_join_matches_aligned_subtrees() {
    use recursion::{
        dsl::{
            bounded::IntegerRecorder,
            circuit::{self, Variable as V},
            hash::HashRecorder,
        },
        readers::physical::check_join,
    };
    for (start, left, right, total) in
        [(0, 32, 32, 64), (0, 32, 15, 47), (16, 8, 8, 64), (32, 8, 3, 43), (65504, 16, 15, 65535)]
    {
        let end = start + left + right;
        let (_, witness, result) = circuit::compile(|| {
            let mut integers = IntegerRecorder::default();
            let mut hash = HashRecorder::new(31);
            let a = subtree_oracle(start, left).map(V::input_base);
            let b = subtree_oracle(start + left, right).map(V::input_base);
            let [start, left, right, end, total] =
                [start, left, right, end, total].map(|x| integers.input(x as u64));
            check_join(&start, &left, &right, &end, &total, &mut integers)?;
            let root = physical::branch(&mut hash, left.limbs[0], right.limbs[0], &a, &b)?;
            Ok::<_, &'static str>(root.map(V::value))
        });
        assert_eq!(witness.first_failed_assertion, None, "{start}, {left}, {right}");
        assert_eq!(result.unwrap(), subtree_oracle(start, left + right).map(EF::from_base));
    }
}
