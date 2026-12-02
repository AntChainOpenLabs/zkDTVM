//! Row round transcript, prover reductions, and verification.

use crate::engine::{rows::*, sumcheck::SumcheckTranscript};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JointProof<E> {
    pub rounds: Vec<Vec<E>>,
}

/// Joint proof messages contain the total over all chips and their tiles.
/// The recursive wire omits the second evaluation fixed by the running claim.
pub struct JointRounds<E> {
    claim: E,
    compressed: bool,
    point: Vec<E>,
    proof: JointProof<E>,
}

/// Contributions from one chip before the global chip-height lift. A binding
/// message is either its two affine coefficients at an active bit, or its
/// already evaluated local claim while the chip is shorter than that bit.
pub struct RowMessage<'a, E> {
    pub height: usize,
    pub gate: &'a [E],
    pub binding: Option<(&'a [E], E, [E; 2])>,
    pub count: Option<[E; 2]>,
}

pub struct JointRound<'a, E> {
    pub t: &'a [E],
    pub index: usize,
    pub gate_scale: E,
    pub count_mix: E,
}

impl<E: Field> JointRound<'_, E> {
    pub fn add(&self, values: &mut [E], chip: RowMessage<'_, E>) {
        let idx = self.index;
        let active = idx < chip.height;
        let scale = E::from_canonical_usize(
            1usize << if active { self.t.len() - chip.height } else { self.t.len() - idx },
        )
        .inverse();
        let count = chip.count.map(|[a, b]| {
            [
                self.count_mix * scale * a,
                if active { self.count_mix * scale * (b - a) } else { E::zero() },
            ]
        });
        let next = self.t[idx];
        for (i, value) in values.iter_mut().enumerate() {
            let x = E::from_canonical_usize(i);
            let gate = chip.gate.get(i).copied().unwrap_or_else(|| evaluate(chip.gate, x));
            let eq_gate = next * x + (E::one() - next) * (E::one() - x);
            let binding = chip.binding.map_or(E::zero(), |(q, suffix, [a, b])| {
                if active {
                    let q = q[idx];
                    let eq = q * x + (E::one() - q) * (E::one() - x);
                    scale * suffix * eq * (a + x * b)
                } else {
                    scale * a
                }
            });
            *value += binding + self.gate_scale * eq_gate * gate;
            if let Some([a, b]) = count {
                *value += a + x * b;
            }
        }
    }
}

impl<E: Field> JointRounds<E> {
    pub fn new(initial: E, height: usize, compressed: bool) -> Self {
        Self {
            claim: initial,
            compressed,
            point: Vec::with_capacity(height),
            proof: JointProof { rounds: Vec::with_capacity(height) },
        }
    }

    pub fn observe(
        &self,
        values: &[E],
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<(), &'static str> {
        if values[0] + values[1] != self.claim {
            return Err("joint row initial/round claim");
        }
        for (i, &value) in values.iter().enumerate() {
            if !self.compressed || i != 1 {
                tape.observe(value);
            }
        }
        Ok(())
    }

    pub fn accept(&mut self, mut values: Vec<E>, r: E) {
        self.claim = evaluate(&values, r);
        if self.compressed {
            values.remove(1);
        }
        self.point.push(r);
        self.proof.rounds.push(values);
    }

    pub fn finish(mut self) -> (JointProof<E>, Vec<E>, E) {
        self.point.reverse();
        (self.proof, self.point, self.claim)
    }
}

pub fn prove<F: Field, E: ExtensionField<F>>(
    chips: &mut [RowChip<F, E>],
    initial: E,
    t: &[E],
    eta: E,
    public: &[F],
    transcript: &mut impl SumcheckTranscript<E>,
) -> Result<(JointProof<E>, Vec<E>, E), &'static str> {
    if chips.iter().any(|c| c.program.gates.iter().any(|&g| !c.program.info[g].outer_free)) {
        return Err("beta-dependent terminal gates require an explicit transcript challenge");
    }
    let spec = JointSpec {
        initial,
        t,
        eta,
        public,
        beta: E::zero(),
        count_mix: E::zero(),
        compressed: false,
    };
    Ok(prove_encoded_many(&mut [chips], &[spec], transcript, None)?.pop().unwrap())
}
pub(crate) struct JointSpec<'a, F, E> {
    pub initial: E,
    pub t: &'a [E],
    pub eta: E,
    pub public: &'a [F],
    pub beta: E,
    pub count_mix: E,
    pub compressed: bool,
}

/// Each message is bound before the challenge shared by every active member.
/// A shorter member contributes its own low-bit rounds, hence a point prefix.
pub(crate) fn prove_encoded_many<F: Field, E: ExtensionField<F>>(
    groups: &mut [&mut [RowChip<F, E>]],
    specs: &[JointSpec<'_, F, E>],
    transcript: &mut impl SumcheckTranscript<E>,
    workspace: Option<&crate::engine::working_set::LocalWorkspace>,
) -> Result<Vec<(JointProof<E>, Vec<E>, E)>, &'static str> {
    let plans = groups
        .iter()
        .zip(specs)
        .map(|(chips, spec)| {
            chips
                .iter()
                .map(|chip| {
                    GatePlan::joint::<F>(
                        chip.program,
                        chip.gate_weights.clone(),
                        spec.beta,
                        spec.public,
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    if let Some(workspace) = workspace {
        let mut need = RowWorkspace::default();
        for (chips, plans) in groups.iter().zip(&plans) {
            for (chip, plan) in chips.iter().zip(plans) {
                need.add(chip.row_workspace(plan));
            }
        }
        workspace.before_rows(need.bytes())?;
    }
    for (chips, spec) in groups.iter_mut().zip(specs) {
        let mut short_binding_eq: Vec<(Vec<E>, Vec<E>)> = Vec::new();
        for chip in chips
            .iter_mut()
            .filter(|chip| chip.height < spec.t.len() && !chip.program.lookups.is_empty())
        {
            let i = short_binding_eq.iter().position(|(q, _)| *q == chip.q).unwrap_or_else(|| {
                short_binding_eq.push((chip.q.clone(), EqPolynomial::new(chip.q.clone()).evals()));
                short_binding_eq.len() - 1
            });
            let track = chip.binding_values.as_ref().unwrap();
            chip.binding_root = track.pad
                + track
                    .values
                    .par_iter()
                    .zip(&short_binding_eq[i].1[track.start..track.start + track.values.len()])
                    .map(|(&a, &b)| a * b)
                    .sum::<E>();
        }
    }
    let height = specs.iter().map(|spec| spec.t.len()).max().unwrap_or(0);
    let mut rounds = specs
        .iter()
        .map(|spec| JointRounds::new(spec.initial, spec.t.len(), spec.compressed))
        .collect::<Vec<_>>();
    let mut gate_suffix = vec![E::one(); specs.len()];
    for idx in (0..height).rev() {
        let mut pending = Vec::with_capacity(groups.len());
        for (member, ((chips, plans), spec)) in groups.iter_mut().zip(&plans).zip(specs).enumerate()
        {
            if idx >= spec.t.len() {
                continue;
            }
            let degree = chips.iter().map(|chip| chip.program.joint_degree()).max().unwrap_or(1);
            let gate_eq = packed_eq::<F, E>(&spec.t[..idx]);
            chips.iter_mut().zip(plans).for_each(|(chip, plan)| {
                if idx + 1 == chip.height {
                    chip.prepare_gate(plan);
                }
            });
            let mut values = vec![E::zero(); degree + 1];
            let mut binding_eq: Vec<(&[E], Vec<E::ExtensionPacking>)> = Vec::new();
            for chip in chips.iter().filter(|c| idx < c.height && !c.q.is_empty()) {
                let q = &chip.q[..idx];
                if !binding_eq.iter().any(|(point, _)| *point == q) {
                    binding_eq.push((q, packed_eq::<F, E>(q)));
                }
            }
            let inv = spec.t[idx].try_inverse().unwrap_or_else(E::zero);
            let mixer = JointRound {
                t: spec.t,
                index: idx,
                gate_scale: spec.eta * gate_suffix[member],
                count_mix: spec.count_mix,
            };
            let messages = chips
                .iter()
                .zip(plans)
                .map(|(chip, plan)| {
                    let (gate, binding) = if idx < chip.height {
                        let gate = chip.gate_round(plan, idx, &gate_eq, spec.t[idx], inv);
                        let binding = if chip.q.is_empty() {
                            [E::zero(); 2]
                        } else {
                            let q = &chip.q[..idx];
                            let (_, eq) = binding_eq.iter().find(|(point, _)| *point == q).unwrap();
                            chip.binding_round(idx, eq)
                        };
                        (gate, binding)
                    } else {
                        (vec![E::zero()], [chip.binding_root, E::zero()])
                    };
                    let count = chip
                        .program
                        .step_count
                        .as_ref()
                        .filter(|(_, columns)| !columns.is_empty())
                        .map(|_| {
                            if idx < chip.height {
                                chip.count_round(idx)
                            } else {
                                [chip.count_sum, E::zero()]
                            }
                        });
                    (gate, binding, count)
                })
                .collect::<Vec<_>>();
            let mut gate_rounds = Vec::with_capacity(chips.len());
            for (chip, (gate, binding, count)) in chips.iter().zip(messages) {
                mixer.add(
                    &mut values,
                    RowMessage {
                        height: chip.height,
                        gate: &gate,
                        count,
                        binding: (!chip.program.lookups.is_empty()).then_some((
                            &chip.q,
                            chip.binding_suffix,
                            binding,
                        )),
                    },
                );
                gate_rounds.push(gate);
            }
            rounds[member].observe(&values, transcript)?;
            pending.push((member, values, gate_rounds));
        }
        let r = transcript.sample();
        for (member, values, gate_rounds) in pending {
            rounds[member].accept(values, r);
            let chips = &mut groups[member];
            chips
                .iter_mut()
                .zip(gate_rounds)
                .zip(&plans[member])
                .filter(|((chip, _), _)| idx < chip.height)
                .for_each(|((chip, gate), plan)| {
                    if idx > 0 {
                        chip.gate_sum = evaluate(&gate, r);
                    }
                    chip.bind(
                        idx,
                        r,
                        delayed_lift(chip.program.gate_degree(), chip.height, plan.base_gates),
                    );
                });
            let t = specs[member].t[idx];
            gate_suffix[member] *= t * r + (E::one() - t) * (E::one() - r);
        }
    }
    Ok(rounds.into_iter().map(JointRounds::finish).collect())
}

/// Per-source factors remain affine until each round interpolates them. The
/// coefficient backing is owned independently for the subsequent PCS query.
pub enum RowFactors<'a, E> {
    Ordinary(Vec<Affine<E>>),
    Native(&'a auxiliary::NativeSource<E>),
}

impl<E> RowFactors<'_, E> {
    pub fn forms(&self) -> &[Affine<E>] {
        match self {
            Self::Ordinary(forms) => forms,
            Self::Native(plan) => &plan.forms,
        }
    }
}

pub struct LocalColumns<'a, E, A> {
    pub witness: A,
    pub factors: RowFactors<'a, E>,
}

impl<F: Field, E: ExtensionField<F>> LocalColumns<'_, E, CpuSource<F, E>> {
    fn original_tracks<'a, 'r>(
        &'a self,
        layout: &SourceLayout,
        rows: RowSources<'r, F>,
    ) -> (usize, Vec<E>, impl Fn(usize, usize) -> E + Sync + use<'a, 'r, F, E>) {
        let forms = self.factors.forms();
        let affine_width = forms.len();
        let stored = self.witness.coefficients.stored_height();
        let read = move |row, column: usize| {
            if column < affine_width {
                forms[column].evaluate_base(|v| rows.at(row, v))
            } else {
                self.witness.inverse_at(row, column - affine_width)
            }
        };
        let width = affine_width + layout.width();
        let pad = if stored < rows.main().height() {
            (0..width).map(|column| read(stored, column)).collect()
        } else {
            vec![E::zero(); width]
        };
        (stored, pad, read)
    }
}

pub struct LinearSpec<'a, E> {
    pub claims: &'a [crate::engine::global_rows::LinearClaim<E>],
    pub weights: &'a [Vec<E>],
    pub adjacency: Vec<(crate::engine::global_rows::Adjacency, &'a [E], &'a [E])>,
}

pub struct LocalAuxiliaryInput<'a, F: Field, E: ExtensionField<F>, A, R = std::convert::Infallible>
{
    pub layout: &'a LocalLayout,
    pub programs: &'a [Program<E>],
    pub sources: &'a [RowSources<'a, F, R>],
    pub lookup: &'a [LocalColumns<'a, E, A>],
    pub mix: &'a RowMix<E>,
    pub public: PublicRows<'a, F>,
    pub beta: E,
    pub count_mix: E,
    pub count_claim: E,
    pub placed: bool,
    pub site_weights: Option<&'a [Vec<E>]>,
    pub linear: Option<crate::engine::global_rows::LinearRows<E>>,
    pub linear_spec: Option<LinearSpec<'a, E>>,
}

pub enum PublicRows<'a, F> {
    Shared(&'a [F]),
    ByOwner { values: &'a [&'a [F]], owners: &'a [usize] },
}

impl<'a, F> PublicRows<'a, F> {
    pub fn source(&self, rank: usize) -> &'a [F] {
        match self {
            Self::Shared(public) => public,
            Self::ByOwner { values, owners } => values[owners[rank]],
        }
    }
}

struct LocalLookupTrack<'a, F, E> {
    layout: &'a SourceLayout,
    auxiliary: &'a LocalColumns<'a, E, CpuSource<F, E>>,
    rows: Option<CpuRowTracks<E>>,
    weights: Vec<E>,
    site_weights: &'a [E],
    initial: E,
}

/// Bind every participating member's message at the same absolute bit before
/// sampling the common challenge. The resulting points share MSB prefixes.
pub fn prove_auxiliary_many<F: Field, E: ExtensionField<F>>(
    inputs: &mut [LocalAuxiliaryInput<'_, F, E, CpuSource<F, E>>],
    tape: &mut impl SumcheckTranscript<E>,
) -> Result<Vec<AuxiliaryRowResult<E>>, &'static str> {
    let mut states = inputs
        .iter_mut()
        .map(|input| {
            let mut chips = input
                .programs
                .iter()
                .zip(input.sources)
                .zip(&input.mix.gates)
                .map(|((program, &rows), weights)| {
                    RowChip::with_optional_binding(program, rows, None, Vec::new(), weights.clone())
                })
                .collect::<Vec<_>>();
            let plans = chips
                .iter()
                .enumerate()
                .map(|(rank, chip)| {
                    GatePlan::joint::<F>(
                        chip.program,
                        chip.gate_weights.clone(),
                        input.beta,
                        input.public.source(rank),
                    )
                })
                .collect::<Vec<_>>();
            let mut lookup = input
                .layout
                .sources
                .iter()
                .zip(input.lookup)
                .zip(&input.mix.inverses)
                .enumerate()
                .peekable();
            let lookup = chips
                .iter_mut()
                .enumerate()
                .map(|(rank, _)| {
                    if lookup.peek().is_none_or(|(_, ((source, _), _))| source.rank != rank) {
                        return None;
                    }
                    let (i, ((layout, auxiliary), weights)) = lookup.next().unwrap();
                    let site_weights =
                        input.site_weights.map_or(&[][..], |weights| weights[i].as_slice());
                    let accounts = site_weights
                        .iter()
                        .zip(&auxiliary.witness.counts)
                        .map(|(&weight, &count)| weight * E::from_canonical_u64(count))
                        .sum();
                    Some(LocalLookupTrack {
                        initial: input.mix.initial(&auxiliary.witness.sums, accounts),
                        layout,
                        auxiliary,
                        rows: None,
                        weights: weights.clone(),
                        site_weights,
                    })
                })
                .collect::<Vec<_>>();
            let rounds = JointRounds::new(input.count_claim, input.layout.height, true);
            (chips, plans, lookup, rounds, input.layout.degree, E::one(), input.linear.take())
        })
        .collect::<Vec<_>>();
    let height = inputs.iter().map(|input| input.mix.point.len()).max().unwrap_or(0);
    for bit in (0..height).rev() {
        let mut pending = Vec::new();
        for (member, (input, (chips, plans, lookup, rounds, degree, suffix, linear))) in
            inputs.iter().zip(&mut states).enumerate()
        {
            let point = &input.mix.point;
            if bit >= point.len() {
                continue;
            }
            let eq_table = packed_eq::<F, E>(&point[..bit]);
            let target = point[bit];
            let inverse = target.try_inverse().unwrap_or_else(E::zero);
            let mut values = vec![E::zero(); *degree + 1];
            let mixer = JointRound {
                t: point,
                index: bit,
                gate_scale: *suffix,
                count_mix: input.count_mix,
            };
            let pack = E::ExtensionPacking::from_f;
            let sum_weights = input.mix.sums.iter().copied().map(pack).collect::<Vec<_>>();
            let messages = chips
                .iter_mut()
                .zip(plans.iter())
                .zip(lookup.iter())
                .map(|((chip, plan), lookup)| {
                    let mut values = vec![E::zero(); *degree + 1];
                    let active = bit < chip.height;
                    if bit + 1 == chip.height {
                        chip.prepare_gate(plan);
                    }
                    let gate = if active {
                        chip.gate_round(plan, bit, &eq_table, target, inverse)
                    } else {
                        vec![E::zero()]
                    };
                    let count = chip.count_values.as_ref().map(|_| {
                        if active {
                            chip.count_round(bit)
                        } else {
                            [chip.count_sum, E::zero()]
                        }
                    });
                    mixer.add(
                        &mut values,
                        RowMessage { height: chip.height, gate: &gate, binding: None, count },
                    );
                    let Some(lookup) = lookup else {
                        return (gate, values);
                    };
                    if !active {
                        let value =
                            auxiliary::row_normalization::<E>(point.len(), bit) * lookup.initial;
                        values.iter_mut().for_each(|v| *v += value);
                        return (gate, values);
                    }
                    let source = lookup.auxiliary;
                    let layout = lookup.layout;
                    let local_degree =
                        layout.batches.iter().map(auxiliary::Batch::row_degree).max().unwrap();
                    let weights = lookup.weights.iter().copied().map(pack).collect::<Vec<_>>();
                    let offset = source.factors.forms().len();
                    let stride = layout.fingerprints() + 1;
                    let site_weights =
                        lookup.site_weights.iter().copied().map(pack).collect::<Vec<_>>();
                    let relation = |row: &[_]| {
                        let (residual, total) = auxiliary::row_terms(
                            layout,
                            &weights,
                            &sum_weights,
                            &row[offset..],
                            |f, site| match source.factors {
                                RowFactors::Ordinary(_) => {
                                    auxiliary::local_term(site, f, |i, j| row[stride * i + j])
                                }
                                RowFactors::Native(plan) => plan.fraction(f, site, row),
                            },
                        );
                        let counts = match source.factors {
                            RowFactors::Ordinary(_) => E::ExtensionPacking::zero(),
                            RowFactors::Native(plan) => plan
                                .sites
                                .iter()
                                .zip(&site_weights)
                                .filter(|(site, _)| site.counted.is_some())
                                .map(|(site, &weight)| {
                                    weight * site.numerator.unsigned(&row[site.factors.clone()])
                                })
                                .sum(),
                        };
                        (residual, total + counts)
                    };
                    let (residual, total) = match &lookup.rows {
                        Some(tracks) => tracks.round::<F>(&point[..bit], local_degree, relation),
                        None => {
                            let (stored, pad, read) = source.original_tracks(layout, chip.rows);
                            CpuRowTracks::round_from::<F>(
                                stored,
                                &pad,
                                read,
                                &point[..bit],
                                local_degree,
                                relation,
                            )
                        }
                    };
                    auxiliary::add_source_round(
                        &mut values,
                        &residual[..=local_degree],
                        &total[..=local_degree],
                        target,
                        *suffix,
                        auxiliary::row_normalization(point.len(), chip.height),
                    );
                    (gate, values)
                })
                .collect::<Vec<_>>();
            let mut gate_rounds = Vec::with_capacity(chips.len());
            for (gate, contribution) in messages {
                gate_rounds.push(gate);
                for (target, value) in values.iter_mut().zip(contribution) {
                    *target += value;
                }
            }
            if let Some(linear) = linear {
                linear.add_round(bit, &mut values);
            }
            rounds.observe(&values, tape)?;
            pending.push((member, values, gate_rounds));
        }
        let r = tape.sample();
        for (member, values, gate_rounds) in pending {
            let (chips, plans, lookup, rounds, _, suffix, linear) = &mut states[member];
            rounds.accept(values, r);
            if let Some(linear) = linear {
                linear.fold(bit, r);
            }
            chips
                .iter_mut()
                .zip(plans.iter())
                .zip(gate_rounds)
                .zip(lookup.iter_mut())
                .filter(|(((chip, _), _), _)| bit < chip.height)
                .for_each(|(((chip, plan), gate), lookup)| {
                    if bit > 0 {
                        chip.gate_sum = evaluate(&gate, r);
                        if let Some(track) = lookup {
                            match &mut track.rows {
                                Some(rows) => rows.fold(r),
                                unbound @ None => {
                                    let (stored, pad, read) =
                                        track.auxiliary.original_tracks(track.layout, chip.rows);
                                    *unbound = Some(CpuRowTracks::first_fold(stored, pad, read, r));
                                }
                            }
                        }
                    }
                    chip.bind(
                        bit,
                        r,
                        delayed_lift(chip.program.gate_degree(), chip.height, plan.base_gates),
                    );
                });
            *suffix *= crate::engine::multilinear::eq(&[inputs[member].mix.point[bit]], &[r]);
        }
    }
    Ok(states
        .into_iter()
        .map(|(_, _, lookup, rounds, _, _, _)| {
            let (proof, point, endpoint) = rounds.finish();
            let inverses = lookup
                .into_iter()
                .flatten()
                .map(|track| {
                    let columns = track.auxiliary;
                    let last = (track.layout.log_height > 0).then(|| point[0]);
                    columns.witness.inverse_endpoint(track.rows.as_ref(), last)
                })
                .collect();
            AuxiliaryRowResult { proof, point, endpoint, inverses }
        })
        .collect())
}

pub struct AuxiliaryRowResult<E> {
    pub proof: JointProof<E>,
    pub point: Vec<E>,
    pub endpoint: E,
    pub inverses: Vec<Vec<E>>,
}

#[cfg(test)]
mod gate_beta_tests {
    use crate::{
        engine::rows::*,
        ir::symbolic::{SymbolicAirBuilder, SymbolicExpression, SymbolicVar},
        protocol::{Challenge as E, Val as F},
    };
    use p3_field::AbstractField;
    fn polynomial(alpha: bool) -> SymbolicAirBuilder<F> {
        let mut s = SymbolicAirBuilder::<F>::new_empty();
        s.main = (0..2).map(|i| SymbolicExpression::Variable(SymbolicVar::Main(i))).collect();
        s.beta_powers =
            (0..2).map(|i| SymbolicExpression::Variable(SymbolicVar::BetaPowers(i))).collect();
        let coefficient = if alpha {
            SymbolicExpression::Variable(SymbolicVar::Alpha)
        } else {
            s.beta_powers[1].clone()
        };
        s.gate.push(coefficient * s.main[1].clone() + s.main[0].clone());
        s
    }
    #[test]
    fn gate_beta_checks_nonconstant_coefficients_in_the_extension_field() {
        let symbolic = polynomial(false);
        let program = crate::ir::program::compile(&symbolic).unwrap();
        assert_eq!(program.fingerprint_degree(), 1);
        let beta = E::from_base_fn(|i| F::from_canonical_usize(3 + 2 * i));
        let evaluate = |beta: E, coefficient: F| {
            let plan = GatePlan::compile::<F>(&program, vec![E::one()], beta, &[], false);
            let layout = &plan.first_layout;
            let mut scratch = Scratch {
                base: vec![F::zero(); layout.base_len],
                extension: vec![E::zero(); layout.extension_len],
            };
            let inputs = plan
                .frontier
                .iter()
                .map(|f| {
                    f.evaluate_base(|v| match v {
                        RowVar::Source(Source::Main(0)) => F::zero(),
                        RowVar::Source(Source::Main(1)) => coefficient,
                        _ => unreachable!(),
                    })
                })
                .collect::<Vec<_>>();
            let constants = plan
                .nodes
                .iter()
                .map(|n| match *n {
                    GateNode::Constant(c)
                    | GateNode::Input(_, c)
                    | GateNode::ShiftProduct(_, c) => c,
                    _ => E::zero(),
                })
                .collect::<Vec<_>>();
            plan.run::<F, F, E>(
                |i| inputs[i].as_base_slice()[0],
                |i| inputs[i],
                layout,
                &constants,
                &[E::one()],
                &mut scratch,
            )
        };
        assert_eq!(evaluate(beta, F::zero()), E::zero());
        assert_eq!(
            evaluate(E::zero(), F::one()),
            E::zero(),
            "zero would miss a nonconstant witness coefficient"
        );
        assert_eq!(
            evaluate(beta, F::one()),
            beta,
            "actual transcript beta must reach gate evaluation"
        );
        assert!(
            crate::ir::program::compile(&polynomial(true)).is_err(),
            "lookup alpha remains unavailable to ordinary gates"
        );
    }

    #[test]
    fn delayed_base_round_matches_original_extension_rows() {
        use p3_matrix::{compressed::PaddingRow, dense::RowMajorMatrix};
        let mut symbolic = polynomial(false);
        let [a, b] = [symbolic.main[0].clone(), symbolic.main[1].clone()];
        symbolic.gate = vec![
            a.clone()
                * (a - SymbolicExpression::Constant(F::one()))
                * (b + SymbolicExpression::Constant(F::two())),
        ];
        let program = crate::ir::program::compile(&symbolic).unwrap();
        let (past, next, t) = (
            E::from_base_fn(|i| F::from_canonical_usize(i + 2)),
            E::from_base_fn(|i| F::from_canonical_usize(i + 12)),
            E::from_base_fn(|i| F::from_canonical_usize(2 * i + 3)),
        );
        let mix = t + next;
        let main = CompressedMatrix::new(
            RowMajorMatrix::new(
                (0..9)
                    .flat_map(|i| [F::from_bool(i % 3 == 1), F::from_canonical_usize(i + 1)])
                    .collect(),
                2,
            ),
            PaddingRow::Zero { width: 2 },
            16,
        );
        let plan = GatePlan::compile::<F>(&program, vec![mix], E::zero(), &[], true);
        let binding = Affine { constant: E::zero(), terms: Vec::new() };
        let mut chip = RowChip::new(&program, &main, None, binding, Vec::new(), vec![mix]);
        assert!(delayed_lift(program.gate_degree(), chip.height, plan.base_gates));
        chip.prepare_gate(&plan);
        chip.bind(3, past, true);
        let suffix = [t, next];
        let eq = EqPolynomial::new(suffix.to_vec()).evals();
        let rounds = chip.second_base_round(&plan, 2, &packed_eq::<F, E>(&suffix), 3, 1);
        let read = |quad, column, x: E| {
            let [a00, a10, a01, a11] =
                [0, 1, 2, 3].map(|r| E::from_base(main.get(4 * quad + r, column)));
            (E::one() - x) * ((E::one() - past) * a00 + past * a10)
                + x * ((E::one() - past) * a01 + past * a11)
        };
        for x in [0, 2, 3] {
            let want = eq
                .iter()
                .enumerate()
                .map(|(quad, &eq)| {
                    let x = E::from_canonical_usize(x);
                    let a = read(quad, 0, x);
                    eq * mix * a * (a - E::one()) * (read(quad, 1, x) + E::two())
                })
                .sum::<E>();
            assert_eq!(rounds[x], want);
        }
        chip.bind(2, next, true);
        let folded = chip.gate_folded.as_ref().unwrap();
        let lanes = <F as Field>::Packing::WIDTH;
        for row in 0..4 {
            for (column, form) in plan.frontier.iter().enumerate() {
                let mut values = vec![[E::zero(); 2]; lanes];
                unpack_rows::<F, E, 2>(&folded.pair(row / (2 * lanes), column), &mut values);
                let got = values[row / 2 % lanes][row % 2];
                let want = form.constant
                    + form
                        .terms
                        .iter()
                        .map(|&(var, weight)| {
                            let RowVar::Source(Source::Main(i)) = var else { unreachable!() };
                            weight * read(row, i, next)
                        })
                        .sum::<E>();
                assert_eq!(got, want);
            }
        }
    }
}

pub fn verify<E: Field>(
    height: usize,
    degree: usize,
    claim: E,
    proof: &JointProof<E>,
    transcript: &mut impl SumcheckTranscript<E>,
) -> Result<(Vec<E>, E), &'static str> {
    verify_encoded_many(&[(height, degree, claim, proof)], false, transcript)
        .map(|mut results| results.pop().unwrap())
}

pub fn verify_auxiliary_many<E: Field>(
    inputs: &[(usize, usize, E, &JointProof<E>)],
    transcript: &mut impl SumcheckTranscript<E>,
) -> Result<Vec<(Vec<E>, E)>, &'static str> {
    verify_encoded_many(inputs, true, transcript)
}

fn verify_encoded_many<E: Field>(
    inputs: &[(usize, usize, E, &JointProof<E>)],
    compressed: bool,
    transcript: &mut impl SumcheckTranscript<E>,
) -> Result<Vec<(Vec<E>, E)>, &'static str> {
    for &(height, degree, _, proof) in inputs {
        let width = degree + usize::from(!compressed);
        if degree == 0
            || proof.rounds.len() != height
            || proof.rounds.iter().any(|v| v.len() != width)
        {
            return Err("joint row round shape");
        }
    }
    let mut results = inputs
        .iter()
        .map(|&(height, _, claim, _)| (Vec::with_capacity(height), claim))
        .collect::<Vec<_>>();
    for bit in (0..inputs.iter().map(|x| x.0).max().unwrap_or(0)).rev() {
        for (&(height, _, _, proof), (_, claim)) in inputs.iter().zip(&results) {
            if height <= bit {
                continue;
            }
            let values = &proof.rounds[height - 1 - bit];
            if !compressed && values[0] + values[1] != *claim {
                return Err("joint row sum claim");
            }
            for &value in values {
                transcript.observe(value);
            }
        }
        let r = transcript.sample();
        for (&(height, _, _, proof), (point, claim)) in inputs.iter().zip(&mut results) {
            if height <= bit {
                continue;
            }
            let sent = &proof.rounds[height - 1 - bit];
            if compressed {
                let mut values = sent.clone();
                values.insert(1, *claim - sent[0]);
                *claim = evaluate(&values, r);
            } else {
                *claim = evaluate(sent, r);
            }
            point.push(r);
        }
    }
    for (point, _) in &mut results {
        point.reverse();
    }
    Ok(results)
}
