//! Native terminal protocol. Trusted AIR/key metadata owns every source and site.
//!
//! 1. Bind the Main root and ordered active AIR inventory before sampling.
//! 2. Grind the lookup nonce, sample fingerprints, and reduce the lookup ladder.
//! 3. Bind gates and jointly reduce the row relations to one evaluation point.
//! 4. Reduce the endpoint circuit to coefficients over original Prep and Main values.
//!
//! The leaf verifier follows this order in `verifier/seal/src/algebra.rs`.

use crate::{
    engine::{
        arithmetic::VerifierArithmetic,
        endpoint::{Circuit, EndpointProof},
        gkr::{self, GkrProof, InputClaim},
        keys::ProvingKey,
        multilinear::eq,
        proof::{Proof, UnitCommitment},
        raw::RowBacking,
        rows::{self, JointProof, PrepRows, RowChip, RowSources},
        sumcheck::SumcheckTranscript,
        trace::CompressedMatrix,
    },
    ir::{
        air::{
            active_shape_transcript_words, derive_active_shape_from, AirSchema, ChipIdentity,
            FiniteLookupMapping, QuinticExtendable,
        },
        program::{row_index, Affine, Known, Program, RowVar, Source},
    },
    protocol::{
        staged::ProtocolDriver,
        traits::{Challenger, OpeningProof, ProofProtocol},
    },
    Challenge, Chip, Val,
};
use p3_field::{AbstractExtensionField, AbstractField, ExtensionField, Field, PrimeField32};
use p3_matrix::Dimensions;
use p3_maybe_rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{borrow::Borrow, cmp::Reverse, sync::Arc, time::Instant};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TerminalProof<E> {
    pub log_heights: Vec<usize>,
    pub lookup_nonce: u32,
    pub gkr: GkrProof<E>,
    pub joint: JointProof<E>,
    pub endpoint: EndpointProof<E>,
}
impl<E> TerminalProof<E> {
    pub fn owned_bytes(&self) -> usize {
        use pcs::whir::whir_types::vector_owned_bytes as vec_bytes;
        vec_bytes(&self.log_heights, |_| 0)
            + self.gkr.owned_bytes()
            + vec_bytes(&self.joint.rounds, |r| vec_bytes(r, |_| 0))
            + vec_bytes(&self.endpoint.layers, |l| vec_bytes(&l.rounds, |_| 0))
    }
}

pub struct Site {
    pub chip: usize,
    pub ordinal: usize,
    pub start: usize,
    pub height: usize,
}
pub struct Layout {
    pub sites: Vec<Site>,
    pub depth: usize,
    pub height: usize,
    pub prep_offsets: Vec<usize>,
    pub main_offsets: Vec<usize>,
    pub sources: usize,
}

pub fn original_layout<E>(
    programs: &[impl Borrow<Program<E>>],
    prep: &[(ChipIdentity, Dimensions)],
    height: usize,
    depth: usize,
) -> Layout {
    let mut sources = 0;
    let prep_offsets = prep
        .iter()
        .map(|(_, d)| {
            let offset = sources;
            sources += d.width;
            offset
        })
        .collect();
    let main_offsets = programs
        .iter()
        .map(|p| {
            let offset = sources;
            sources += p.borrow().main_width;
            offset
        })
        .collect();
    Layout { sites: Vec::new(), depth, height, prep_offsets, main_offsets, sources }
}

pub fn layout<F: PrimeField32, E: Field>(
    programs: &[Program<E>],
    names: &[ChipIdentity],
    heights: &[usize],
    prep: &[(ChipIdentity, Dimensions)],
    limit: usize,
) -> Result<Layout, &'static str> {
    if programs.is_empty() || programs.len() != heights.len() || programs.len() != names.len() {
        return Err("terminal active manifest length");
    }
    let mut budget = crate::LookupBudget::default();
    for (p, &h) in programs.iter().zip(heights) {
        if h > limit {
            return Err("terminal height exceeds trusted role");
        }
        if p.fingerprint_degree() > ::protocol::interaction::NATIVE_LOOKUP_DEGREE_LIMIT {
            return Err("Seal lookup fingerprint degree");
        }
        // The degree bound applies per program. The budget counts lookups across all padded rows.
        budget.add::<F>(p.lookups.len(), h)?;
    }
    let height = *heights.iter().max().unwrap();
    let mut sites = programs
        .iter()
        .enumerate()
        .flat_map(|(chip, program)| {
            (0..program.lookups.len()).map(move |ordinal| Site {
                chip,
                ordinal,
                start: 0,
                height: heights[chip],
            })
        })
        .collect::<Vec<_>>();
    let labels = names.iter().map(ChipIdentity::name).collect::<Vec<_>>();
    sites.sort_unstable_by_key(|s| (Reverse(s.height), &labels[s.chip], s.ordinal));
    let mut start = 0;
    for site in &mut sites {
        site.start = start;
        start += 1usize << site.height;
    }
    if start == 0 {
        return Err("terminal lookup inventory is empty");
    }
    let depth = start.next_power_of_two().ilog2() as usize;
    for (_, d) in prep {
        if !d.height.is_power_of_two() || d.height.ilog2() as usize > limit {
            return Err("terminal trusted prep height");
        }
    }
    let mut layout = original_layout(programs, prep, height, depth);
    layout.sites = sites;
    Ok(layout)
}

/// Resolved affine leaves. Sources are base-valued, but a challenge-free
/// multiplicity may still have non-base extension coefficients.
pub struct SiteLeaves<'a, F, E, R = std::convert::Infallible> {
    pub start: usize,
    pub height: usize,
    pub rows: RowSources<'a, F, R>,
    pub multiplicity: Affine<E>,
    pub base_multiplicity: Option<Affine<F>>,
    pub constant: E,
    pub denominators: Vec<(RowVar, E)>,
    pub finite: Option<FiniteTuple<F>>,
}

pub struct FiniteTuple<F> {
    pub mapping: Option<FiniteLookupMapping>,
    pub inputs: Vec<Affine<F>>,
    address: fn(&[u32]) -> Option<usize>,
}
impl<'a, F: PrimeField32, E: ExtensionField<F>, R> SiteLeaves<'a, F, E, R> {
    fn new(
        start: usize,
        height: usize,
        rows: RowSources<'a, F, R>,
        multiplicity: Affine<E>,
        denominator: &Affine<E>,
        finite: Option<FiniteTuple<F>>,
    ) -> Self {
        let base = |x: E| {
            x.as_base_slice()[1..].iter().all(Field::is_zero).then_some(x.as_base_slice()[0])
        };
        let base_multiplicity = base(multiplicity.constant).and_then(|constant| {
            let terms = multiplicity
                .terms
                .iter()
                .map(|&(v, c)| Some((v, base(c)?)))
                .collect::<Option<Vec<_>>>()?;
            Some(Affine { constant, terms })
        });
        Self {
            start,
            height,
            rows,
            multiplicity,
            base_multiplicity,
            constant: denominator.constant,
            denominators: denominator.terms.clone(),
            finite,
        }
    }
    fn at(&self, row: usize, v: RowVar) -> F {
        self.rows.at(row, v)
    }
    pub fn denominator(&self, row: usize) -> E {
        self.denominator_with(|v| self.at(row, v))
    }
    fn denominator_with(&self, read: impl Fn(RowVar) -> F) -> E {
        self.denominators.iter().fold(self.constant, |sum, &(v, c)| sum + c * read(v))
    }
    fn address(&self, row: usize) -> Option<usize> {
        self.address_with(|v| self.at(row, v))
    }
    fn address_with(&self, read: impl Fn(RowVar) -> F) -> Option<usize> {
        let FiniteTuple { address, inputs, .. } = self.finite.as_ref()?;
        if inputs.len() > 4 {
            return None;
        }
        let mut values = [0u32; 4];
        for (v, f) in values.iter_mut().zip(inputs) {
            *v = f.evaluate(&read).as_canonical_u32();
        }
        address(&values[..inputs.len()])
    }
    pub fn variables(&self) -> Vec<RowVar> {
        let mut vars = self
            .multiplicity
            .terms
            .iter()
            .map(|&(v, _)| v)
            .chain(self.denominators.iter().map(|&(v, _)| v))
            .collect::<Vec<_>>();
        if let Some(FiniteTuple { inputs, .. }) = &self.finite {
            vars.extend(inputs.iter().flat_map(|f| f.terms.iter().map(|&(v, _)| v)));
        }
        vars.sort();
        vars.dedup();
        vars
    }
    pub fn intervals(&self) -> Vec<(usize, usize, bool)> {
        let varying = self.variables().into_iter().map(|v| self.rows.extent(v)).collect::<Vec<_>>();
        let mut cuts = vec![0, self.height];
        for span in &varying {
            cuts.extend([span.start, span.end]);
        }
        cuts.sort();
        cuts.dedup();
        cuts.windows(2)
            .filter(|w| w[0] < w[1])
            .map(|w| {
                let constant =
                    w[1] - w[0] == 1 || varying.iter().all(|r| w[1] <= r.start || w[0] >= r.end);
                (w[0], w[1] - w[0], constant)
            })
            .collect()
    }
}
struct SiteSource<'a, F: Field, E: ExtensionField<F>> {
    sites: Vec<SiteLeaves<'a, F, E>>,
    runs: Vec<gkr::LeafRun<E>>,
    run_sites: Vec<Option<usize>>,
    dictionary: Option<Arc<Vec<E>>>,
    projections: Vec<Option<rows::LinearProjection<F, E, RowVar, 1>>>,
}
impl<'a, F: PrimeField32, E: ExtensionField<F>> SiteSource<'a, F, E> {
    fn new(input: LookupInputs<'a, F, E>, dictionary: Option<Arc<Vec<E>>>) -> Self {
        let (runs, run_sites) = input.runs(dictionary.as_deref().map(Vec::as_slice));
        let projections = input
            .sites
            .iter()
            .map(|site| {
                (!(dictionary.is_some() && site.finite.is_some())).then(|| {
                    rows::LinearProjection::new(
                        [site.constant],
                        &site.denominators.iter().map(|&(v, c)| (v, [c])).collect::<Vec<_>>(),
                    )
                })
            })
            .collect();
        Self { sites: input.sites, runs, run_sites, dictionary, projections }
    }

    fn workspace(&self, depth: usize) -> u128 {
        let ext = std::mem::size_of::<E>() as u128;
        let mut dense = 0;
        let mut projections = self.dictionary.as_ref().map_or(0, |d| d.capacity() as u128 * ext);
        for (run, site) in self.runs.iter().zip(&self.run_sites) {
            if run.constant.is_some() {
                continue;
            }
            let i = site.expect("varying leaf run has an original source");
            let m = &self.sites[i].base_multiplicity;
            let multiplicity = m.as_ref().map_or(ext, |m| if m.terms.is_empty() { 0 } else { 4 });
            let addresses = u128::from(self.projections[i].is_none()) * 4;
            dense += run.len as u128;
            projections += run.len as u128 * (ext + multiplicity + addresses);
        }
        gkr::typed_workspace::<E>(1u128 << depth, dense, self.runs.len() as u128, projections)
    }
}
impl<F: PrimeField32, E: ExtensionField<F>> gkr::LeafSource<E> for SiteSource<'_, F, E> {
    fn retire(&mut self) {
        self.dictionary = None;
        self.projections.clear();
        self.sites.clear();
    }
    fn runs(&self) -> &[gkr::LeafRun<E>] {
        &self.runs
    }
    fn read(&self, run: usize, offset: usize, len: usize) -> gkr::LeafBlock<E> {
        let index = self.run_sites[run].unwrap();
        let site = &self.sites[index];
        let start = self.runs[run].start + offset - site.start;
        let multiplicity = if let Some(m) = &site.base_multiplicity {
            if m.terms.is_empty() {
                gkr::Multiplicity::Constant(m.constant.as_canonical_u32())
            } else {
                gkr::Multiplicity::Base(
                    (start..start + len)
                        .map(|row| m.evaluate(|v| site.at(row, v)).as_canonical_u32())
                        .collect(),
                )
            }
        } else {
            gkr::Multiplicity::Extension(
                (start..start + len)
                    .map(|row| site.multiplicity.evaluate_base(|v| site.at(row, v)))
                    .collect(),
            )
        };
        let denominators = if let Some(projection) = &self.projections[index] {
            gkr::Denominators::Literal(if len >= 16 {
                projection
                    .tile(start, len, |row, v| site.at(row, v))
                    .into_iter()
                    .map(|[value]| value)
                    .collect()
            } else {
                (start..start + len).map(|row| site.denominator(row)).collect()
            })
        } else if let (Some(dictionary), Some(_)) = (&self.dictionary, &site.finite) {
            let mut addresses = Vec::with_capacity(len);
            let mut exceptions = Vec::new();
            for row in start..start + len {
                let address =
                    site.address(row).filter(|&a| a < dictionary.len()).unwrap_or_else(|| {
                        let a = dictionary.len() + exceptions.len();
                        if exceptions.len() == exceptions.capacity() {
                            exceptions.reserve_exact(
                                (len - exceptions.len()).min(exceptions.len().max(4)),
                            );
                        }
                        exceptions.push(site.denominator(row));
                        a
                    });
                addresses.push(u32::try_from(address).expect("bounded finite dictionary block"));
            }
            gkr::Denominators::Indexed { addresses, dictionary: Arc::clone(dictionary), exceptions }
        } else {
            gkr::Denominators::Literal(
                (start..start + len).map(|row| site.denominator(row)).collect(),
            )
        };
        gkr::LeafBlock { multiplicity, denominators }
    }
}

pub fn known<F: Field, E: ExtensionField<F>>(
    public: &[F],
    alpha: E,
    beta: E,
    k: Known,
    first: E,
    last: E,
    index: E,
) -> E {
    match k {
        Known::Public(i) => E::from_base(public[i]),
        Known::Alpha => alpha,
        Known::BetaPower(i) => beta.exp_u64(i as u64),
        Known::First => first,
        Known::Last => last,
        Known::Index => index,
        Known::IndexLimb { .. } => E::zero(),
        Known::Scope => E::zero(),
    }
}

fn prefix<E: VerifierArithmetic>(q: &[E], address: usize, height: usize) -> E {
    let depth = q.len();
    q[..q.len() - height]
        .iter()
        .enumerate()
        .map(|(i, &q)| if address >> (depth - 1 - i) & 1 == 1 { q } else { E::one() - q })
        .product()
}

pub fn bindings<E: VerifierArithmetic>(
    programs: &[Program<E>],
    layout: &Layout,
    input: &InputClaim<E>,
    affine: impl Fn(usize, &[(usize, E)]) -> Affine<E>,
) -> Vec<Affine<E>> {
    let mut roots = vec![Vec::new(); programs.len()];
    let mut neutral = vec![E::zero(); programs.len()];
    for site in &layout.sites {
        let lookup = programs[site.chip].lookups[site.ordinal];
        let scale = prefix(&input.point, site.start, site.height);
        neutral[site.chip] += scale;
        let [numerator, denominator] = input.weights;
        roots[site.chip]
            .push((lookup.multiplicity, scale * if lookup.send { numerator } else { -numerator }));
        roots[site.chip].push((lookup.denominator, scale * denominator));
    }
    roots
        .into_iter()
        .enumerate()
        .map(|(i, roots)| {
            let mut binding = affine(i, &roots);
            // Each real denominator is d-1; unused addresses contribute the known 1.
            binding.constant -= neutral[i] * input.weights[1];
            let mut terms = std::collections::BTreeMap::new();
            for (source, coefficient) in binding.terms {
                *terms.entry(source).or_insert(E::zero()) += coefficient;
            }
            binding.terms = terms.into_iter().filter(|(_, c)| !c.known_zero()).collect();
            binding
        })
        .collect()
}

pub fn gate_challenges<E: VerifierArithmetic>(
    programs: &[Program<E>],
    height: usize,
    t: &mut impl SumcheckTranscript<E>,
) -> (Vec<Vec<E>>, Vec<E>, E) {
    let alpha = t.sample();
    let mut power = E::one();
    let weights = programs
        .iter()
        .map(|p| {
            p.gates
                .iter()
                .map(|_| {
                    let w = power;
                    power *= alpha;
                    w
                })
                .collect()
        })
        .collect();
    let point = (0..height).map(|_| t.sample()).collect();
    let eta = t.sample();
    (weights, point, eta)
}

pub fn step_count<E: VerifierArithmetic>(
    programs: &[Program<E>],
    public: impl FnOnce(usize) -> E,
    tape: &mut impl SumcheckTranscript<E>,
) -> (E, E) {
    programs.iter().find_map(|p| p.step_count.as_ref()).map_or(
        (E::zero(), E::zero()),
        |&(index, _)| {
            let mix = tape.sample();
            (mix, mix * public(index))
        },
    )
}

pub fn endpoint_with_known<E: VerifierArithmetic>(
    programs: &[impl Borrow<Program<E>>],
    layout: &Layout,
    prep_indices: &[Option<usize>],
    heights: &[usize],
    binding: &[Affine<E>],
    input: &InputClaim<E>,
    gate_weights: &[Vec<E>],
    t: &[E],
    eta: E,
    u: &[E],
    count_mix: E,
    active_step_mask: Option<&[bool]>,
    public: impl Fn(Known, E, E, E) -> E,
    mut claim: E,
) -> (Circuit<E>, Vec<E>, E) {
    let mut circuit = Circuit::new(layout.sources);
    let mut maps = Vec::new();
    let source = |i: usize, s: Source| match s {
        Source::Main(c) => layout.main_offsets[i] + c,
        Source::Prep(c) => layout.prep_offsets[prep_indices[i].expect("trusted prep source")] + c,
    };
    for (i, p) in programs.iter().map(Borrow::borrow).enumerate() {
        let up = &u[..heights[i]];
        let first = up.iter().map(|&r| E::one() - r).product();
        let last = up.iter().copied().product();
        let index = row_index(up);
        maps.push((
            circuit.append(p, |s| source(i, s), |k| public(k, first, last, index)),
            first,
            last,
            index,
        ));
    }
    let mut coefficients = circuit.weights();
    let scale = eta * eq(t, u);
    for (i, p) in programs.iter().map(Borrow::borrow).enumerate() {
        let h = heights[i];
        let up = &u[..h];
        let b = &binding[i];
        let (map, first, last, index) = &maps[i];
        let steps =
            p.step_count.as_ref().filter(|_| active_step_mask.is_none_or(|active| active[i]));
        let height_scale =
            if !p.lookups.is_empty() || steps.is_some_and(|(_, cols)| !cols.is_empty()) {
                E::from_f(E::F::from_canonical_usize(1usize << (layout.height - h)).inverse())
            } else {
                E::zero()
            };
        let factor = if p.lookups.is_empty() {
            E::zero()
        } else {
            height_scale * eq(&input.point[input.point.len() - h..], up)
        };
        claim -= factor
            * (b.constant
                + b.terms
                    .iter()
                    .filter_map(|&(v, c)| match v {
                        RowVar::First => Some(c * *first),
                        RowVar::Last => Some(c * *last),
                        RowVar::Index => Some(c * *index),
                        _ => None,
                    })
                    .sum::<E>());
        for &(v, c) in &b.terms {
            if let RowVar::Source(s) = v {
                coefficients[source(i, s)] += factor * c;
            }
        }
        if let Some((_, columns)) = steps {
            let weight = count_mix * height_scale;
            for &column in columns {
                coefficients[source(i, Source::Main(column))] += weight;
            }
        }
        for (&gate, &weight) in p.gates.iter().zip(&gate_weights[i]) {
            coefficients[map[gate]] += scale * weight;
        }
    }
    (circuit, coefficients, claim)
}

/// A fixed endpoint DAG may include inactive AIRs without allocating any of
/// their row tables. Their original columns are the known zero vector; only
/// actual source columns are authenticated by PCS. Nonlinear descent still
/// retains every affine residual, including coefficients of those zero slots.
pub struct RegisteredEndpoint<E> {
    pub circuit: Circuit<E>,
    pub weights: Vec<E>,
    pub claim: E,
    sources: usize,
    active_sources: usize,
    mapping: Vec<(std::ops::Range<usize>, std::ops::Range<usize>)>,
}
impl<E: VerifierArithmetic> RegisteredEndpoint<E> {
    pub fn expand(&self, active: &[E]) -> Result<Vec<E>, &'static str> {
        if active.len() != self.active_sources {
            return Err("registered endpoint source width");
        }
        let mut result = vec![E::zero(); self.sources];
        for (from, to) in &self.mapping {
            result[to.clone()].copy_from_slice(&active[from.clone()]);
        }
        Ok(result)
    }
    pub fn project(&self, full: &[E]) -> Result<Vec<E>, &'static str> {
        if full.len() != self.sources {
            return Err("registered endpoint coefficient width");
        }
        let mut result = vec![E::zero(); self.active_sources];
        for (to, from) in &self.mapping {
            result[to.clone()].copy_from_slice(&full[from.clone()]);
        }
        Ok(result)
    }
}

pub fn registered_endpoint<E: VerifierArithmetic>(
    registry: &[(ChipIdentity, impl Borrow<Program<E>>)],
    external_preprocessing: bool,
    active_names: &[ChipIdentity],
    active_layout: &Layout,
    prep: &[(ChipIdentity, Dimensions)],
    heights: &[usize],
    binding: &[Affine<E>],
    input: &InputClaim<E>,
    gate_weights: &[Vec<E>],
    t: &[E],
    eta: E,
    u: &[E],
    count_mix: E,
    public: impl Fn(Known, E, E, E) -> E,
    claim: E,
) -> Result<RegisteredEndpoint<E>, &'static str> {
    if registry.is_empty()
        || active_names.len() != heights.len()
        || active_names.len() != binding.len()
        || active_names.len() != gate_weights.len()
        || registry.iter().map(|(n, _)| n).collect::<std::collections::HashSet<_>>().len()
            != registry.len()
    {
        return Err("registered endpoint inventory");
    }
    let programs = registry.iter().map(|(_, p)| p.borrow()).collect::<Vec<_>>();
    // An absent optional provider has no original P source. Reserve known-zero
    // columns only inside the fixed endpoint DAG, as for absent Main columns;
    // they are neither committed nor included in the opening obligations.
    let mut full_prep = if external_preprocessing { Vec::new() } else { prep.to_vec() };
    for (name, program) in registry.iter().filter(|_| external_preprocessing) {
        let program = program.borrow();
        if program.prep_width == 0 {
            continue;
        }
        let dimensions = match prep.iter().find(|(n, _)| n == name) {
            Some((_, dimensions)) => *dimensions,
            None if !active_names.contains(name) => {
                Dimensions { width: program.prep_width, height: 1 }
            }
            None => return Err("active endpoint preprocessing missing"),
        };
        full_prep.push((name.clone(), dimensions));
    }
    let layout = original_layout(&programs, &full_prep, active_layout.height, active_layout.depth);
    let mut full_heights = Vec::new();
    let mut full_binding = Vec::new();
    let mut full_gate_weights = Vec::new();
    let mut active_step_mask = Vec::with_capacity(registry.len());
    let mut prep_indices = Vec::new();
    let mut mapping = Vec::new();
    for (index, (name, dimensions)) in prep.iter().enumerate() {
        let slot =
            full_prep.iter().position(|(n, _)| n == name).ok_or("endpoint original P owner")?;
        mapping.push((
            active_layout.prep_offsets[index]..active_layout.prep_offsets[index] + dimensions.width,
            layout.prep_offsets[slot]..layout.prep_offsets[slot] + dimensions.width,
        ));
    }
    let mut seen = vec![false; active_names.len()];
    for (slot, (name, p)) in registry.iter().enumerate() {
        let p = p.borrow();
        let offset = layout.main_offsets[slot];
        let prep_index = full_prep.iter().position(|(n, _)| n == name);
        if p.prep_width != 0 && prep_index.is_none_or(|i| full_prep[i].1.width != p.prep_width) {
            return Err("registered endpoint preprocessing");
        }
        prep_indices.push(prep_index);
        let active = active_names.iter().position(|n| n == name);
        active_step_mask.push(active.is_some());
        match active {
            Some(i) => {
                if seen[i] || gate_weights[i].len() != p.gates.len() {
                    return Err("registered endpoint active identity");
                }
                seen[i] = true;
                full_heights.push(heights[i]);
                full_binding.push(binding[i].clone());
                full_gate_weights.push(gate_weights[i].clone());
                mapping.push((
                    active_layout.main_offsets[i]..active_layout.main_offsets[i] + p.main_width,
                    offset..offset + p.main_width,
                ));
            }
            None => {
                full_heights.push(0);
                full_binding.push(Affine { constant: E::zero(), terms: Vec::new() });
                full_gate_weights.push(vec![E::zero(); p.gates.len()]);
            }
        }
    }
    if seen.iter().any(|v| !v) {
        return Err("active AIR outside endpoint registry");
    }
    let (circuit, weights, claim) = endpoint_with_known(
        &programs,
        &layout,
        &prep_indices,
        &full_heights,
        &full_binding,
        input,
        &full_gate_weights,
        t,
        eta,
        u,
        count_mix,
        Some(&active_step_mask),
        public,
        claim,
    );
    Ok(RegisteredEndpoint {
        circuit,
        weights,
        claim,
        sources: layout.sources,
        active_sources: active_layout.sources,
        mapping,
    })
}

pub fn coefficients<E: VerifierArithmetic>(
    layout: &Layout,
    programs: &[Program<E>],
    prep: &[(ChipIdentity, Dimensions)],
    a: &[E],
) -> Vec<Vec<Vec<E>>> {
    vec![
        prep.iter()
            .enumerate()
            .map(|(i, (_, d))| a[layout.prep_offsets[i]..layout.prep_offsets[i] + d.width].to_vec())
            .collect(),
        programs
            .iter()
            .enumerate()
            .map(|(i, p)| a[layout.main_offsets[i]..layout.main_offsets[i] + p.main_width].to_vec())
            .collect(),
    ]
}

pub(crate) fn compile_programs<A: AirSchema<Val>>(
    chips: &[&Chip<A, Val>],
) -> Vec<Program<Challenge>>
where
    Val: QuinticExtendable,
{
    chips.iter().map(|c| c.terminal_program().clone()).collect()
}

fn seal_domain<S: ProofProtocol>(driver: &mut ProtocolDriver<S>) {
    driver.observe_values(&[Val::from_canonical_u32(::protocol::pins::SEAL_TRANSCRIPT_DOMAIN)]);
}

/// Algebraic proof before its original-source PCS obligations are discharged.
/// This is deliberately not a verified proof: all coefficients must still be
/// authenticated against their actual source roots.
pub struct ProvedAlgebra<S: ProofProtocol, M = Arc<CompressedMatrix<Val>>> {
    pub data: crate::engine::proof::UnitMainData<S, M, ()>,
    pub terminal: TerminalProof<Challenge>,
    pub point: Vec<Challenge>,
    pub coefficients: Vec<Vec<Vec<Challenge>>>,
    pub target: Challenge,
}

pub struct JointAlgebra<E> {
    lookup_nonce: u32,
    pub programs: Vec<Program<E>>,
    pub names: Vec<ChipIdentity>,
    pub prep: Vec<(ChipIdentity, Dimensions)>,
    pub heights: Vec<usize>,
    pub layout: Layout,
    pub fingerprint: (E, E),
    pub input: InputClaim<E>,
    pub binding: Vec<Affine<E>>,
    pub gate_weights: Vec<Vec<E>>,
    pub t: Vec<E>,
    pub eta: E,
    pub count_mix: E,
    pub point: Vec<E>,
    pub claim: E,
    pub gkr: GkrProof<E>,
    pub joint: JointProof<E>,
    pub original_values: Vec<E>,
}

/// The trusted program and actual raw row sources are fixed by the native
/// protocol owner. Numerical backends choose the layout of their generations.
pub struct LookupInputs<'a, F, E, R = std::convert::Infallible> {
    pub depth: usize,
    pub sites: Vec<SiteLeaves<'a, F, E, R>>,
    /// Key-owned provider site indices in its exported ordinal order.
    pub provider: Vec<usize>,
}

impl<F: PrimeField32, E: ExtensionField<F>, R> LookupInputs<'_, F, E, R> {
    pub fn runs(&self, dictionary: Option<&[E]>) -> (Vec<gkr::LeafRun<E>>, Vec<Option<usize>>) {
        self.runs_with(dictionary, |site, row, var| self.sites[site].at(row, var))
    }
    pub fn runs_with(
        &self,
        dictionary: Option<&[E]>,
        read: impl Fn(usize, usize, RowVar) -> F,
    ) -> (Vec<gkr::LeafRun<E>>, Vec<Option<usize>>) {
        let mut runs = Vec::<gkr::LeafRun<E>>::new();
        let mut indices = Vec::new();
        for (i, site) in self.sites.iter().enumerate() {
            for (offset, len, constant) in site.intervals() {
                let value = constant.then(|| {
                    let read = |v| read(i, offset, v);
                    let m = site.multiplicity.evaluate_base(read);
                    let d = site
                        .address_with(read)
                        .and_then(|i| dictionary?.get(i).copied())
                        .unwrap_or_else(|| site.denominator_with(read));
                    [m, d]
                });
                let start = site.start + offset;
                if let Some(prev) = runs.last_mut() {
                    if value.is_some() && prev.constant == value && prev.start + prev.len == start {
                        prev.len += len;
                        continue;
                    }
                }
                runs.push(gkr::LeafRun { start, len, constant: value });
                indices.push(Some(i));
            }
        }
        let end = self.sites.last().map_or(0, |site| site.start + site.height);
        if end < 1 << self.depth {
            runs.push(gkr::LeafRun {
                start: end,
                len: (1 << self.depth) - end,
                constant: Some([E::zero(), E::one()]),
            });
            indices.push(None);
        }
        (runs, indices)
    }
}

pub struct JointInputs<'a, 'r, F, E, R = std::convert::Infallible> {
    pub programs: &'a [Program<E>],
    pub sources: &'a [RowSources<'r, F, R>],
    pub bindings: &'a [Affine<E>],
    pub gate_weights: &'a [Vec<E>],
    pub lookup_point: &'a [E],
    pub t: &'a [E],
    pub eta: E,
    pub count_mix: E,
    pub initial: E,
    pub public: &'a [F],
    pub beta: E,
    pub layout: &'a Layout,
    pub prep_indices: &'a [Option<usize>],
}

pub type JointResult<E> = (JointProof<E>, Vec<E>, E, Vec<E>);

pub trait TerminalNumerics<F: PrimeField32, E: ExtensionField<F>, R = std::convert::Infallible> {
    fn gkr(
        &mut self,
        input: LookupInputs<'_, F, E, R>,
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<(GkrProof<E>, InputClaim<E>), &'static str>;
    fn joint(
        &mut self,
        input: JointInputs<'_, '_, F, E, R>,
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<JointResult<E>, &'static str> {
        Ok(self.joint_many(&[input], tape)?.pop().unwrap())
    }
    fn joint_many(
        &mut self,
        inputs: &[JointInputs<'_, '_, F, E, R>],
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<Vec<JointResult<E>>, &'static str>;
}

pub struct CpuTerminal<'a>(pub Option<&'a crate::engine::working_set::LocalWorkspace>);

impl<F: PrimeField32, E: ExtensionField<F>> TerminalNumerics<F, E> for CpuTerminal<'_> {
    fn gkr(
        &mut self,
        input: LookupInputs<'_, F, E>,
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<(GkrProof<E>, InputClaim<E>), &'static str> {
        let depth = input.depth;
        let width = input.provider.len();
        let dictionary = input.provider.first().map(|&i| {
            let entries = input.sites[i].height * width;
            Arc::new(
                (0..entries)
                    .into_par_iter()
                    .map(|index| {
                        let site = &input.sites[input.provider[index % width]];
                        let row = index / width;
                        site.denominator(row)
                    })
                    .collect::<Vec<_>>(),
            )
        });
        let mut source = SiteSource::new(input, dictionary);
        tracing::debug!(
            real_leaves = source.sites.iter().map(|s| s.height).sum::<usize>(),
            constant_leaves =
                source.runs.iter().filter(|r| r.constant.is_some()).map(|r| r.len).sum::<usize>(),
            dictionary_bytes = source.dictionary.as_ref().map_or(0, |d| d.len() * size_of::<E>()),
            "terminal leaf source"
        );
        if let Some(w) = self.0 {
            w.before_gkr(source.workspace(depth))?;
        }
        let proof = gkr::prove_seal::<F, E>(depth, &mut source, tape)?;
        drop(source);
        if let Some(w) = self.0 {
            w.after_gkr()?;
        }
        Ok(proof)
    }

    fn joint_many(
        &mut self,
        inputs: &[JointInputs<'_, '_, F, E>],
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<Vec<JointResult<E>>, &'static str> {
        let mut groups = inputs
            .iter()
            .map(|input| {
                input
                    .programs
                    .iter()
                    .enumerate()
                    .map(|(i, program)| {
                        let height = input.sources[i].main().height().ilog2() as usize;
                        let q = if program.lookups.is_empty() {
                            Vec::new()
                        } else {
                            input.lookup_point[input.lookup_point.len() - height..].to_vec()
                        };
                        RowChip::with_rows(
                            program,
                            input.sources[i],
                            input.bindings[i].clone(),
                            q,
                            &input.gate_weights[i],
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let specs = inputs
            .iter()
            .map(|input| rows::JointSpec {
                initial: input.initial,
                t: input.t,
                eta: input.eta,
                public: input.public,
                beta: input.beta,
                count_mix: input.count_mix,
                compressed: false,
            })
            .collect::<Vec<_>>();
        let mut slices = groups.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>();
        let proofs = rows::prove_encoded_many(&mut slices, &specs, tape, self.0)?;
        drop(slices);
        let mut results = Vec::with_capacity(inputs.len());
        for ((input, rows), (proof, point, claim)) in inputs.iter().zip(groups).zip(proofs) {
            let mut original = vec![E::zero(); input.layout.sources];
            let mut eq = std::collections::BTreeMap::new();
            for (i, row) in rows.iter().enumerate() {
                let weights = eq.entry(row.height).or_insert_with(|| {
                    crate::engine::multilinear::numeric_eq_table(&point[..row.height])
                });
                let values = row.main_values(weights);
                let offset = input.layout.main_offsets[i];
                original[offset..offset + values.len()].copy_from_slice(&values);
                if let Some(j) = input.prep_indices[i] {
                    let values = row.prep_values(&point[..row.height], weights);
                    let offset = input.layout.prep_offsets[j];
                    original[offset..offset + values.len()].copy_from_slice(&values);
                }
            }
            results.push((proof, point, claim, original));
        }
        Ok(results)
    }
}

fn prove_algebra_using<S: ProofProtocol, A: AirSchema<Val>, M: RowBacking<Val, R>, R>(
    config: &S,
    chips: &[&Chip<A, Val>],
    preprocessing: &[(ChipIdentity, crate::engine::backend::OriginalMatrix)],
    data: crate::engine::proof::UnitMainData<S, M, ()>,
    driver: &mut ProtocolDriver<S>,
    numerics: &mut impl TerminalNumerics<Val, Challenge, R>,
    workspace: Option<&crate::engine::working_set::LocalWorkspace>,
    grind: impl FnOnce(&Challenger<S>) -> Result<Val, &'static str>,
) -> Result<ProvedAlgebra<S, M>, &'static str>
where
    Val: QuinticExtendable,
{
    let joint = prove_joint_with(
        config,
        chips,
        &preprocessing
            .iter()
            .map(|(name, matrix)| (name, PrepRows::Original(matrix.view())))
            .collect::<Vec<_>>(),
        &data,
        driver,
        numerics,
        grind,
    )?;
    let result = finish_algebra::<S>(
        chips.iter().any(|chip| chip.air.external_preprocessed()),
        &data.public_values,
        joint,
        driver,
        workspace,
    )?;
    Ok(ProvedAlgebra {
        data,
        terminal: result.terminal,
        point: result.point,
        coefficients: result.coefficients,
        target: result.target,
    })
}

pub(crate) struct AlgebraResult<E> {
    pub terminal: TerminalProof<E>,
    pub point: Vec<E>,
    pub coefficients: Vec<Vec<Vec<E>>>,
    pub target: E,
}

fn finish_algebra<S: ProofProtocol>(
    external_preprocessing: bool,
    public: &[Val],
    joint: JointAlgebra<Challenge>,
    driver: &mut ProtocolDriver<S>,
    workspace: Option<&crate::engine::working_set::LocalWorkspace>,
) -> Result<AlgebraResult<Challenge>, &'static str>
where
    Val: QuinticExtendable,
{
    let JointAlgebra {
        programs,
        names,
        prep,
        heights,
        layout,
        fingerprint,
        input,
        binding,
        gate_weights,
        t,
        eta,
        count_mix,
        point,
        claim,
        gkr,
        joint,
        original_values,
        lookup_nonce,
        ..
    } = joint;
    let started = Instant::now();
    let registered = names.iter().cloned().zip(&programs).collect::<Vec<_>>();
    let mut endpoint = registered_endpoint(
        &registered,
        external_preprocessing,
        &names,
        &layout,
        &prep,
        &heights,
        &binding,
        &input,
        &gate_weights,
        &t,
        eta,
        &point,
        count_mix,
        |k, first, last, index| {
            known(public, Challenge::zero(), fingerprint.1, k, first, last, index)
        },
        claim,
    )?;
    let full_z = endpoint.expand(&original_values)?;
    let values = endpoint.circuit.evaluate(&full_z);
    let weights = std::mem::take(&mut endpoint.weights);
    let (endpoint_proof, a, ell) = endpoint.circuit.prove(weights, endpoint.claim, &values, driver);
    if a.iter().zip(&full_z).map(|(&a, &z)| a * z).sum::<Challenge>() != ell {
        return Err("terminal endpoint original functional");
    }
    let a = endpoint.project(&a)?;
    drop(values);
    drop(endpoint);
    let a = coefficients(&layout, &programs, &prep, &a);
    if let Some(workspace) = workspace {
        workspace.after_rows()?;
    }
    pcs::whir::profile::add_ms("open.terminal_endpoint_ms", started.elapsed().as_millis());
    Ok(AlgebraResult {
        terminal: TerminalProof {
            log_heights: heights,
            lookup_nonce,
            gkr,
            joint,
            endpoint: endpoint_proof,
        },
        point,
        coefficients: a,
        target: ell,
    })
}

pub fn original_preprocessing<S: ProofProtocol>(
    pk: &ProvingKey<S>,
) -> Vec<(ChipIdentity, crate::engine::backend::OriginalMatrix)> {
    let mut preprocessing = pk
        .chip_ordering
        .iter()
        .map(|(name, &index)| (index, (name.clone(), pk.traces[index].clone())))
        .collect::<Vec<_>>();
    preprocessing.sort_by_key(|(index, _)| *index);
    preprocessing.into_iter().map(|(_, source)| source).collect()
}

struct PreparedJoint<'r, F: Field, E, R> {
    lookup_nonce: u32,
    programs: Vec<Program<E>>,
    names: Vec<ChipIdentity>,
    prep: Vec<(ChipIdentity, Dimensions)>,
    heights: Vec<usize>,
    layout: Layout,
    fingerprint: (E, E),
    input: InputClaim<E>,
    binding: Vec<Affine<E>>,
    gate_weights: Vec<Vec<E>>,
    t: Vec<E>,
    eta: E,
    count_mix: E,
    count_claim: E,
    sources: Vec<RowSources<'r, F, R>>,
    prep_indices: Vec<Option<usize>>,
    public: &'r [F],
    gkr: GkrProof<E>,
}
impl<'r, F: Field, E: ExtensionField<F>, R> PreparedJoint<'r, F, E, R> {
    fn numerical_input(&self) -> JointInputs<'_, 'r, F, E, R> {
        JointInputs {
            programs: &self.programs,
            sources: &self.sources,
            bindings: &self.binding,
            gate_weights: &self.gate_weights,
            lookup_point: &self.input.point,
            t: &self.t,
            eta: self.eta,
            count_mix: self.count_mix,
            initial: self.input.claim - self.input.weights[1] + self.count_claim,
            public: self.public,
            beta: self.fingerprint.1,
            layout: &self.layout,
            prep_indices: &self.prep_indices,
        }
    }
    fn finish(self, (joint, point, claim, original_values): JointResult<E>) -> JointAlgebra<E> {
        JointAlgebra {
            lookup_nonce: self.lookup_nonce,
            programs: self.programs,
            names: self.names,
            prep: self.prep,
            heights: self.heights,
            layout: self.layout,
            fingerprint: self.fingerprint,
            input: self.input,
            binding: self.binding,
            gate_weights: self.gate_weights,
            t: self.t,
            eta: self.eta,
            count_mix: self.count_mix,
            point,
            claim,
            gkr: self.gkr,
            joint,
            original_values,
        }
    }
}

fn prepare_joint_with<'r, S: ProofProtocol, A: AirSchema<Val>, M: RowBacking<Val, R>, R>(
    config: &S,
    chips: &[&Chip<A, Val>],
    preprocessing: &[(&ChipIdentity, PrepRows<'r, Val>)],
    data: &'r crate::engine::proof::UnitMainData<S, M, ()>,
    driver: &mut ProtocolDriver<S>,
    numerics: &mut impl TerminalNumerics<Val, Challenge, R>,
    grind: impl FnOnce(&Challenger<S>) -> Result<Val, &'static str>,
) -> Result<PreparedJoint<'r, Val, Challenge, R>, &'static str>
where
    Val: QuinticExtendable,
{
    let preparation = Instant::now();
    let programs = compile_programs::<A>(chips);
    let names = chips.iter().map(|c| c.identity()).collect::<Vec<_>>();
    let heights = data
        .compressed_traces
        .iter()
        .map(|(_, m)| m.rows().height().ilog2() as usize)
        .collect::<Vec<_>>();
    let prep = preprocessing
        .iter()
        .map(|(name, rows)| ((*name).to_owned(), rows.dimensions()))
        .collect::<Vec<_>>();
    if !S::SEAL_TERMINAL_GKR {
        return Err("Seal-only terminal algebra");
    }
    let layout =
        layout::<Val, _>(&programs, &names, &heights, &prep, config.max_trace_log_height())?;
    let prep_indices =
        names.iter().map(|name| prep.iter().position(|(n, _)| n == name)).collect::<Vec<_>>();
    for ((program, index), &height) in programs.iter().zip(&prep_indices).zip(&heights) {
        if program.prep_width != 0
            && index.is_none_or(|i| {
                prep[i].1.width != program.prep_width || prep[i].1.height != 1usize << height
            })
        {
            return Err("terminal original preprocessing geometry");
        }
    }
    driver.observe_commitment(data.main_commit.clone());
    let shape = derive_active_shape_from(
        names.iter().zip(&programs).zip(&heights).map(|((n, p), &h)| (n.name(), p.main_width, h)),
    )
    .map_err(|_| "terminal active shape")?;
    driver.observe_values(
        &active_shape_transcript_words(&shape)
            .into_iter()
            .map(Val::from_canonical_u32)
            .collect::<Vec<_>>(),
    );
    seal_domain(driver);
    let lookup_nonce = driver.prove_lookup_work(grind)?.as_canonical_u32();
    let fingerprint = (driver.sample(), driver.sample());
    let known_values = programs
        .iter()
        .map(|p| {
            let mut values = Vec::new();
            p.evaluate(
                |_| Challenge::zero(),
                |k| {
                    known(
                        &data.public_values,
                        fingerprint.0,
                        fingerprint.1,
                        k,
                        Challenge::zero(),
                        Challenge::zero(),
                        Challenge::zero(),
                    )
                },
                &mut values,
            );
            values
        })
        .collect::<Vec<_>>();
    let forms = programs
        .iter()
        .zip(&known_values)
        .map(|(program, values)| {
            program
                .lookups
                .iter()
                .map(|lookup| {
                    let sign = if lookup.send { Challenge::one() } else { -Challenge::one() };
                    (
                        program.affine_with_values(&[(lookup.multiplicity, sign)], values),
                        program
                            .affine_with_values(&[(lookup.denominator, Challenge::one())], values),
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let row_sources = data
        .compressed_traces
        .iter()
        .zip(&prep_indices)
        .map(|((_, main), index)| {
            RowSources::with_main(main.rows(), index.map(|j| preprocessing[j].1))
        })
        .collect::<Vec<_>>();
    let providers = programs
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.provider.clone().map(|p| (i, p)))
        .collect::<Vec<_>>();
    if providers.len() > 1 {
        return Err("multiple terminal finite providers");
    }
    let finite_forms = programs
        .iter()
        .enumerate()
        .map(|(i, p)| {
            p.finite
                .iter()
                .map(|f| {
                    f.as_ref().map(|f| {
                        (
                            f,
                            f.values
                                .iter()
                                .map(|&n| {
                                    p.affine_with_values(&[(n, Challenge::one())], &known_values[i])
                                        .as_base::<Val>()
                                })
                                .collect::<Vec<_>>(),
                        )
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut provider_sites = providers.first().map_or_else(Vec::new, |(i, provider)| {
        let width = programs[*i].lookups.len();
        assert_eq!(provider.entries, (1usize << heights[*i]) * width);
        vec![0; width]
    });
    let source = LookupInputs {
        sites: layout
            .sites
            .iter()
            .enumerate()
            .map(|(index, site)| {
                let i = site.chip;
                let ordinal = site.ordinal;
                let finite = providers.first().and_then(|(chip, provider)| {
                    if *chip == i {
                        provider_sites[ordinal] = index;
                    }
                    let (f, inputs) = finite_forms[i][ordinal].as_ref()?;
                    provider.namespaces.contains(&f.namespace).then(|| FiniteTuple {
                        address: f.address,
                        mapping: f.mapping,
                        inputs: inputs.clone(),
                    })
                });
                SiteLeaves::new(
                    site.start,
                    1usize << site.height,
                    row_sources[i],
                    forms[i][ordinal].0.clone(),
                    &forms[i][ordinal].1,
                    finite,
                )
            })
            .collect(),
        depth: layout.depth,
        provider: provider_sites,
    };
    pcs::whir::profile::add_ms("open.terminal_prepare_ms", preparation.elapsed().as_millis());
    tracing::debug!(
        rayon_threads = current_num_threads(),
        gkr_depth = layout.depth,
        row_height = layout.height,
        "terminal native protocol"
    );
    let started = Instant::now();
    let (gkr, input) = numerics.gkr(source, driver)?;
    pcs::whir::profile::add_ms("open.terminal_gkr_ms", started.elapsed().as_millis());
    let (gate_weights, t, eta) = gate_challenges(&programs, layout.height, driver);
    let (count_mix, count_claim) =
        step_count(&programs, |i| Challenge::from_base(data.public_values[i]), driver);
    let binding = bindings(&programs, &layout, &input, |i, roots| {
        programs[i].affine_with_values(roots, &known_values[i])
    });
    drop(known_values);
    Ok(PreparedJoint {
        lookup_nonce,
        programs,
        names,
        prep,
        heights,
        layout,
        fingerprint,
        input,
        binding,
        gate_weights,
        t,
        eta,
        count_mix,
        count_claim,
        sources: row_sources,
        prep_indices,
        public: &data.public_values,
        gkr,
    })
}

fn prove_joint_with<S: ProofProtocol, A: AirSchema<Val>, M: RowBacking<Val, R>, R>(
    config: &S,
    chips: &[&Chip<A, Val>],
    preprocessing: &[(&ChipIdentity, PrepRows<'_, Val>)],
    data: &crate::engine::proof::UnitMainData<S, M, ()>,
    driver: &mut ProtocolDriver<S>,
    numerics: &mut impl TerminalNumerics<Val, Challenge, R>,
    grind: impl FnOnce(&Challenger<S>) -> Result<Val, &'static str>,
) -> Result<JointAlgebra<Challenge>, &'static str>
where
    Val: QuinticExtendable,
{
    let prepared = prepare_joint_with(config, chips, preprocessing, data, driver, numerics, grind)?;
    let started = Instant::now();
    let result = numerics.joint(prepared.numerical_input(), driver)?;
    pcs::whir::profile::add_ms("open.terminal_joint_ms", started.elapsed().as_millis());
    Ok(prepared.finish(result))
}

fn assemble_terminal<S: ProofProtocol, M>(
    data: crate::engine::proof::UnitMainData<S, M, ()>,
    terminal: TerminalProof<Challenge>,
    opening_proof: OpeningProof<S>,
) -> Proof<S> {
    Proof {
        suite_identity: Default::default(),
        terminal: Some(terminal),
        commitment: UnitCommitment { main_commit: data.main_commit },
        opening_proof,
        dimensions: Vec::new(),
        chip_ordering: data.chip_ordering,
        public_values: data.public_values,
    }
}

pub fn prove_seal_with<A, B>(
    machine: &crate::AirSet<crate::protocol::TerminalSuite, A>,
    pk: &ProvingKey<crate::protocol::TerminalSuite>,
    data: crate::engine::proof::UnitMainData<
        crate::protocol::TerminalSuite,
        crate::engine::raw::BackendTrace<B::Resident>,
        B::Data,
    >,
    workspace: Option<&crate::engine::working_set::LocalWorkspace>,
    backend: &B,
    plan_opening: impl FnOnce(
        &TerminalProof<crate::protocol::Challenge>,
        &[Dimensions],
    ) -> Result<(), &'static str>,
) -> Result<Proof<crate::protocol::TerminalSuite>, &'static str>
where
    B: crate::engine::backend::SealBackend,
    crate::protocol::Val: QuinticExtendable,
    A: AirSchema<crate::protocol::Val>,
{
    use crate::engine::backend::{opening_storage, Batch, Original};
    let config = machine.config();
    let mut driver = ProtocolDriver::seeded(config, pk);
    driver.observe_values(&data.public_values[..machine.num_pv_elts]);
    let chips = machine.shard_chips_ordered(&data.chip_ordering).collect::<Vec<_>>();
    let (data, original) = crate::engine::proof::detach_original(data);
    let prep = original_preprocessing(pk);
    let mut numerics = backend.seal_algebra(&original, workspace)?;
    let proved = prove_algebra_using(
        config,
        &chips,
        &prep,
        data,
        &mut driver,
        &mut numerics,
        workspace,
        |challenger| backend.grind_seal_lookup(challenger),
    )?;
    drop(numerics);
    let mut data = proved.data;
    let dims =
        data.compressed_traces.iter().map(|(_, m)| m.rows().dimensions()).collect::<Vec<_>>();
    let prep_dims = pk.traces.iter().map(|trace| trace.dimensions()).collect::<Vec<_>>();
    check_seal_stacked_width([prep_dims.as_slice(), dims.as_slice()])?;
    plan_opening(&proved.terminal, &dims)?;
    let storage = opening_storage(
        workspace,
        config,
        &dims,
        config.batch_commit_options(pcs::whir::PairedBatchKind::Main, data.pcs_stack_log_height),
    )?;
    let proof = backend.open_functional(
        config,
        &mut driver,
        vec![
            Batch::prepared(pk.traces.clone(), &pk.data),
            Batch {
                raw: std::mem::take(&mut data.compressed_traces)
                    .into_iter()
                    .map(|(_, m)| m)
                    .collect(),
                original: Original::Request(original),
            },
        ],
        &proved.point,
        &proved.coefficients,
        proved.target,
        storage,
    )?;
    Ok(assemble_terminal(data, proved.terminal, proof))
}

/// The final functional batching challenge follows its PoW. Charge the complete
/// physical source inventory against the same bound on both sides of the wire.
fn check_seal_stacked_width<'a>(
    batches: impl IntoIterator<Item = &'a [Dimensions]>,
) -> Result<(), &'static str> {
    if seal_stacked_width(batches)? > crate::protocol::SEAL_MAX_STACKED_WIDTH {
        return Err("Seal physical width exceeds the batching bound");
    }
    Ok(())
}

/// Physical width of the trusted Prep and Main inventories at the fixed Seal stack height.
pub fn seal_stacked_width<'a>(
    batches: impl IntoIterator<Item = &'a [Dimensions]>,
) -> Result<usize, &'static str> {
    let mut width = 0;
    for dims in batches {
        let physical = pcs::whir::StackedBatchLayout::physical_width(
            dims,
            crate::protocol::SEAL_STACK_LOG_HEIGHT,
            ::protocol::pins::SEAL_COLUMN_ALIGNMENT,
        )
        .map_err(|_| "Seal stacked layout")?;
        width = usize::checked_add(width, physical).ok_or("Seal width overflow")?;
    }
    Ok(width)
}

#[cfg(test)]
mod leaf_tests {
    use super::*;

    use gkr::LeafSource;
    use p3_matrix::{
        compressed::{CompressedMatrix, PaddingPosition, PaddingRow},
        dense::RowMajorMatrix,
        Matrix,
    };
    type F = crate::KoalaBear;
    type E = <F as crate::ir::air::QuinticExtendable>::EF;
    fn ext(n: usize) -> E {
        E::from_base_fn(|i| F::from_canonical_usize(n + 13 * i))
    }
    #[test]
    fn reused_known_values_match_independent_affine_bindings() {
        use crate::ir::{
            air::NativeAirBuilder,
            symbolic::{LookupInfo, SymbolicAirBuilder, SymbolicExpression, SymbolicVar},
        };
        let mut builder = SymbolicAirBuilder::<F>::new_empty();
        builder.with_main_width(2);
        builder.with_preprocessed_width(1);
        builder.with_public_width(2);
        builder.width_max_beta_power(2);
        let first = SymbolicExpression::Variable(SymbolicVar::IsFirstRow);
        let last = SymbolicExpression::Variable(SymbolicVar::IsLastRow);
        let denominator = builder.lookup_denominator(
            builder.public[0].clone(),
            [
                builder.main[0].clone()
                    + first.clone()
                    + builder.preprocessed[0].clone() * builder.public[1].clone(),
                builder.main[1].clone() + last.clone(),
            ],
        );
        for send in [true, false] {
            builder.precomputed_lc_output.push(denominator.clone());
            builder.lookup_infos.push(LookupInfo {
                multiplicity: builder.main[1].clone() + first.clone() - last.clone()
                    + builder.public[0].clone(),
                is_send: send,
            });
        }
        let programs = vec![crate::ir::program::compile(&builder).unwrap()];
        let chip = ChipIdentity::Hart(::protocol::chip::HartChip::Cpu);
        let layout = layout::<F, E>(
            &programs,
            &[chip.clone()],
            &[1],
            &[(chip, Dimensions { width: 1, height: 2 })],
            20,
        )
        .unwrap();
        let public = [F::from_canonical_usize(7), F::from_canonical_usize(11)];
        let fingerprint = (ext(17), ext(23));
        let values = {
            let (alpha, beta) = fingerprint;
            let mut values = Vec::new();
            programs[0].evaluate(
                |_| E::zero(),
                |k| known(&public, alpha, beta, k, E::zero(), E::zero(), E::zero()),
                &mut values,
            );
            values
        };
        let half = E::two().inverse();
        for (point, weights, zero) in [
            (vec![ext(41), ext(43)], [ext(47), ext(53)], false),
            (vec![half, ext(43)], [ext(47), E::zero()], true),
            (vec![ext(41), ext(43)], [E::zero(); 2], true),
        ] {
            let input = InputClaim { point, weights, claim: E::zero() };
            let reused = bindings(&programs, &layout, &input, |i, roots| {
                programs[i].affine_with_values(roots, &values)
            });
            let reference = bindings(&programs, &layout, &input, |i, roots| {
                let (alpha, beta) = fingerprint;
                programs[i].affine(roots, |k| {
                    known(&public, alpha, beta, k, E::zero(), E::zero(), E::zero())
                })
            });
            assert_eq!(reused[0].constant, reference[0].constant);
            assert_eq!(reused[0].terms, reference[0].terms);
            if zero {
                assert!(reused[0].constant.is_zero());
                assert!(reused[0].terms.is_empty());
            } else {
                for selector in [RowVar::First, RowVar::Last] {
                    assert!(reused[0].terms.iter().any(|&(v, c)| v == selector && !c.is_zero()));
                }
                assert!(reused[0].terms.windows(2).all(|w| w[0].0 < w[1].0));
            }
        }
    }
    #[derive(Clone)]
    struct Tape(E);
    impl SumcheckTranscript<E> for Tape {
        fn observe(&mut self, v: E) {
            self.0 = (self.0 + v + E::two()).square() + ext(19);
        }
        fn sample(&mut self) -> E {
            self.0 = self.0.cube() + ext(31);
            self.0
        }
    }
    fn address(v: &[u32]) -> Option<usize> {
        if v == [7, 9, 0, 0] {
            Some(0)
        } else if v == [7, 11, 0, 0] {
            Some(1)
        } else if v[0] == 5 {
            Some(9)
        } else {
            None
        }
    }
    #[test]
    fn resolved_source_preserves_padding_prep_selectors_and_dictionary_misses() {
        let main = CompressedMatrix::new(
            RowMajorMatrix::new([3, 1, 5, 2].map(F::from_canonical_u32).to_vec(), 2),
            PaddingRow::General([7, 1].map(F::from_canonical_u32).to_vec()),
            8,
        );
        let mut prep = CompressedMatrix::new(
            RowMajorMatrix::new([11, 13, 17].map(F::from_canonical_u32).to_vec(), 1),
            PaddingRow::General(vec![F::from_canonical_u32(9)]),
            8,
        );
        prep.padding_position = PaddingPosition::Front;
        let x = RowVar::Source(Source::Main(0));
        let m = RowVar::Source(Source::Main(1));
        let p = RowVar::Source(Source::Prep(0));
        let multiplicity = Affine {
            constant: ext(1),
            terms: vec![(m, ext(3)), (RowVar::First, ext(5)), (RowVar::Last, ext(7))],
        };
        let d0 = Affine {
            constant: ext(11),
            terms: vec![(x, ext(13)), (p, ext(17)), (RowVar::First, ext(19))],
        };
        let d1 = Affine {
            constant: ext(23),
            terms: vec![(x, ext(29)), (p, ext(31)), (RowVar::Last, ext(37))],
        };
        for form in [
            &d0,
            &d1,
            &multiplicity,
            &Affine {
                constant: ext(3),
                terms: vec![(x, ext(5)), (p, ext(7)), (RowVar::Index, ext(11))],
            },
        ] {
            rows::check_scalar_tracks(form, &main, &prep, &[ext(71), ext(73), ext(79)]);
        }
        let inputs = [x, p, RowVar::First, RowVar::Last]
            .map(|v| Affine { constant: F::zero(), terms: vec![(v, F::one())] })
            .to_vec();
        let site = |start, sign: E| {
            SiteLeaves::new(
                start,
                8,
                RowSources::new(&main, Some(PrepRows::Original((&prep).into()))),
                Affine {
                    constant: multiplicity.constant * sign,
                    terms: multiplicity.terms.iter().map(|&(v, c)| (v, c * sign)).collect(),
                },
                &d0,
                Some(FiniteTuple { address, inputs: inputs.clone(), mapping: None }),
            )
        };
        let dictionary = Arc::new(vec![
            ext(11) + ext(13) * F::from_canonical_u32(7) + ext(17) * F::from_canonical_u32(9),
            ext(11) + ext(13) * F::from_canonical_u32(7) + ext(17) * F::from_canonical_u32(11),
        ]);
        let mut source = SiteSource::new(
            LookupInputs {
                sites: vec![site(0, E::one()), site(8, -E::one())],
                depth: 5,
                provider: Vec::new(),
            },
            Some(dictionary),
        );
        assert!(source.sites[0].base_multiplicity.is_none());
        assert!(source.runs.iter().any(|r| r.start == 2 && r.len == 3 && r.constant.is_some()));
        assert!(source.runs.iter().any(|r| r.start == 5 && r.constant.is_none()));
        let literal = |index: usize| {
            if index >= 16 {
                return [E::zero(), E::one()];
            }
            let row = index % 8;
            let sign = if index < 8 { E::one() } else { -E::one() };
            let first = F::from_bool(row == 0);
            let last = F::from_bool(row == 7);
            let mv = sign * (ext(1) + ext(3) * main.get(row, 1) + ext(5) * first + ext(7) * last);
            [
                mv,
                ext(11) + ext(13) * main.get(row, 0) + ext(17) * prep.get(row, 0) + ext(19) * first,
            ]
        };
        for run in 0..source.runs.len() {
            let r = &source.runs[run];
            if let Some(v) = r.constant {
                for i in r.start..r.start + r.len {
                    assert_eq!(v, literal(i));
                }
            } else {
                let b = source.read(run, 0, r.len);
                for i in 0..r.len {
                    let v = b.get(i);
                    assert_eq!(v, literal(r.start + i));
                }
            }
        }
        let mut a = Tape(ext(43));
        let mut b = a.clone();
        let (compressed, ci) = gkr::prove_seal::<F, E>(5, &mut source, &mut a).unwrap();
        let (dense, di) = gkr::prove_literal_seal(5, literal, &mut b).unwrap();
        assert_eq!(bincode::serialize(&compressed).unwrap(), bincode::serialize(&dense).unwrap());
        assert_eq!(a.0, b.0);
        assert_eq!(ci.point, di.point);
        assert_eq!(ci.claim, di.claim);
        gkr::verify_seal(5, &compressed, &mut Tape(ext(43))).unwrap();
    }
    #[test]
    fn constant_real_zero_multiplicity_poles_reject() {
        let matrix =
            CompressedMatrix::new(RowMajorMatrix::new(vec![F::zero(); 2], 1), PaddingRow::None, 2);
        let zero = Affine { constant: E::zero(), terms: Vec::new() };
        let mut source = SiteSource::new(
            LookupInputs {
                sites: vec![SiteLeaves::new(
                    0,
                    2,
                    RowSources::new(&matrix, None),
                    zero.clone(),
                    &zero,
                    None,
                )],
                depth: 1,
                provider: Vec::new(),
            },
            None,
        );
        assert!(gkr::prove_seal::<F, E>(1, &mut source, &mut Tape(ext(43))).is_err());
    }
}
