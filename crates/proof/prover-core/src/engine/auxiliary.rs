//! Trusted source geometry and row equations for the inverse-product columns.

use std::{num::NonZeroUsize, ops::Range, sync::Arc};

use p3_field::{
    AbstractExtensionField, AbstractField, ExtensionField, Field, PackedValue, PrimeField32,
};
use p3_matrix::{
    compressed::{CompressedMatrix, PaddingRow},
    dense::RowMajorMatrix,
    Dimensions, Matrix,
};
use p3_maybe_rayon::prelude::*;
use pcs::whir::{
    mlpcs::{MlCommitOptions, MlOpeningContext, MlPCS},
    PairedBatchKind, PairedBatchLayout,
};
use serde::{Deserialize, Serialize};

use crate::{
    ir::air::{AirSchema, QuinticExtendable},
    protocol::{hash::ByteDigest, staged::ProtocolDriver, traits::ProverData, Challenge, Val},
    Chip, ProofProtocol,
};

use crate::{
    engine::{
        arithmetic::VerifierArithmetic,
        backend::{Backend, Batch as CommittedBatch, TraceBackend},
        global_rows::{Numerator, Site},
        multilinear::eq,
        raw::RowBacking,
        rows::{sum_lanes, LocalAuxiliaryInput, LocalColumns, PrepRows, RowFactors, RowSources},
        sumcheck::SumcheckTranscript,
    },
    ir::program::{Affine, Known, Program, RowVar, Source},
    schema::manifest::GlobalChallenges,
};

pub const LOCAL_FINGERPRINTS: usize = 1;
pub const GLOBAL_FINGERPRINTS: usize = 3;
pub const NATIVE_FINGERPRINTS: usize = 1;
pub const COEFFICIENTS: usize = 5;
const DENOMINATOR_BUDGET: usize = 4;
const INVERSION_TILE_ROWS: usize = 256;
pub const ROUND_VALUES: usize = DENOMINATOR_BUDGET + 3;
pub const AUXILIARY_DOMAIN: u32 = 0x415558;
pub const LOCAL_DOMAIN: u32 = 0x4c4158;

/// Physical members and Input groups use disjoint identities for their private keys.
pub fn member_lookup_shifts<E: AbstractField + Copy>(
    challenges: &GlobalChallenges<E>,
    profile: crate::schema::manifest::profile::Profile,
    ordinal: E,
    group: Option<E>,
) -> [E; GLOBAL_FINGERPRINTS] {
    use crate::schema::manifest::profile::LOGICAL_COUNT;
    let identity = if let Some(group) = group {
        E::from_canonical_usize((1 << 16) * LOGICAL_COUNT) + group + E::one()
    } else {
        ordinal * E::from_canonical_usize(LOGICAL_COUNT)
            + E::from_canonical_u8(profile as u8)
            + E::one()
    };
    challenges.fingerprints.map(|(_, beta)| beta * identity)
}

/// Occurrences retain their original order and include real zero-weight rows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    pub sites: Range<usize>,
    pub fingerprints: Range<usize>,
    pub denominator_degree: usize,
    pub numerator_degree: usize,
}

impl Batch {
    pub fn inner_row_degree(&self) -> usize {
        // The unsigned population has degree at most that of its numerator.
        self.denominator_degree.max(self.numerator_degree) + 1
    }

    pub fn row_degree(&self) -> usize {
        // D * I - 1 carries EQ, while N * I is unweighted.
        (self.denominator_degree + 2).max(self.numerator_degree + 1)
    }

    pub fn mixed_fraction<E: AbstractField + Copy>(
        &self,
        weights: &[E],
        mut fraction: impl FnMut(usize, usize) -> Fraction<E>,
    ) -> Fraction<E> {
        self.fingerprints
            .clone()
            .map(|f| {
                let mut part = Fraction::batch(self.sites.clone(), |site| fraction(f, site));
                part.numerator *= weights[f];
                part
            })
            .reduce(Fraction::merge)
            .unwrap()
    }

    fn by_fingerprint<E: AbstractField + Copy>(
        &self,
        mut fraction: impl FnMut(usize, usize) -> Fraction<E>,
    ) -> (E, [E; GLOBAL_FINGERPRINTS]) {
        let mut numerators = [E::zero(); GLOBAL_FINGERPRINTS];
        let first = self.fingerprints.start;
        let part = Fraction::batch(self.sites.clone(), |site| fraction(first, site));
        let mut denominator = part.denominator;
        numerators[first] = part.numerator;
        for f in first + 1..self.fingerprints.end {
            let part = Fraction::batch(self.sites.clone(), |site| fraction(f, site));
            for prior in &mut numerators[first..f] {
                *prior *= part.denominator;
            }
            numerators[f] = part.numerator * denominator;
            denominator *= part.denominator;
        }
        (denominator, numerators)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceLayout {
    pub member: usize,
    pub rank: usize,
    pub log_height: usize,
    fingerprints: NonZeroUsize,
    pub batches: Vec<Batch>,
}

impl SourceLayout {
    pub fn local<E: VerifierArithmetic>(
        member: usize,
        rank: usize,
        log_height: usize,
        program: &Program<E>,
    ) -> Option<Self> {
        Self::new(
            member,
            rank,
            log_height,
            LOCAL_FINGERPRINTS,
            0,
            program.lookups.iter().map(|site| {
                // Program compilation certifies affine d and m. Even a constant
                // denominator consumes one of the four local occurrence slots.
                (1, program.info[site.multiplicity].row_degree)
            }),
        )
    }

    pub fn native<E: VerifierArithmetic>(
        rank: usize,
        height: usize,
        program: &Program<E>,
        typed: &[Site<E>],
    ) -> Option<Self> {
        let unique = program
            .lookups
            .iter()
            .map(|site| site.denominator)
            .collect::<std::collections::HashSet<_>>()
            .len();
        Self::new(
            0,
            rank,
            height,
            NATIVE_FINGERPRINTS,
            0,
            std::iter::repeat_n((1, 1), unique)
                .chain(typed.iter().map(|site| NativeNumerator::from_typed(site).degrees())),
        )
    }

    fn new(
        member: usize,
        rank: usize,
        log_height: usize,
        fingerprints: usize,
        first_site: usize,
        degrees: impl IntoIterator<Item = (usize, usize)>,
    ) -> Option<Self> {
        let mut batches = Vec::new();
        let mut batch = Batch {
            sites: first_site..first_site,
            fingerprints: 0..0,
            denominator_degree: 0,
            numerator_degree: 0,
        };
        for (i, (denominator, numerator)) in (first_site..).zip(degrees) {
            assert!(denominator <= DENOMINATOR_BUDGET);
            if batch.denominator_degree + denominator > DENOMINATOR_BUDGET {
                batches.push(batch);
                batch = Batch {
                    sites: i..i,
                    fingerprints: 0..0,
                    denominator_degree: 0,
                    numerator_degree: 0,
                };
            }
            let with_new_denominator =
                if batch.sites.is_empty() { 0 } else { batch.numerator_degree + denominator };
            batch.numerator_degree = with_new_denominator.max(batch.denominator_degree + numerator);
            batch.denominator_degree += denominator;
            batch.sites.end = i + 1;
        }
        if batch.sites.is_empty() {
            return None;
        }
        batches.push(batch);
        let mut columns = Vec::new();
        for f in 0..fingerprints {
            for batch in &batches {
                let count = DENOMINATOR_BUDGET / batch.denominator_degree;
                if f % count != 0 {
                    continue;
                }
                let end = (f + count).min(fingerprints);
                let extra = (end - f - 1) * batch.denominator_degree;
                columns.push(Batch {
                    sites: batch.sites.clone(),
                    fingerprints: f..end,
                    denominator_degree: batch.denominator_degree + extra,
                    numerator_degree: batch.numerator_degree + extra,
                });
            }
        }
        Some(Self {
            member,
            rank,
            log_height,
            fingerprints: NonZeroUsize::new(fingerprints).unwrap(),
            batches: columns,
        })
    }

    pub fn fingerprints(&self) -> usize {
        self.fingerprints.get()
    }

    pub fn width(&self) -> usize {
        self.batches.len()
    }

    pub fn dimensions(&self) -> Dimensions {
        Dimensions { width: COEFFICIENTS * self.width(), height: 1 << self.log_height }
    }

    pub fn sites(&self) -> Range<usize> {
        self.batches.first().unwrap().sites.start
            ..self.batches.iter().map(|b| b.sites.end).max().unwrap()
    }
}

/// One member's complete row scope. Zero-lookup programs contribute to its
/// height and gate degree but do not create an auxiliary source.
pub struct LocalLayout {
    pub height: usize,
    pub degree: usize,
    pub sources: Vec<SourceLayout>,
}

impl LocalLayout {
    pub fn new<F: PrimeField32, E: VerifierArithmetic>(
        member: usize,
        programs: &[Program<E>],
        heights: &[usize],
        role_limit: usize,
    ) -> Result<Self, &'static str> {
        if programs.is_empty()
            || programs.len() != heights.len()
            || heights.iter().any(|&h| h > role_limit)
        {
            return Err("auxiliary local source geometry");
        }
        let mut budget = crate::LookupBudget::default();
        let mut degree = 1;
        let mut sources = Vec::new();
        for (rank, (program, &height)) in programs.iter().zip(heights).enumerate() {
            if program.fingerprint_degree() > ::protocol::interaction::NATIVE_LOOKUP_DEGREE_LIMIT {
                return Err("ordinary lookup beta degree exceeds protocol bound");
            }
            budget.add::<F>(program.lookups.len(), height)?;
            degree = degree.max(program.gate_degree() + 1);
            if let Some(source) = SourceLayout::local(member, rank, height, program) {
                degree = degree.max(source.batches.iter().map(Batch::row_degree).max().unwrap());
                sources.push(source);
            }
        }
        Ok(Self { height: heights.iter().copied().max().unwrap(), degree, sources })
    }
}

/// Late sites arrive in typed original-source order. Activation retains the
/// original source coordinate independently of the sampled tuple coefficients.
pub fn late_layout<E: AbstractField + Copy>(
    sites: &[Site<E>],
    dimensions: &[(usize, usize)],
) -> Result<Vec<SourceLayout>, &'static str> {
    let mut start = 0;
    let mut layout = Vec::new();
    let mut padded_sites = 0;
    for (rank, &(height, width)) in dimensions.iter().enumerate() {
        if height > 23 {
            return Err("late auxiliary source height");
        }
        let owned = sites[start..]
            .iter()
            .take_while(|site| {
                site.activation
                    .first()
                    .and_then(|a| a.terms.first())
                    .is_some_and(|(c, _)| c.source == rank)
            })
            .count();
        let selected = &sites[start..start + owned];
        padded_sites += owned << height;
        if padded_sites > 1 << 28 {
            return Err("late auxiliary padded site budget");
        }
        if selected.iter().any(|site| {
            site.height != height
                || !(1..=2).contains(&site.activation.len())
                || (matches!(site.numerator, Numerator::Pair { .. }) && site.activation.len() != 1)
                || site
                    .forms()
                    .iter()
                    .flat_map(|form| &form.terms)
                    .any(|(c, _)| c.source != rank || c.column >= width)
        }) {
            return Err("late auxiliary source coordinates");
        }
        if let Some(source) = SourceLayout::new(
            0,
            rank,
            height,
            GLOBAL_FINGERPRINTS,
            start,
            selected.iter().map(|site| {
                let activation = site.activation.len();
                match site.numerator {
                    Numerator::Pair { .. } => (activation + 2, activation + 1),
                    Numerator::Active { .. } => (activation + 1, activation),
                }
            }),
        ) {
            layout.push(source);
        }
        start += owned;
    }
    if start != sites.len() {
        return Err("late auxiliary site order");
    }
    Ok(layout)
}

pub fn bind_local_roots<S>(
    driver: &mut ProtocolDriver<S>,
    root: Option<ByteDigest>,
    sources: &[&SourceLayout],
) where
    S: ProofProtocol,
    S::Pcs: MlPCS<Commitment = ByteDigest>,
{
    let f = Val::from_canonical_usize;
    driver.observe_values(&[f(AUXILIARY_DOMAIN as usize), f(sources.len())]);
    if let Some(root) = root {
        driver.observe_commitment(root);
    }
    for source in sources {
        driver.observe_values(&[
            f(source.member),
            f(source.rank),
            f(source.log_height),
            f(source.width()),
        ]);
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalProof {
    pub lookup_nonce: Val,
    pub log_heights: Vec<usize>,
    pub joint: crate::engine::rows::JointProof<Challenge>,
    pub inverses: Vec<Vec<Challenge>>,
}

impl LocalProof {
    pub fn owned_bytes(&self) -> usize {
        use pcs::whir::whir_types::vector_owned_bytes as bytes;
        bytes(&self.log_heights, |_| 0)
            + bytes(&self.joint.rounds, |r| bytes(r, |_| 0))
            + bytes(&self.inverses, |r| bytes(r, |_| 0))
    }
}

pub(crate) fn bind_originals<S>(
    driver: &mut ProtocolDriver<S>,
    root: ByteDigest,
    names: &[String],
    heights: &[usize],
    programs: &[Program<Challenge>],
) -> Result<(), &'static str>
where
    S: ProofProtocol,
    S::Pcs: MlPCS<Commitment = ByteDigest>,
{
    use crate::ir::air::{active_shape_transcript_words, derive_active_shape};
    let shape = derive_active_shape(
        names
            .iter()
            .zip(programs)
            .zip(heights)
            .map(|((name, p), &h)| (name.clone(), p.main_width, h)),
    )
    .map_err(|_| "auxiliary active shape")?;
    driver.observe_commitment(root);
    driver.observe_values(
        &active_shape_transcript_words(&shape)
            .into_iter()
            .map(Val::from_canonical_u32)
            .collect::<Vec<_>>(),
    );
    driver.observe_values(&[Val::from_canonical_u32(LOCAL_DOMAIN)]);
    Ok(())
}

pub(crate) fn local_mix(
    programs: &[Program<Challenge>],
    layout: &LocalLayout,
    public: &[Val],
    tape: &mut impl SumcheckTranscript<Challenge>,
) -> (RowMix<Challenge>, Challenge, Challenge) {
    let mix = RowMix::sample(
        programs.iter().map(|p| p.gates.len()),
        &layout.sources,
        LOCAL_FINGERPRINTS,
        layout.height,
        tape,
    );
    let (count_mix, count_claim) = crate::engine::row_protocol::step_count(
        programs,
        |i| Challenge::from_base(public[i]),
        tape,
    );
    (mix, count_mix, count_claim)
}

pub(crate) struct PreparedLocal<'a, B: TraceBackend> {
    pub programs: Vec<Program<Challenge>>,
    pub heights: Vec<usize>,
    pub layout: LocalLayout,
    pub rows: Vec<RowSources<'a, Val, B::Resident>>,
    pub public: &'a [Val],
    pub placements: Vec<Option<&'a crate::schema::virtual_prep::FamilyPlacement>>,
    pub fingerprints: [(Challenge, Challenge); LOCAL_FINGERPRINTS],
    lookup_nonce: Val,
}

impl<'a, B: TraceBackend> PreparedLocal<'a, B> {
    pub fn new<S, A, M>(
        member: usize,
        chips: &[&Chip<A, Val>],
        prep: &[(&str, PrepRows<'a, Val>)],
        data: &'a crate::engine::proof::UnitMainData<S, M, ()>,
        driver: &mut ProtocolDriver<S>,
        placements: Vec<Option<&'a crate::schema::virtual_prep::FamilyPlacement>>,
        backend: &B,
    ) -> Result<Self, &'static str>
    where
        S: ProofProtocol,
        S::Pcs: MlPCS<Commitment = ByteDigest>,
        A: AirSchema<Val>,
        M: RowBacking<Val, B::Resident>,
        B: Backend<S>,
        Val: QuinticExtendable,
    {
        let programs = crate::engine::row_protocol::compile_programs::<A>(chips);
        let mut heights = Vec::new();
        let mut rows = Vec::new();
        let mut names = Vec::new();
        if chips.len() != data.compressed_traces.len() {
            return Err("auxiliary local chip inventory");
        }
        for (rank, ((name, main), (chip, program))) in
            data.compressed_traces.iter().zip(chips.iter().zip(&programs)).enumerate()
        {
            let dims = main.rows().dimensions();
            let h = dims.height.ilog2() as usize;
            if *name != chip.identity()
                || dims.width != program.main_width
                || !dims.height.is_power_of_two()
                || h > chip.air.max_trace_log_height()
            {
                return Err("auxiliary original geometry");
            }
            let index = if program.prep_width == 0 {
                None
            } else {
                let index = prep
                    .iter()
                    .position(|(key, _)| *key == name.name().as_ref())
                    .ok_or("auxiliary Prep source")?;
                let d = prep[index].1.dimensions();
                if d.width != program.prep_width || d.height != dims.height {
                    return Err("auxiliary Prep geometry");
                }
                Some(index)
            };
            rows.push(
                RowSources::with_main(main.rows(), index.map(|i| prep[i].1))
                    .with_placement(placements.get(rank).copied().flatten()),
            );
            names.push(name.name().into_owned());
            heights.push(h);
        }
        let layout = LocalLayout::new::<Val, _>(
            member,
            &programs,
            &heights,
            S::compact_source_log_height(),
        )?;
        bind_originals(driver, data.main_commit, &names, &heights, &programs)?;
        let lookup_nonce = driver.prove_lookup_work(|challenger| {
            backend.grind_lookup(challenger, crate::schema::range::LOCAL_LOOKUP_POW_BITS)
        })?;
        let fingerprints = [(driver.sample(), driver.sample())];
        Ok(Self {
            programs,
            heights,
            layout,
            rows,
            public: &data.public_values,
            placements,
            fingerprints,
            lookup_nonce,
        })
    }
}

pub(crate) struct ProvedLocal {
    pub proof: LocalProof,
    pub point: Vec<Challenge>,
    pub main: Vec<Vec<Challenge>>,
    pub prep: Vec<Vec<Challenge>>,
}

pub(crate) struct LocalReplay {
    pub programs: Vec<Program<Challenge>>,
    pub layout: LocalLayout,
    pub fingerprints: [(Challenge, Challenge); LOCAL_FINGERPRINTS],
}

impl LocalReplay {
    pub fn new<S, A>(
        member: usize,
        chips: &[&Chip<A, Val>],
        names: &[String],
        proof: &LocalProof,
        root: ByteDigest,
        tape: &mut ProtocolDriver<S>,
    ) -> Result<Self, &'static str>
    where
        S: ProofProtocol,
        S::Pcs: MlPCS<Commitment = ByteDigest>,
        A: AirSchema<Val>,
        Val: QuinticExtendable,
    {
        if chips.iter().map(|c| c.name()).ne(names.iter().cloned())
            || chips.len() != proof.log_heights.len()
            || chips.iter().zip(&proof.log_heights).any(|(c, &h)| h > c.air.max_trace_log_height())
        {
            return Err("auxiliary local AIR inventory");
        }
        let programs = crate::engine::row_protocol::compile_programs::<A>(chips);
        let layout = LocalLayout::new::<Val, _>(
            member,
            &programs,
            &proof.log_heights,
            S::compact_source_log_height(),
        )?;
        bind_originals(tape, root, names, &proof.log_heights, &programs)?;
        tape.check_lookup_work(proof.lookup_nonce)?;
        let fingerprints = [(tape.sample(), tape.sample())];
        if proof.inverses.len() != layout.sources.len()
            || proof.inverses.iter().zip(&layout.sources).any(|(v, s)| v.len() != s.width())
        {
            return Err("auxiliary local claim inventory");
        }
        Ok(Self { programs, layout, fingerprints })
    }
}

pub(crate) type CheckedRows = (Vec<Challenge>, Challenge, RowMix<Challenge>, Challenge);

pub(crate) fn replay_local_group<S>(
    members: &[(&LocalReplay, &LocalProof, &[Val])],
    root: Option<ByteDigest>,
    tape: &mut ProtocolDriver<S>,
) -> Result<Vec<CheckedRows>, &'static str>
where
    S: ProofProtocol,
    S::Pcs: MlPCS<Commitment = ByteDigest>,
{
    let sources = members.iter().flat_map(|(m, _, _)| &m.layout.sources).collect::<Vec<_>>();
    if sources.is_empty() != root.is_none() {
        return Err("auxiliary local root inventory");
    }
    bind_local_roots(tape, root, &sources);
    let mixes = members
        .iter()
        .map(|(m, _, public)| local_mix(&m.programs, &m.layout, public, tape))
        .collect::<Vec<_>>();
    let inputs = members
        .iter()
        .zip(&mixes)
        .map(|((m, p, _), (_, _, initial))| (m.layout.height, m.layout.degree, *initial, &p.joint))
        .collect::<Vec<_>>();
    Ok(crate::engine::rows::verify_auxiliary_many(&inputs, tape)?
        .into_iter()
        .zip(mixes)
        .map(|((point, target), (mix, count, _))| (point, target, mix, count))
        .collect())
}

pub(crate) fn prove_local_group<'a, S, B>(
    suite: &S,
    backend: &B,
    members: &[PreparedLocal<'_, B>],
    tape: &mut ProtocolDriver<S>,
    workspace: Option<&crate::engine::working_set::LocalWorkspace>,
) -> Result<(Vec<ProvedLocal>, Option<(ByteDigest, CommittedBatch<'a, S, B>)>), &'static str>
where
    S: ProofProtocol,
    S::Pcs: MlPCS<Commitment = ByteDigest>,
    B: Backend<S>,
{
    backend.with_auxiliary_phase(workspace, None, |backend| {
        let columns = members
            .iter()
            .map(|member| {
                let forms = member
                    .layout
                    .sources
                    .iter()
                    .map(|source| {
                        local_forms(
                            &member.programs[source.rank],
                            source.fingerprints(),
                            |fingerprint, k| {
                                let (alpha, beta) = member.fingerprints[fingerprint];
                                crate::engine::row_protocol::known(
                                    member.public,
                                    alpha,
                                    beta,
                                    k,
                                    Challenge::zero(),
                                    Challenge::zero(),
                                    Challenge::zero(),
                                )
                            },
                        )
                    })
                    .collect::<Vec<_>>();
                let writes = member
                    .layout
                    .sources
                    .iter()
                    .zip(&forms)
                    .map(|(source, forms)| (source, forms.as_slice(), member.rows[source.rank]))
                    .collect::<Vec<_>>();
                let geometry = (members.len() == 1)
                    .then_some((member.rows.as_slice(), member.programs.as_slice()));
                let witnesses = backend.write_local_auxiliary_batch(&writes, geometry)?;
                Ok::<_, &'static str>(
                    forms
                        .into_iter()
                        .zip(witnesses)
                        .map(|(forms, witness)| LocalColumns {
                            factors: RowFactors::Ordinary(forms),
                            witness,
                        })
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ordered = columns.iter().flatten().map(|c| &c.witness).collect::<Vec<_>>();
        let commit = if ordered.is_empty() {
            None
        } else {
            Some(backend.commit_auxiliary(suite, &ordered, None)?)
        };
        let layouts = members.iter().flat_map(|m| &m.layout.sources).collect::<Vec<_>>();
        bind_local_roots(tape, commit.as_ref().map(|c| c.0), &layouts);
        let mixes = members
            .iter()
            .map(|m| local_mix(&m.programs, &m.layout, m.public, tape))
            .collect::<Vec<_>>();
        let mut inputs = members
            .iter()
            .zip(&columns)
            .zip(&mixes)
            .map(|((member, lookup), (mix, count_mix, count_claim))| LocalAuxiliaryInput {
                layout: &member.layout,
                programs: &member.programs,
                sources: &member.rows,
                lookup,
                mix,
                public: crate::engine::rows::PublicRows::Shared(member.public),
                beta: member.fingerprints[0].1,
                count_mix: *count_mix,
                count_claim: *count_claim,
                placed: !member.placements.is_empty(),
                site_weights: None,
                linear: None,
                linear_spec: None,
            })
            .collect::<Vec<_>>();
        let outputs = backend.prove_local_auxiliary(&mut inputs, tape)?;
        let proofs = members
            .iter()
            .zip(outputs)
            .map(|(m, output)| {
                let prep = match output.prep {
                    Some(prep) => prep,
                    None => {
                        let mut prep = Vec::with_capacity(m.rows.len());
                        for ((p, &h), &rows) in m.programs.iter().zip(&m.heights).zip(&m.rows) {
                            prep.push(backend.evaluate_rows(
                                rows,
                                p.prep_width,
                                true,
                                &output.point[..h],
                            )?);
                        }
                        prep
                    }
                };
                let main = match output.main {
                    Some(main) => main,
                    None => {
                        let mut main = Vec::with_capacity(m.rows.len());
                        for ((p, &h), &rows) in m.programs.iter().zip(&m.heights).zip(&m.rows) {
                            main.push(backend.evaluate_rows(
                                rows,
                                p.main_width,
                                false,
                                &output.point[..h],
                            )?);
                        }
                        main
                    }
                };
                let proof = LocalProof {
                    lookup_nonce: m.lookup_nonce,
                    log_heights: m.heights.clone(),
                    joint: output.proof,
                    inverses: output.inverses,
                };
                Ok(ProvedLocal { proof, point: output.point, main, prep })
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        Ok((proofs, commit.map(|(root, batch)| (root, batch.rebind()))))
    })
}

pub fn append_compact<S: ProofProtocol>(
    context: &mut MlOpeningContext,
    sources: &[SourceLayout],
    native_strides: bool,
) -> Result<(), &'static str> {
    let MlOpeningContext { layouts, active_sources } = context;
    let geometry = layouts.first().map_or_else(S::compact_geometry, PairedBatchLayout::geometry);
    if layouts
        .iter()
        .any(|layout| layout.kind() == PairedBatchKind::P || layout.geometry() != geometry)
        || sources.iter().any(|source| source.log_height > geometry.source_log_height())
        || sources
            .windows(2)
            .any(|pair| (pair[0].member, pair[0].rank) >= (pair[1].member, pair[1].rank))
    {
        return Err("auxiliary Compact source directory");
    }
    if sources.is_empty() {
        return Ok(());
    }
    let dimensions = sources
        .iter()
        .map(SourceLayout::dimensions)
        .map(|dims| {
            if native_strides {
                crate::engine::hart_rows::stride_dimensions(dims, 5, geometry)
            } else {
                dims
            }
        })
        .collect::<Vec<_>>();
    let auxiliary = PairedBatchLayout::with_geometry(PairedBatchKind::P, &dimensions, geometry)
        .map_err(|_| "auxiliary Compact layout")?;
    let blocks = layouts
        .iter()
        .chain(std::iter::once(&auxiliary))
        .flat_map(|layout| layout.pools())
        .map(|pool| pool.blocks)
        .sum();
    crate::protocol::check_compact_batching_bound(blocks)?;
    layouts.push(auxiliary);
    active_sources.push((0..sources.len()).collect());
    Ok(())
}

pub(crate) fn commit_cpu<S>(
    suite: &S,
    traces: &[Arc<CompressedMatrix<Val>>],
    options: MlCommitOptions,
) -> (ByteDigest, ProverData<S>)
where
    S: ProofProtocol,
    S::Pcs: MlPCS<Commitment = ByteDigest>,
{
    suite.pcs().commit_with_options(traces.iter().map(AsRef::as_ref).collect(), options)
}

/// Values for the final slot of a co-opening or the sole slot of an Aux-only
/// opening. Source identity and claim cardinality come from the trusted layout.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Claims {
    pub root: ByteDigest,
    pub values: Vec<Vec<Challenge>>,
}

impl Claims {
    pub fn owned_bytes(&self) -> usize {
        use pcs::whir::whir_types::vector_owned_bytes as bytes;
        bytes(&self.values, |row| bytes(row, |_| 0))
    }
}

/// A rational term (N / D) represented without division. Combining an empty
/// term gives the identity (0, 1), which never substitutes for a real row.
#[derive(Clone, Copy)]
pub struct Fraction<E> {
    pub numerator: E,
    pub denominator: E,
}

impl<E: AbstractField + Copy> Fraction<E> {
    pub fn merge(self, right: Self) -> Self {
        Self {
            numerator: self.numerator * right.denominator + right.numerator * self.denominator,
            denominator: self.denominator * right.denominator,
        }
    }

    pub fn batch(sites: Range<usize>, mut term: impl FnMut(usize) -> Self) -> Self {
        sites.map(&mut term).reduce(Self::merge).expect("trusted nonempty lookup batch")
    }

    pub fn inverse_residual(self, inverse: E) -> E {
        self.denominator * inverse - E::one()
    }

    pub fn contribution(self, inverse: E) -> E {
        self.numerator * inverse
    }
}

#[derive(Clone, Copy)]
pub enum NativeNumerator {
    Affine,
    Active { negative: bool, activation: usize },
    Pair,
}

impl NativeNumerator {
    fn from_typed<E: AbstractField + Copy>(site: &Site<E>) -> Self {
        let activation = site.activation.len();
        match site.numerator {
            Numerator::Active { negative } => Self::Active { negative, activation },
            Numerator::Pair { .. } => Self::Pair,
        }
    }

    fn degrees(self) -> (usize, usize) {
        match self {
            Self::Affine => (1, 1),
            Self::Active { activation, .. } => (activation + 1, activation),
            Self::Pair => (3, 2),
        }
    }

    pub fn fraction<E: AbstractField + Copy>(self, f: usize, values: &[E]) -> Fraction<E> {
        self.fraction_with(f, |i| values[i])
    }

    fn fraction_with<E: AbstractField + Copy>(
        self,
        f: usize,
        value: impl Fn(usize) -> E,
    ) -> Fraction<E> {
        let (activation, negative) = match self {
            Self::Affine => return Fraction { numerator: value(0), denominator: value(f + 1) },
            Self::Pair => {
                let active = value(0);
                let left = value(1 + f);
                let right = value(1 + GLOBAL_FINGERPRINTS + f);
                return Fraction {
                    numerator: active * (right - left),
                    denominator: E::one() + active * (left * right - E::one()),
                };
            }
            Self::Active { activation, negative } => (activation, negative),
        };
        let active = (0..activation).map(&value).product::<E>();
        let denominator = value(activation + f);
        Fraction {
            numerator: if negative { -active } else { active },
            denominator: E::one() + active * (denominator - E::one()),
        }
    }

    pub fn unsigned<E: AbstractField + Copy>(self, values: &[E]) -> E {
        match self {
            Self::Affine => E::zero(),
            Self::Active { activation, .. } => values[..activation].iter().copied().product(),
            Self::Pair => values[0],
        }
    }
}

pub struct NativeOccurrence {
    pub factors: Range<usize>,
    pub numerator: NativeNumerator,
    pub counted: Option<(usize, u64)>,
}

/// Trusted affine factors and inverse columns for one physical Main source.
/// Site indices here are dense within the source. Integer accounts retain
/// their original semantic site indices across the entire shard.
pub struct NativeSource<E> {
    pub layout: SourceLayout,
    pub forms: Vec<Affine<E>>,
    pub sites: Vec<NativeOccurrence>,
}

impl<E: VerifierArithmetic> NativeSource<E> {
    pub fn new<'a>(
        rank: usize,
        height: usize,
        program: &Program<E>,
        known: impl Fn(usize, Known) -> E,
        member_shifts: &[E; GLOBAL_FINGERPRINTS],
        byte_shifts: &[E; GLOBAL_FINGERPRINTS],
        typed: impl IntoIterator<Item = (usize, &'a Site<E>)>,
    ) -> Option<Self>
    where
        E: 'a,
    {
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        enum Scope {
            Member,
            Request,
            Byte,
        }
        let mut groups = Vec::<(usize, Scope, Vec<(usize, E)>)>::new();
        let mut by_denominator = std::collections::HashMap::new();
        for lookup in &program.lookups {
            let scope = if lookup.request_byte {
                Scope::Byte
            } else if lookup.request {
                Scope::Request
            } else {
                Scope::Member
            };
            let index = *by_denominator.entry((lookup.denominator, scope)).or_insert_with(|| {
                let index = groups.len();
                groups.push((lookup.denominator, scope, Vec::new()));
                index
            });
            let sign = if lookup.send { E::one() } else { -E::one() };
            groups[index].2.push((lookup.multiplicity, sign));
        }
        let values = (0..NATIVE_FINGERPRINTS)
            .filter(|_| !groups.is_empty())
            .map(|fingerprint| {
                let mut values = Vec::new();
                program.evaluate(|_| E::zero(), |k| known(fingerprint, k), &mut values);
                values
            })
            .collect::<Vec<_>>();
        let mut forms = Vec::new();
        let mut sites = Vec::new();
        for (denominator, scope, numerators) in groups {
            let start = forms.len();
            forms.push(program.affine_with_values(&numerators, &values[0]));
            forms.extend(values.iter().enumerate().map(|(fingerprint, values)| {
                let mut form = program.affine_with_values(&[(denominator, E::one())], values);
                match scope {
                    Scope::Member => form.constant += member_shifts[fingerprint],
                    Scope::Byte => form.constant += byte_shifts[fingerprint],
                    Scope::Request => (),
                }
                form
            }));
            sites.push(NativeOccurrence {
                factors: start..forms.len(),
                numerator: NativeNumerator::Affine,
                counted: None,
            });
        }
        for (index, site) in typed {
            let start = forms.len();
            forms.extend(site.forms().into_iter().map(|form| {
                Affine {
                    constant: form.constant,
                    terms: form
                        .terms
                        .iter()
                        .map(|&(c, w)| (RowVar::Source(Source::Main(c.column)), w))
                        .collect(),
                }
            }));
            let numerator = NativeNumerator::from_typed(site);
            let counted = (site.account().is_some() || site.tally()).then_some((index, 1));
            sites.push(NativeOccurrence { factors: start..forms.len(), numerator, counted });
        }
        let layout = SourceLayout::new(
            0,
            rank,
            height,
            NATIVE_FINGERPRINTS,
            0,
            sites.iter().map(|site| site.numerator.degrees()),
        )?;
        Some(Self { layout, forms, sites })
    }

    pub fn fraction<V: AbstractField + Copy>(
        &self,
        fingerprint: usize,
        site: usize,
        values: &[V],
    ) -> Fraction<V> {
        let site = &self.sites[site];
        site.numerator.fraction(fingerprint, &values[site.factors.clone()])
    }

    pub fn endpoint(
        &self,
        variables: impl Fn(RowVar) -> E,
        inverse_weights: &[E],
        sum_weights: &[E],
        inverses: &[E],
        count_weight: impl Fn(usize) -> E,
    ) -> (E, E, E) {
        let values = self.forms.iter().map(|form| form.evaluate(&variables)).collect::<Vec<_>>();
        let (residual, sum) =
            row_terms(&self.layout, inverse_weights, sum_weights, inverses, |f, i| {
                self.fraction(f, i, &values)
            });
        let count = self
            .sites
            .iter()
            .filter_map(|site| {
                site.counted.map(|(index, _)| {
                    count_weight(index) * site.numerator.unsigned(&values[site.factors.clone()])
                })
            })
            .sum();
        (residual, sum, count)
    }
}

pub fn local_fraction<E: AbstractField + Copy>(
    lookup: &crate::ir::program::Lookup,
    mut value: impl FnMut(usize) -> E,
) -> Fraction<E> {
    let multiplicity = value(lookup.multiplicity);
    Fraction {
        numerator: if lookup.send { multiplicity } else { -multiplicity },
        denominator: value(lookup.denominator),
    }
}

/// One signed multiplicity and one denominator per fingerprint for each local occurrence.
pub fn local_forms<E: VerifierArithmetic>(
    program: &Program<E>,
    fingerprints: usize,
    known: impl Fn(usize, Known) -> E,
) -> Vec<Affine<E>> {
    let values = (0..fingerprints)
        .map(|fingerprint| {
            let mut values = Vec::new();
            program.evaluate(|_| E::zero(), |k| known(fingerprint, k), &mut values);
            values
        })
        .collect::<Vec<_>>();
    let mut forms = Vec::with_capacity(program.lookups.len() * (fingerprints + 1));
    for lookup in &program.lookups {
        let sign = if lookup.send { E::one() } else { -E::one() };
        forms.push(program.affine_with_values(&[(lookup.multiplicity, sign)], &values[0]));
        forms.extend(
            values.iter().map(|values| {
                program.affine_with_values(&[(lookup.denominator, E::one())], values)
            }),
        );
    }
    forms
}

pub fn local_term<E: AbstractField + Copy>(
    site: usize,
    fingerprint: usize,
    mut factor: impl FnMut(usize, usize) -> E,
) -> Fraction<E> {
    Fraction { numerator: factor(site, 0), denominator: factor(site, fingerprint + 1) }
}

/// Evaluate the original DAG at the certified row point. Each output column
/// pairs with one authenticated logical Aux opening in source-column order.
pub fn local_endpoint<E: VerifierArithmetic>(
    program: &Program<E>,
    gate_weights: &[E],
    count_weight: E,
    auxiliary: Option<(&SourceLayout, &[E], &[E], &[E])>,
    source: impl Fn(Source) -> E,
    known: impl Fn(usize, Known) -> E,
) -> (E, E) {
    let mut values = Vec::new();
    program.evaluate(&source, |k| known(0, k), &mut values);
    let gate = program.gates.iter().zip(gate_weights).map(|(&g, &w)| values[g] * w).sum::<E>();
    let count = program.step_count.as_ref().map_or(E::zero(), |(_, columns)| {
        count_weight * columns.iter().map(|&c| source(Source::Main(c))).sum::<E>()
    });
    let Some((layout, inverses, inverse_weights, sum_weights)) = auxiliary else {
        return (gate, count);
    };
    let mut evaluations = Vec::with_capacity(layout.fingerprints());
    evaluations.push(values);
    for fingerprint in 1..layout.fingerprints() {
        let mut values = Vec::new();
        program.evaluate(&source, |k| known(fingerprint, k), &mut values);
        evaluations.push(values);
    }
    let (residual, total) =
        row_terms(layout, inverse_weights, sum_weights, inverses, |fingerprint, site| {
            local_fraction(&program.lookups[site], |j| evaluations[fingerprint][j])
        });
    (gate + residual, count + total)
}

pub struct MemberEndpoint<'a> {
    pub layout: &'a LocalLayout,
    pub programs: &'a [Program<Challenge>],
    pub heights: &'a [usize],
    pub placements: &'a [Option<&'a crate::schema::virtual_prep::FamilyPlacement>],
    pub prep: &'a [&'a [Challenge]],
    pub main: &'a [Vec<Challenge>],
    pub auxiliary: &'a [Vec<Challenge>],
    pub public: &'a [Val],
    pub fingerprints: [(Challenge, Challenge); LOCAL_FINGERPRINTS],
    pub count_weight: Challenge,
}

impl MemberEndpoint<'_> {
    /// Check the shared terminal equation before consuming the associated
    /// authenticated opening claims. The same shape must be used for PCS/Q.
    pub fn verify(
        &self,
        mix: &RowMix<Challenge>,
        point: &[Challenge],
        expected: Challenge,
    ) -> Result<(), &'static str> {
        let length = self.programs.len();
        if self.heights.len() != length
            || self.prep.len() != length
            || self.main.len() != length
            || self.auxiliary.len() != self.layout.sources.len()
            || point.len() != self.layout.height
        {
            return Err("auxiliary member endpoint inventory");
        }
        let point_eq = eq(&mix.point, point);
        if point.is_empty() {
            if let Some(field) =
                self.programs.iter().find_map(|p| p.step_count.as_ref().map(|(field, _)| *field))
            {
                let population = self
                    .programs
                    .iter()
                    .zip(self.main)
                    .filter_map(|(p, main)| {
                        p.step_count
                            .as_ref()
                            .map(|(_, columns)| columns.iter().map(|&c| main[c]).sum::<Challenge>())
                    })
                    .sum::<Challenge>();
                if population != Challenge::from_base(self.public[field]) {
                    return Err("auxiliary member zero-round population");
                }
            }
        }
        let mut directory =
            self.layout.sources.iter().zip(self.auxiliary).zip(&mix.inverses).peekable();
        let mut value = Challenge::zero();
        for (rank, program) in self.programs.iter().enumerate() {
            let prep = self.prep[rank];
            let main = &self.main[rank];
            if prep.len() != program.prep_width || main.len() != program.main_width {
                return Err("auxiliary member original value width");
            }
            let height = self.heights[rank];
            let row = &point[..height];
            let placement = self.placements.get(rank).copied().flatten();
            let [first, last, index] = placement.map_or_else(
                || {
                    [
                        row.iter().map(|&r| Challenge::one() - r).product(),
                        row.iter().copied().product(),
                        crate::ir::program::row_index(row),
                    ]
                },
                |p| p.positions(row),
            );
            let scope = placement.map_or(Challenge::zero(), |p| p.scope(row));
            let mut auxiliary = None;
            if directory.peek().is_some_and(|((layout, _), _)| layout.rank == rank) {
                let ((layout, inverse), weights) = directory.next().unwrap();
                if inverse.len() != layout.width() {
                    return Err("auxiliary member endpoint width");
                }
                auxiliary =
                    Some((layout, inverse.as_slice(), weights.as_slice(), mix.sums.as_slice()));
            }
            let (residual, total) = local_endpoint(
                program,
                &mix.gates[rank],
                self.count_weight,
                auxiliary,
                |source| match source {
                    Source::Main(c) => main[c],
                    Source::Prep(c) => prep[c],
                },
                |fingerprint, known| {
                    let (alpha, beta) = self.fingerprints[fingerprint];
                    if known == Known::Scope {
                        scope
                    } else {
                        crate::engine::row_protocol::known(
                            self.public,
                            alpha,
                            beta,
                            known,
                            first,
                            last,
                            index,
                        )
                    }
                },
            );
            value +=
                point_eq * residual + row_normalization::<Challenge>(point.len(), height) * total;
        }
        if value != expected {
            return Err("auxiliary member row equation");
        }
        Ok(())
    }
}

/// One randomizer for each gate and inverse check, followed by the independent
/// weights for the fingerprint totals. This follows observation of roots and
/// declarations by the enclosing statement.
pub struct RowMix<E> {
    pub point: Vec<E>,
    pub gates: Vec<Vec<E>>,
    pub inverses: Vec<Vec<E>>,
    pub sums: Vec<E>,
}

impl<E: AbstractField + Copy> RowMix<E> {
    pub fn sample(
        gate_counts: impl IntoIterator<Item = usize>,
        layout: &[SourceLayout],
        fingerprints: usize,
        height: usize,
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Self {
        let alpha = tape.sample();
        let mut power = E::one();
        let mut powers = |n| {
            (0..n)
                .map(|_| {
                    let w = power;
                    power *= alpha;
                    w
                })
                .collect()
        };
        let gates = gate_counts.into_iter().map(&mut powers).collect();
        let inverses = layout.iter().map(|source| powers(source.width())).collect();
        let sums = (0..fingerprints).map(|_| tape.sample()).collect();
        let point = (0..height).map(|_| tape.sample()).collect();
        Self { point, gates, inverses, sums }
    }

    pub fn initial(&self, sums: &[E], counts: E) -> E {
        assert_eq!(self.sums.len(), sums.len());
        counts + self.sums.iter().zip(sums).map(|(&w, &sum)| w * sum).sum::<E>()
    }
}

/// Shared packed and scalar equations. EQ and the mixed-height normalization
/// are applied by the enclosing sumcheck, after these two totals diverge.
pub fn row_terms<E: AbstractField + Copy>(
    layout: &SourceLayout,
    inverse_weights: &[E],
    sum_weights: &[E],
    inverses: &[E],
    mut term: impl FnMut(usize, usize) -> Fraction<E>,
) -> (E, E) {
    let mut residual = E::zero();
    let mut total = E::zero();
    for (column, batch) in layout.batches.iter().enumerate() {
        let inverse = inverses[column];
        let fraction = batch.mixed_fraction(sum_weights, &mut term);
        residual += inverse_weights[column] * fraction.inverse_residual(inverse);
        total += fraction.contribution(inverse);
    }
    (residual, total)
}

pub fn row_normalization<E: Field>(scope_height: usize, source_height: usize) -> E {
    E::from_canonical_usize(1 << (scope_height - source_height)).inverse()
}

pub struct CpuSource<F, E> {
    /// Coefficient-strided immutable backing for the P commitment and query.
    pub coefficients: Arc<CompressedMatrix<F>>,
    pub sums: Vec<E>,
    pub counts: Vec<u64>,
}

impl<F: Field, E: ExtensionField<F>> CpuSource<F, E> {
    pub fn write_native(
        source: &NativeSource<E>,
        rows: RowSources<'_, F>,
    ) -> Result<Self, &'static str>
    where
        F: PrimeField32,
    {
        let extent = |forms: &[Affine<E>]| {
            forms
                .iter()
                .flat_map(|f| &f.terms)
                .map(|&(var, _)| rows.extent(var))
                .filter(|span| !span.is_empty())
                .map(|span| span.end)
                .max()
                .unwrap_or(0)
        };
        let stored = extent(&source.forms);
        let mut witness = Self::write(&source.layout, stored, |row, fingerprint, index| {
            let site = &source.sites[index];
            let forms = &source.forms[site.factors.clone()];
            site.numerator
                .fraction_with(fingerprint, |i| forms[i].evaluate_base(|var| rows.at(row, var)))
        })?;
        witness.counts = source
            .sites
            .iter()
            .map(|site| {
                let Some((_, maximum)) = site.counted else {
                    return Ok(0);
                };
                let width = match site.numerator {
                    NativeNumerator::Active { activation, .. } => activation,
                    NativeNumerator::Pair => 1,
                    NativeNumerator::Affine => unreachable!(),
                };
                let forms = &source.forms[site.factors.start..site.factors.start + width];
                let live = extent(forms);
                let count_at = |row| {
                    let mut values = [E::zero(); 3];
                    for (value, form) in values.iter_mut().zip(forms) {
                        *value = form.evaluate_base(|var| rows.at(row, var));
                    }
                    let count = site.numerator.unsigned(&values);
                    let limbs = count.as_base_slice();
                    let count = u64::from(limbs[0].as_canonical_u32());
                    if count > maximum || limbs[1..].iter().any(|v| !v.is_zero()) {
                        return Err("native site count exceeds trusted bound");
                    }
                    Ok(count)
                };
                let height = 1 << source.layout.log_height;
                let pad = if live == height { 0 } else { (height - live) as u64 * count_at(live)? };
                let total =
                    (0..live).into_par_iter().map(count_at).try_reduce(|| 0, |a, b| Ok(a + b))?;
                Ok(total + pad)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(witness)
    }

    pub fn write_local(
        layout: &SourceLayout,
        forms: &[Affine<E>],
        rows: RowSources<'_, F>,
    ) -> Result<Self, &'static str> {
        let stride = layout.fingerprints() + 1;
        let stored = forms
            .iter()
            .flat_map(|f| &f.terms)
            .map(|&(var, _)| rows.extent(var))
            .filter(|span| !span.is_empty())
            .map(|span| span.end)
            .max()
            .unwrap_or(0);
        Self::write(layout, stored, |row, fingerprint, site| {
            local_term(site, fingerprint, |i, factor| {
                forms[i * stride + factor].evaluate_base(|var: RowVar| rows.at(row, var))
            })
        })
    }

    /// `stored` includes every row that may differ from the pad, including
    /// positional expressions. When a tail exists its representative is read
    /// at `stored` and its contribution is multiplied by its actual length.
    pub fn write(
        layout: &SourceLayout,
        stored: usize,
        fraction_at: impl Fn(usize, usize, usize) -> Fraction<E> + Sync,
    ) -> Result<Self, &'static str> {
        let height = 1 << layout.log_height;
        let width = layout.width();
        debug_assert!(stored <= height);
        const {
            assert!(E::D == COEFFICIENTS);
        }
        let mut coefficients = vec![F::zero(); stored * width * COEFFICIENTS];
        let mut sums = coefficients
            .par_chunks_mut(INVERSION_TILE_ROWS * width * COEFFICIENTS)
            .enumerate()
            .try_fold(
                || (Vec::new(), Vec::new(), vec![E::zero(); layout.fingerprints()]),
                |(mut pairs, mut prefixes, mut sums), (tile, output)| {
                    let output_width = width * COEFFICIENTS;
                    let first = tile * INVERSION_TILE_ROWS;
                    pairs.clear();
                    prefixes.clear();
                    for row in first..first + output.len() / output_width {
                        pairs.extend(layout.batches.iter().map(|batch| {
                            batch.by_fingerprint(|f, site| fraction_at(row, f, site))
                        }));
                    }
                    let mut product = E::one();
                    for &(denominator, _) in &pairs {
                        prefixes.push(product);
                        product *= denominator;
                    }
                    let mut inverse = product.try_inverse().ok_or("auxiliary lookup pole")?;
                    for (i, out) in output.chunks_exact_mut(COEFFICIENTS).enumerate().rev() {
                        let (denominator, numerators) = pairs[i];
                        let value = inverse * prefixes[i];
                        inverse *= denominator;
                        out.copy_from_slice(value.as_base_slice());
                        for f in layout.batches[i % width].fingerprints.clone() {
                            sums[f] += numerators[f] * value;
                        }
                    }
                    Ok((pairs, prefixes, sums))
                },
            )
            .map(|result| result.map(|(_, _, sums)| sums))
            .try_reduce(
                || vec![E::zero(); layout.fingerprints()],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(sum, value)| *sum += value);
                    Ok(a)
                },
            )?;
        let pad = if stored == height {
            PaddingRow::None
        } else {
            let mut pad = Vec::with_capacity(width * COEFFICIENTS);
            let repeats = F::from_canonical_usize(height - stored);
            for batch in &layout.batches {
                let (denominator, numerators) =
                    batch.by_fingerprint(|f, site| fraction_at(stored, f, site));
                let inverse = denominator.try_inverse().ok_or("auxiliary lookup pole")?;
                pad.extend_from_slice(inverse.as_base_slice());
                for f in batch.fingerprints.clone() {
                    sums[f] += numerators[f] * inverse * repeats;
                }
            }
            PaddingRow::General(pad)
        };
        Ok(Self {
            coefficients: Arc::new(CompressedMatrix::new(
                RowMajorMatrix::new(coefficients, width * COEFFICIENTS),
                pad,
                height,
            )),
            sums,
            counts: Vec::new(),
        })
    }

    pub fn inverse_at(&self, row: usize, column: usize) -> E {
        E::from_base_fn(|i| self.coefficients.get(row, COEFFICIENTS * column + i))
    }

    pub(crate) fn inverse_endpoint(
        &self,
        folded: Option<&CpuRowTracks<E>>,
        last: Option<E>,
    ) -> Vec<E> {
        let width = self.coefficients.width() / COEFFICIENTS;
        if let Some(tracks) = folded {
            let a = tracks.row(0);
            let b = tracks.row(1);
            let r = last.expect("nonconstant inverse endpoint");
            return (a.len() - width..a.len()).map(|i| a[i] + r * (b[i] - a[i])).collect();
        }
        (0..width)
            .map(|i| {
                let a = self.inverse_at(0, i);
                last.map_or(a, |r| a + r * (self.inverse_at(1, i) - a))
            })
            .collect()
    }
}

/// Independently folded affine inputs and I. The padded suffix remains
/// constant under LSB folding. The backing given to PCS is not mutated.
pub struct CpuRowTracks<E> {
    rows: Vec<E>,
    padding: Vec<E>,
}

impl<E: Field> CpuRowTracks<E> {
    pub(crate) fn first_fold(
        stored: usize,
        padding: Vec<E>,
        read: impl Fn(usize, usize) -> E + Sync,
        challenge: E,
    ) -> Self {
        let width = padding.len();
        let mut rows = vec![E::zero(); stored.div_ceil(2) * width];
        rows.par_chunks_mut(width * INVERSION_TILE_ROWS).enumerate().for_each(|(tile, out)| {
            for (offset, out) in out.chunks_exact_mut(width).enumerate() {
                let first = 2 * (tile * INVERSION_TILE_ROWS + offset);
                for (column, value) in out.iter_mut().enumerate() {
                    let a = read(first, column);
                    let b =
                        if first + 1 < stored { read(first + 1, column) } else { padding[column] };
                    *value = a + challenge * (b - a);
                }
            }
        });
        Self { rows, padding }
    }

    fn stored(&self) -> usize {
        self.rows.len() / self.padding.len()
    }

    fn row(&self, row: usize) -> &[E] {
        let width = self.padding.len();
        self.rows.get(row * width..(row + 1) * width).unwrap_or(&self.padding)
    }

    pub fn fold(&mut self, r: E) {
        let width = self.padding.len();
        let mut folded = vec![E::zero(); self.stored().div_ceil(2) * width];
        folded.par_chunks_mut(INVERSION_TILE_ROWS * width).enumerate().for_each(|(tile, data)| {
            for (offset, output) in data.chunks_exact_mut(width).enumerate() {
                let row = INVERSION_TILE_ROWS * tile + offset;
                for ((out, &a), &b) in
                    output.iter_mut().zip(self.row(2 * row)).zip(self.row(2 * row + 1))
                {
                    *out = a + r * (b - a);
                }
            }
        });
        self.rows = folded;
    }

    /// Compute the two polynomials before multiplication by EQ for the active
    /// bit. The evaluator sees the folded factors interpolated at each x.
    pub fn round<F: Field>(
        &self,
        target: &[E],
        degree: usize,
        relation: impl Fn(&[E::ExtensionPacking]) -> (E::ExtensionPacking, E::ExtensionPacking) + Sync,
    ) -> ([E; ROUND_VALUES], [E; ROUND_VALUES])
    where
        E: ExtensionField<F>,
    {
        Self::round_from(
            self.stored(),
            &self.padding,
            |row, col| self.row(row)[col],
            target,
            degree,
            relation,
        )
    }

    pub(crate) fn round_from<F: Field>(
        stored: usize,
        padding: &[E],
        read: impl Fn(usize, usize) -> E + Sync,
        target: &[E],
        degree: usize,
        relation: impl Fn(&[E::ExtensionPacking]) -> (E::ExtensionPacking, E::ExtensionPacking) + Sync,
    ) -> ([E; ROUND_VALUES], [E; ROUND_VALUES])
    where
        E: ExtensionField<F>,
    {
        assert!(degree < ROUND_VALUES);
        let n = 1 << target.len();
        let live = stored.div_ceil(2);
        assert!(live <= n);
        let weights = crate::engine::gkr::EqWeights::new(target, live, n);
        let width = padding.len();
        let mut rounds = (0..live.div_ceil(INVERSION_TILE_ROWS))
            .into_par_iter()
            .map(|tile| {
                let start = tile * INVERSION_TILE_ROWS;
                let mut unrestricted = [E::ExtensionPacking::zero(); ROUND_VALUES];
                let mut delta = vec![[E::ExtensionPacking::zero(); 2]; width];
                let mut at = vec![E::ExtensionPacking::zero(); width];
                let mut lanes_values = vec![E::zero(); F::Packing::WIDTH];
                let weighted = weights.reduce_packed::<F, ROUND_VALUES>(
                    start,
                    INVERSION_TILE_ROWS.min(live - start),
                    |i, lanes| {
                        let mut pack = |side: usize, col: usize| {
                            for (lane, value) in lanes_values.iter_mut().enumerate() {
                                let row = 2 * (start + i + lane) + side;
                                *value = if lane < lanes && row < stored {
                                    read(row, col)
                                } else {
                                    padding[col]
                                };
                            }
                            E::ExtensionPacking::from_base_fn(|coefficient| {
                                F::Packing::from_fn(|lane| {
                                    lanes_values[lane].as_base_slice()[coefficient]
                                })
                            })
                        };
                        for (col, pair) in delta.iter_mut().enumerate() {
                            let a = pack(0, col);
                            *pair = [a, pack(1, col) - a];
                        }
                        let mask = F::Packing::from_fn(|lane| F::from_bool(lane < lanes));
                        let mut weighted = [E::ExtensionPacking::zero(); ROUND_VALUES];
                        for j in 0..=degree {
                            let x = F::Packing::from_canonical_usize(j);
                            for (value, &[a, d]) in at.iter_mut().zip(&delta) {
                                *value = a + d * x;
                            }
                            let (residual, total) = relation(&at);
                            weighted[j] = residual;
                            unrestricted[j] += total * mask;
                        }
                        weighted
                    },
                );
                (weighted, unrestricted.map(sum_lanes::<F, E>))
            })
            .reduce(
                || ([E::zero(); ROUND_VALUES], [E::zero(); ROUND_VALUES]),
                |(a, b), (c, d)| {
                    (core::array::from_fn(|j| a[j] + c[j]), core::array::from_fn(|j| b[j] + d[j]))
                },
            );
        if live < n {
            let pad = padding.iter().copied().map(E::ExtensionPacking::from_f).collect::<Vec<_>>();
            let (residual, total) = relation(&pad);
            let scalar =
                |v: E::ExtensionPacking| E::from_base_fn(|c| v.as_base_slice()[c].as_slice()[0]);
            let residual = weights.mass(live, n - live) * scalar(residual);
            let total = scalar(total) * F::from_canonical_usize(n - live);
            for j in 0..=degree {
                rounds.0[j] += residual;
                rounds.1[j] += total;
            }
        }
        rounds
    }
}

/// Lift one source's round to the scope, leaving the EQ and unweighted
/// scalings distinct. `suffix_eq` covers the already sampled low bits.
pub fn add_source_round<E: Field>(
    out: &mut [E],
    weighted: &[E],
    totals: &[E],
    target: E,
    suffix_eq: E,
    normalization: E,
) {
    for (i, value) in out.iter_mut().enumerate() {
        let x = E::from_canonical_usize(i);
        let residual = weighted
            .get(i)
            .copied()
            .unwrap_or_else(|| crate::engine::sumcheck::evaluate(weighted, x));
        let total =
            totals.get(i).copied().unwrap_or_else(|| crate::engine::sumcheck::evaluate(totals, x));
        *value += suffix_eq * eq(&[target], &[x]) * residual + normalization * total;
    }
}
