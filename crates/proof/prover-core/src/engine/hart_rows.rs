//! The request's fingerprints and the shard's independent row reduction.

use crate::{
    engine::{
        auxiliary::{self, NativeSource, RowMix, COEFFICIENTS},
        backend::{Backend, Batch, LocalRows},
        counts::{self, CountProof},
        global_rows::{self, Adjacency, LinearClaim, Site},
        multilinear,
        raw::RowBacking,
        recursive::{OriginalDirectory, PrepOriginal},
        rows::{
            self, JointProof, LocalAuxiliaryInput, LocalColumns, PublicRows, RowFactors, RowSources,
        },
        sumcheck::SumcheckTranscript,
    },
    ir::program::{Program, RowVar},
    protocol::{
        hash::ByteDigest, staged::ProtocolDriver, traits::OpeningProof, Challenge as E,
        ConfigClass, HartSuite as S, Val as F,
    },
    schema::manifest::{self, profile::Profile, GlobalChallenges},
    ProofProtocol,
};
use p3_field::{AbstractExtensionField, AbstractField, PrimeField32};
use p3_matrix::Dimensions;
use pcs::whir::{
    mlpcs::{MlCommitOptions, MlPCS, OpeningStorage},
    paired::CompactGeometry,
    PairedBatchKind, PairedBatchLayout,
};
use serde::{Deserialize, Serialize};

pub const HART_UNIT_DOMAIN: u16 = 0x900;
const WIDE_HIGH_INVERSES: usize = 6;
const WIDE_HIGH_STRIDE_BITS: usize = 2;
const STRIDE_LANES: usize = CompactGeometry::CORE.lanes();

/// Row packing for native Main and auxiliary matrices.
#[derive(Clone, Copy, Debug)]
pub struct NativePacking {
    pub geometry: CompactGeometry,
    /// A WideHigh reader leading a Core group can pack six inverse columns across four rows.
    high: bool,
}

impl NativePacking {
    pub fn auxiliary(geometry: CompactGeometry, profile: Profile) -> Self {
        Self { geometry, high: geometry == CompactGeometry::CORE && profile == Profile::WideHigh }
    }
}

impl From<CompactGeometry> for NativePacking {
    fn from(geometry: CompactGeometry) -> Self {
        Self { geometry, high: false }
    }
}

pub fn stride_bits(logical_width: usize, packing: impl Into<NativePacking>) -> usize {
    let NativePacking { geometry, high: pack_wide_high } = packing.into();
    if pack_wide_high && logical_width == WIDE_HIGH_INVERSES {
        return WIDE_HIGH_STRIDE_BITS;
    }
    // Core owns a single logical source. TailBundle shares a row pool among
    // different sources and retains its single-column packing rule.
    if logical_width == 0
        || logical_width > STRIDE_LANES
        || (geometry == CompactGeometry::BUNDLE && logical_width != 1)
    {
        0
    } else {
        (STRIDE_LANES / logical_width).ilog2() as usize
    }
}

/// Admit source dimensions before lane pooling. Main and P share one block ordinal domain.
pub fn bundle_fits(main: &[Dimensions], auxiliary: &[Dimensions]) -> bool {
    if main.is_empty() {
        return false;
    }
    let geometry = CompactGeometry::BUNDLE;
    let mut blocks = 0;
    for (kind, dimensions) in [(PairedBatchKind::Main, main), (PairedBatchKind::P, auxiliary)] {
        let Ok(layout) = PairedBatchLayout::with_geometry(kind, dimensions, geometry) else {
            return false;
        };
        blocks += layout.pools().iter().map(|pool| pool.blocks).sum::<usize>();
    }
    blocks <= pcs::whir::paired::COMPACT_BATCH_BLOCKS
}

/// Fill the Core lane block with successive logical rows, in row-lane order.
/// Main and P use logical column counts regardless of their coefficient width.
pub fn stride_dimensions(
    dims: Dimensions,
    coefficients: usize,
    packing: impl Into<NativePacking>,
) -> Dimensions {
    let mut packing = packing.into();
    packing.high &= coefficients == COEFFICIENTS;
    let lanes = 1 << stride_bits(dims.width / coefficients, packing);
    if dims.height >= lanes {
        Dimensions { width: dims.width * lanes, height: dims.height / lanes }
    } else {
        dims
    }
}

pub fn stride_matrix(
    raw: &crate::engine::backend::Raw,
    coefficients: usize,
    packing: impl Into<NativePacking>,
) -> crate::engine::backend::Raw {
    use p3_matrix::{compressed::PaddingRow, dense::RowMajorMatrix, Matrix};
    let dims = stride_dimensions(raw.dimensions(), coefficients, packing);
    if dims.width == raw.width() {
        return std::sync::Arc::clone(raw);
    }
    let extent = if raw.padding_position == p3_matrix::compressed::PaddingPosition::Front {
        raw.total_height
    } else {
        raw.main.height()
    };
    let width = raw.width();
    let lanes = dims.width / width;
    let stored = extent.div_ceil(lanes);
    let values = (0..stored * dims.width).map(|i| raw.get(i / width, i % width)).collect();
    let padding = if stored == dims.height {
        PaddingRow::None
    } else {
        PaddingRow::General(raw.cached_padding_row.repeat(lanes))
    };
    std::sync::Arc::new(crate::engine::trace::CompressedMatrix::new(
        RowMajorMatrix::new(values, dims.width),
        padding,
        dims.height,
    ))
}

pub fn interpolate_strides<E: AbstractField + Copy>(
    point: &[E],
    values: impl IntoIterator<Item = E>,
) -> E {
    multilinear::eq_table(point).into_iter().zip(values).map(|(weight, value)| weight * value).sum()
}

pub fn shard_tape(
    suite: &S,
    context: &[E; 16],
    profile: Profile,
    ordinal: u64,
    descriptor: &[F],
) -> ProtocolDriver<S> {
    let mut tape = ProtocolDriver::new(suite);
    manifest::tree::bind_member_tag(
        context,
        HART_UNIT_DOMAIN + profile as u16,
        &manifest::tree::integer(ordinal),
        &mut tape,
    );
    tape.observe_values(&[F::from_canonical_usize(descriptor.len())]);
    tape.observe_values(descriptor);
    tape
}

pub fn observe_group<T: AbstractField + Copy>(
    tape: &mut impl SumcheckTranscript<T>,
    descriptors: &[Vec<T>],
    auxiliary: &[T; 16],
) {
    tape.observe(T::from_canonical_u32(0x475253));
    tape.observe(T::from_canonical_usize(descriptors.len()));
    for descriptor in descriptors {
        tape.observe(T::from_canonical_usize(descriptor.len()));
        for &value in descriptor {
            tape.observe(value);
        }
    }
    for &value in auxiliary {
        tape.observe(value);
    }
}

/// Bind the local row prefix at the full strength of the underlying hash.
/// A single Ext5 sample would expose only about 155 bits of that state.
pub fn bind_group_member<T: AbstractField + Copy>(
    tape: &mut impl SumcheckTranscript<T>,
    local: &mut impl SumcheckTranscript<T>,
) {
    local.observe(T::from_canonical_u32(0x475250));
    for _ in 0..2 {
        tape.observe(local.sample());
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Proof {
    pub auxiliary: Option<auxiliary::Claims>,
    pub main_strides: Vec<Vec<E>>,
    pub auxiliary_strides: Vec<Vec<E>>,
    pub sigma: [E; auxiliary::NATIVE_FINGERPRINTS],
    pub counts: Vec<CountProof>,
    pub joint: JointProof<E>,
}

pub struct RowWitness<'a, A> {
    pub columns: Vec<LocalColumns<'a, E, A>>,
    sigma: [E; auxiliary::NATIVE_FINGERPRINTS],
    counts: Vec<CountProof>,
}

pub fn opening_columns(
    values: &[Vec<E>],
    dimensions: &[Dimensions],
    strides: &[Vec<E>],
    coefficients: usize,
    point: &[E],
    packing: impl Into<NativePacking>,
) -> Result<Vec<Vec<E>>, &'static str> {
    let packing = packing.into();
    if values.len() != dimensions.len() {
        return Err("native opening column inventory");
    }
    let mut claims = strides.iter();
    let columns = values
        .iter()
        .zip(dimensions)
        .map(|(values, &dims)| {
            let width = dims.width / coefficients;
            let strided = stride_dimensions(dims, coefficients, packing);
            if strided.width == dims.width {
                return Ok(values.clone());
            }
            let strides = claims.next().ok_or("missing native stride claims")?;
            if values.len() != width || strides.len() != strided.width / coefficients {
                return Err("native stride width");
            }
            let bits = stride_bits(width, packing);
            let height = dims.height.ilog2() as usize;
            let tail = &point[height - bits..height];
            for (column, &expected) in values.iter().enumerate() {
                if interpolate_strides(tail, strides[column..].iter().step_by(width).copied())
                    != expected
                {
                    return Err("native stride interpolation");
                }
            }
            Ok(strides.clone())
        })
        .collect::<Result<Vec<_>, _>>()?;
    if claims.next().is_some() {
        return Err("extra native stride claims");
    }
    Ok(columns)
}

pub struct Member<'a> {
    pub profile: Profile,
    pub ordinal: u64,
    pub byte_scope: u8,
    pub group: Option<F>,
    pub names: &'a [String],
    pub public: &'a [F],
    pub description: &'a manifest::MemberDescription,
    pub sites: &'a [Site<E>],
}

pub struct Scope<'a> {
    pub programs: &'a [Program<E>],
    pub heights: &'a [usize],
    public: Vec<&'a [F]>,
    owners: Vec<usize>,
    sites: Vec<&'a [Site<E>]>,
    linear: &'a [LinearClaim<E>],
    adjacency: Vec<Adjacency>,
    pub layout: auxiliary::LocalLayout,
    pub sources: Vec<NativeSource<E>>,
    population: Option<F>,
    fingerprints: [(E, E); 3],
    geometry: CompactGeometry,
    pub packing: NativePacking,
}

impl<'a> Scope<'a> {
    pub fn new(
        challenges: &GlobalChallenges<E>,
        programs: &'a [Program<E>],
        heights: &'a [usize],
        members: &[Member<'a>],
        linear: &'a [LinearClaim<E>],
        adjacency: Vec<Adjacency>,
        geometry: CompactGeometry,
    ) -> Result<Self, &'static str> {
        if heights.len() != programs.len()
            || members.iter().map(|m| m.names.len()).sum::<usize>() != programs.len()
        {
            return Err("native row program inventory");
        }
        let fingerprints = challenges.fingerprints;
        let mut local_inventory = crate::LookupBudget::default();
        let mut degree = if linear.is_empty() && adjacency.is_empty() { 1 } else { 2 };
        let mut sources = Vec::new();
        let height = heights.iter().copied().max().ok_or("empty native row scope")?;
        if height > geometry.source_log_height() {
            return Err("native row scope height");
        }
        let mut owners = Vec::with_capacity(programs.len());
        let mut population = None;
        for (owner, member) in members.iter().enumerate() {
            let first = owners.len();
            let description = member.description;
            let dims =
                description.sources.iter().map(|s| (s.log_height, s.width)).collect::<Vec<_>>();
            let typed = auxiliary::late_layout(member.sites, &dims)?;
            let inventory =
                typed.iter().map(|s| (s.sites().len() as u64) << s.log_height).sum::<u64>();
            if inventory > description.padded_site_limit() {
                return Err("native padded site inventory");
            }
            let ordinal = manifest::tree::integer::<E>(member.ordinal);
            let shifts = auxiliary::member_lookup_shifts(
                challenges,
                member.profile,
                ordinal[0],
                member.group.map(E::from_base),
            );
            let byte_shifts =
                fingerprints.map(|(_, beta)| beta * E::from_canonical_u8(member.byte_scope));
            let mut source_sites = vec![0..0; member.names.len()];
            for source in &typed {
                let declared = &description.sources[source.rank];
                let Some(rank) = member.names.iter().position(|n| *n == declared.identity.name())
                else {
                    if description.source_indices[source.rank].is_some() {
                        return Err("native writeable typed source missing");
                    }
                    continue;
                };
                if source.log_height != heights[first + rank]
                    || declared.width != programs[first + rank].main_width
                    || !source_sites[rank].is_empty()
                {
                    return Err("native typed source geometry");
                }
                source_sites[rank] = source.sites();
            }
            for range in source_sites {
                let rank = owners.len();
                let (program, h) = (&programs[rank], heights[rank]);
                if program.public_width > member.public.len() {
                    return Err("native row public inventory");
                }
                if let Some((field, _)) = program.step_count.as_ref() {
                    let steps = *member.public.get(*field).ok_or("native row public step count")?;
                    if population.replace(steps).is_some() {
                        return Err("multiple native execution counts");
                    }
                }
                owners.push(owner);
                local_inventory.add::<F>(program.lookups.len(), h)?;
                degree = degree.max(program.gate_degree() + 1);
                let resolved = |f: usize, k| {
                    let (alpha, beta) = fingerprints[f];
                    crate::engine::row_protocol::known(
                        member.public,
                        alpha,
                        beta,
                        k,
                        E::zero(),
                        E::zero(),
                        E::zero(),
                    )
                };
                if let Some(source) = NativeSource::new(
                    rank,
                    h,
                    program,
                    resolved,
                    &shifts,
                    &byte_shifts,
                    range.map(|i| (i, &member.sites[i])),
                ) {
                    degree = degree.max(
                        source
                            .layout
                            .batches
                            .iter()
                            .map(auxiliary::Batch::row_degree)
                            .max()
                            .unwrap(),
                    );
                    sources.push(source);
                }
            }
        }
        for claim in linear {
            let program = programs.get(claim.source).ok_or("native linear source")?;
            if heights[claim.source] != claim.point.len()
                || claim
                    .factors
                    .iter()
                    .flat_map(|factor| &factor.terms)
                    .any(|&(c, _)| c >= program.main_width)
            {
                return Err("native linear geometry");
            }
        }
        let layout = auxiliary::LocalLayout {
            height,
            degree,
            sources: sources.iter().map(|s| s.layout.clone()).collect(),
        };
        let public = members.iter().map(|m| m.public).collect();
        let sites = members.iter().map(|m| m.sites).collect();
        Ok(Self {
            programs,
            heights,
            public,
            owners,
            sites,
            linear,
            adjacency,
            layout,
            sources,
            population,
            fingerprints,
            geometry,
            packing: NativePacking::auxiliary(geometry, members[0].profile),
        })
    }

    fn begin(
        &self,
        root: Option<ByteDigest>,
        sigma: &[E; auxiliary::NATIVE_FINGERPRINTS],
        claims: &[CountProof],
        tape: &mut ProtocolDriver<S>,
    ) -> Result<Reduction, &'static str> {
        if root.is_some() == self.sources.is_empty() {
            return Err("native row declarations");
        }
        auxiliary::bind_local_roots(tape, root, &self.layout.sources.iter().collect::<Vec<_>>());
        for &value in sigma {
            tape.observe(value);
        }
        global_rows::observe_linear_claims(self.linear, tape);
        let mut claims = claims.iter();
        let accounts = self
            .sites
            .iter()
            .map(|sites| {
                if !counts::needed(sites) {
                    return Ok(None);
                }
                let count = claims.next().ok_or("missing native member accounts")?;
                Ok(Some(counts::begin(count, tape)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if claims.next().is_some() {
            return Err("extra native member accounts");
        }
        let mix = RowMix::sample(
            self.programs.iter().map(|p| p.gates.len()),
            &self.layout.sources,
            auxiliary::NATIVE_FINGERPRINTS,
            self.layout.height,
            tape,
        );
        let step_weight = self.population.map_or_else(E::zero, |_| tape.sample());
        let step_claim = step_weight * E::from_base(self.population.unwrap_or_else(F::zero));
        let linear_weights = global_rows::sample_linear_weights(self.linear, tape);
        let adjacency = self
            .adjacency
            .iter()
            .map(|adjacent| {
                let weights = (0..adjacent.relations.len()).map(|_| tape.sample()).collect();
                let target = (0..self.heights[adjacent.rank]).map(|_| tape.sample()).collect();
                (weights, target)
            })
            .collect();
        let initial = mix.initial(
            sigma,
            step_claim + accounts.iter().flatten().map(|w| w.rho * w.initial).sum::<E>(),
        ) + global_rows::linear_initial(self.linear, &linear_weights);
        Ok(Reduction { mix, step_weight, accounts, linear_weights, adjacency, initial })
    }

    pub fn workspace(
        &self,
        suite: &S,
        prep: &[(ByteDigest, Vec<Dimensions>)],
        main: &[Dimensions],
        bounded_host: bool,
    ) -> Result<(usize, usize), &'static str> {
        let main = main.iter().map(|&d| stride_dimensions(d, 1, self.geometry)).collect::<Vec<_>>();
        let aux = self
            .layout
            .sources
            .iter()
            .map(auxiliary::SourceLayout::dimensions)
            .map(|d| stride_dimensions(d, COEFFICIENTS, self.packing))
            .collect::<Vec<_>>();
        let options = |kind| MlCommitOptions::paired_with_geometry(kind, self.geometry);
        let batches = prep
            .iter()
            .map(|(_, dims)| (dims.as_slice(), PairedBatchKind::Preprocessed))
            .chain(std::iter::once((main.as_slice(), PairedBatchKind::Main)))
            .chain((!aux.is_empty()).then_some((aux.as_slice(), PairedBatchKind::P)))
            .map(|(dims, kind)| (dims, options(kind)))
            .collect::<Vec<_>>();
        let pcs = suite.pcs();
        let aux_options = options(PairedBatchKind::P);
        let aux_raw =
            aux.iter().map(|d| d.height * d.width * std::mem::size_of::<F>()).sum::<usize>();
        let scratch = if bounded_host {
            // Folds and row sumchecks run on the GPU. Reserve host memory for
            // auxiliary coefficients, the digest heap, and upload buffers.
            let aux_heap = if aux.is_empty() {
                0
            } else {
                let work = pcs.cpu_batch_work(&aux, aux_options)?;
                64 * work.writer_leaves.iter().map(|&(_, leaves)| leaves).max().unwrap_or(0)
            };
            aux_raw + aux_heap + (256 << 20)
        } else {
            let (encoded, aux_live) = if aux.is_empty() {
                (0, 0)
            } else {
                (
                    pcs.cpu_commit_memory_need(&aux, aux_options)?,
                    pcs.retained_memory_need(&aux, aux_options)?,
                )
            };
            let mut gates = crate::engine::working_set::PhaseInventory::default();
            for (program, &height) in self.programs.iter().zip(self.heights) {
                crate::engine::working_set::SourceWork::new::<F, E>(program)
                    .add::<F, E>(&mut gates, 1 << height);
            }
            let packed =
                std::mem::size_of::<<E as p3_field::ExtensionField<F>>::ExtensionPacking>();
            let tracks = self
                .sources
                .iter()
                .map(|source| {
                    (source.forms.len() + source.layout.width())
                        * (1usize << source.layout.log_height)
                        * std::mem::size_of::<E>()
                        + packed
                            * (source.layout.width()
                                + source.sites.len()
                                + auxiliary::NATIVE_FINGERPRINTS)
                })
                .sum::<usize>();
            let adjacent_tracks = self
                .adjacency
                .iter()
                .map(|adjacent| (14 * std::mem::size_of::<E>()) << self.heights[adjacent.rank])
                .sum::<usize>();
            (encoded + aux_raw).max(
                aux_raw
                    + aux_live
                    + (gates.row_workspace() as usize + tracks + adjacent_tracks)
                        .max(pcs.cpu_open_memory_need(&batches)?),
            ) + (16 << 20)
        };
        let columns =
            batches.iter().flat_map(|(dims, _)| dims.iter()).map(|d| d.width).sum::<usize>();
        let output = pcs.compact_group_output_need(&batches)?
            + std::mem::size_of::<E>() * (columns + self.layout.degree * self.layout.height)
            + (64 << 10);
        Ok((scratch, output))
    }

    fn endpoint(
        &self,
        reduction: &Reduction,
        point: &[E],
        main: &[Vec<E>],
        prep: &[Vec<E>],
        inverse: &[Vec<E>],
    ) -> Result<E, &'static str> {
        if point.len() != self.layout.height
            || main.len() != self.programs.len()
            || prep.len() != main.len()
            || inverse.len() != self.sources.len()
        {
            return Err("native row endpoint inventory");
        }
        let mix = &reduction.mix;
        let eq = multilinear::eq(&mix.point, point);
        let scale = |h| auxiliary::row_normalization(point.len(), h);
        let mut auxiliary = self.sources.iter().zip(inverse).zip(&mix.inverses).peekable();
        let mut endpoint = E::zero();
        let mut steps_at_point = E::zero();
        let mut accounts_at_point = vec![E::zero(); self.sites.len()];
        for (rank, ((program, &height), (main, prep))) in
            self.programs.iter().zip(self.heights).zip(main.iter().zip(prep)).enumerate()
        {
            use crate::ir::program::Source;
            if main.len() != program.main_width || prep.len() != program.prep_width {
                return Err("native opened source width");
            }
            let owner = self.owners[rank];
            let public = self.public[owner];
            let row = &point[..height];
            let [first, last, index] = [
                row.iter().map(|&r| E::one() - r).product(),
                row.iter().copied().product(),
                crate::ir::program::row_index(row),
            ];
            let lsb = row.iter().rev().copied().collect::<Vec<_>>();
            let position = program.index_origin().map(|origin| {
                let low = public[origin].as_canonical_u32();
                let bits = core::array::from_fn(|i| E::from_bool(low >> i & 1 != 0));
                crate::ir::program::offset_index_limbs(
                    &lsb,
                    &bits,
                    E::from_base(public[origin + 1]),
                )
            });
            let original = |col| match col {
                Source::Main(i) => main[i],
                Source::Prep(i) => prep[i],
            };
            let (gate, steps) = auxiliary::local_endpoint(
                program,
                &mix.gates[rank],
                reduction.step_weight,
                None,
                original,
                |f, k| {
                    if let crate::ir::program::Known::IndexLimb { high, .. } = k {
                        return position.unwrap()[usize::from(high)];
                    }
                    let (alpha, beta) = self.fingerprints[f];
                    crate::engine::row_protocol::known(public, alpha, beta, k, first, last, index)
                },
            );
            endpoint += eq * gate + scale(height) * steps;
            if point.is_empty() {
                if let Some((_, columns)) = &program.step_count {
                    steps_at_point += columns.iter().map(|&c| main[c]).sum::<E>();
                }
            }
            if auxiliary.peek().is_none_or(|((s, _), _)| s.layout.rank != rank) {
                continue;
            }
            let ((source, inverse), weights) = auxiliary.next().unwrap();
            if inverse.len() != source.layout.width() {
                return Err("native Aux endpoint width");
            }
            let account = reduction.accounts[owner].as_ref();
            let (residual, sum, count) = source.endpoint(
                |var| match var {
                    RowVar::Source(src) => original(src),
                    RowVar::First => first,
                    RowVar::Last => last,
                    RowVar::Index => index,
                    RowVar::Scope => E::zero(),
                    RowVar::IndexLimb { high, .. } => position.unwrap()[usize::from(high)],
                },
                weights,
                &mix.sums,
                inverse,
                |i| account.map_or(E::zero(), |w| w.coefficient(&self.sites[owner][i])),
            );
            if point.is_empty() {
                accounts_at_point[owner] += count;
            }
            endpoint += eq * residual
                + scale(height) * (sum + account.map_or(E::zero(), |w| w.rho * count));
        }
        if point.is_empty() {
            if self.population.is_some_and(|steps| steps_at_point != E::from_base(steps)) {
                return Err("native zero-round step count");
            }
            if accounts_at_point
                .into_iter()
                .zip(&reduction.accounts)
                .any(|(total, weights)| weights.as_ref().is_some_and(|w| total != w.initial))
            {
                return Err("native zero-round account");
            }
        }
        endpoint += global_rows::linear_endpoint(
            self.linear,
            &reduction.linear_weights,
            point,
            scale,
            |c| main[c.source][c.column],
        );
        for (adjacent, (weights, target)) in self.adjacency.iter().zip(&reduction.adjacency) {
            let height = target.len();
            let (all, prefix, shifted) = global_rows::adjacent_weights(
                target,
                &point[..height],
                |_| E::one(),
                |i| E::from_bool(i + adjacent.stride_log < height),
            );
            let value = |column| main[adjacent.rank][column];
            endpoint += scale(height)
                * adjacent
                    .relations
                    .iter()
                    .zip(weights)
                    .map(|(relation, &weight)| {
                        let sender = if relation.terminal_zero { all } else { prefix };
                        weight
                            * (sender * relation.outgoing_at(value)
                                - shifted * relation.incoming_at(value))
                    })
                    .sum::<E>();
        }
        Ok(endpoint)
    }

    pub fn bind_index_origins(&self, rows: &mut [RowSources<'_, F, impl Sized>]) {
        for (rank, (source, program)) in rows.iter_mut().zip(self.programs).enumerate() {
            let public = self.public[self.owners[rank]];
            *source = source.with_index_origin(program.index_origin().map(|i| {
                let start = public[i].as_canonical_u32() | (public[i + 1].as_canonical_u32() << 16);
                (i, start)
            }));
        }
    }

    pub fn prove<'b, B: Backend<S>>(
        &self,
        backend: &B,
        suite: &S,
        rows: &[RowSources<'_, F, B::Resident>],
        tape: &mut ProtocolDriver<S>,
        original: &mut Batch<'_, S, B>,
    ) -> Result<(Endpoint, Option<Batch<'b, S, B>>), &'static str> {
        let t_stage = std::time::Instant::now();
        let resident = backend.stage_native_main(original)?;
        let stage_ms = t_stage.elapsed().as_millis();
        let mut staged = rows.to_vec();
        for (rank, trace) in &resident {
            staged[*rank] = RowSources::with_main(trace.rows(), rows[*rank].prep());
        }
        self.bind_index_origins(&mut staged);
        let row_sources = staged.as_slice();
        let t_aux = std::time::Instant::now();
        let witness = self.write_rows(backend, row_sources)?;
        let write_aux_ms = t_aux.elapsed().as_millis();
        let t_commit = std::time::Instant::now();
        let committed = (!witness.columns.is_empty())
            .then(|| {
                backend.commit_auxiliary(
                    suite,
                    &witness.columns.iter().map(|c| &c.witness).collect::<Vec<_>>(),
                    Some(self.packing),
                )
            })
            .transpose()?;
        let commit_aux_ms = t_commit.elapsed().as_millis();
        let root = committed.as_ref().map(|(root, _)| *root);
        let reduction = self.begin(root, &witness.sigma, &witness.counts, tape)?;
        let weights = self.site_weights(&reduction);
        let input = self.input::<B>(row_sources, &reduction, &witness.columns, weights.as_deref());
        let t_rows = std::time::Instant::now();
        let outcome = backend.prove_local_auxiliary(&mut [input], tape)?.pop().unwrap();
        let rows_ms = t_rows.elapsed().as_millis();
        if self.heights.first().copied().unwrap_or(0) >= 18 {
            tracing::debug!(
                "NATIVE_ROWS_PHASES w={} h={} stage_ms={stage_ms} write_aux_ms={write_aux_ms} commit_aux_ms={commit_aux_ms} rows_ms={rows_ms}",
                self.programs[0].main_width, self.heights[0]
            );
        }
        let mut endpoint = Self::finish_rows(root, witness, outcome);
        let main_dimensions = self
            .programs
            .iter()
            .zip(self.heights)
            .map(|(program, &h)| Dimensions { width: program.main_width, height: 1 << h })
            .collect::<Vec<_>>();
        endpoint.proof.main_strides = backend.native_stride_claims(
            original,
            &main_dimensions,
            1,
            &endpoint.point,
            self.geometry.into(),
        )?;
        if let Some((_, batch)) = &committed {
            let dimensions = self
                .layout
                .sources
                .iter()
                .map(auxiliary::SourceLayout::dimensions)
                .collect::<Vec<_>>();
            endpoint.proof.auxiliary_strides = backend.native_stride_claims(
                batch,
                &dimensions,
                COEFFICIENTS,
                &endpoint.point,
                self.packing,
            )?;
        }
        Ok((endpoint, committed.map(|(_, batch)| batch)))
    }

    pub fn write_rows<B: Backend<S>>(
        &self,
        backend: &B,
        row_sources: &[RowSources<'_, F, B::Resident>],
    ) -> Result<RowWitness<'_, B::Aux>, &'static str> {
        let mut sigma = [E::zero(); auxiliary::NATIVE_FINGERPRINTS];
        let mut totals = self.sites.iter().map(|sites| vec![0; sites.len()]).collect::<Vec<_>>();
        let mut columns = Vec::with_capacity(self.sources.len());
        for source in &self.sources {
            let rank = source.layout.rank;
            let witness = backend.write_native_auxiliary(source, row_sources[rank])?;
            let (sums, counts) = B::auxiliary_totals(&witness);
            for (sum, &value) in sigma.iter_mut().zip(sums) {
                *sum += value;
            }
            for (site, &count) in source.sites.iter().zip(counts) {
                if let Some((index, _)) = site.counted {
                    totals[self.owners[rank]][index] = count;
                }
            }
            columns.push(LocalColumns { factors: RowFactors::Native(source), witness });
        }
        let counts = self
            .sites
            .iter()
            .zip(&totals)
            .filter(|(sites, _)| counts::needed(sites))
            .map(|(sites, totals)| counts::collect_from::<F, E>(sites, |i| Ok(totals[i])))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(RowWitness { columns, sigma, counts })
    }

    fn site_weights(&self, reduction: &Reduction) -> Option<Vec<Vec<E>>> {
        reduction.accounts.iter().any(Option::is_some).then(|| {
            self.sources
                .iter()
                .map(|source| {
                    let owner = self.owners[source.layout.rank];
                    reduction.accounts[owner].as_ref().map_or_else(
                        || vec![E::zero(); source.sites.len()],
                        |weights| {
                            source
                                .sites
                                .iter()
                                .map(|site| {
                                    site.counted.map_or(E::zero(), |(index, _)| {
                                        weights.rho * weights.coefficient(&self.sites[owner][index])
                                    })
                                })
                                .collect()
                        },
                    )
                })
                .collect()
        })
    }

    fn input<'r, B: Backend<S>>(
        &'r self,
        row_sources: &'r [RowSources<'r, F, B::Resident>],
        reduction: &'r Reduction,
        columns: &'r [LocalColumns<'r, E, B::Aux>],
        weights: Option<&'r [Vec<E>]>,
    ) -> LocalAuxiliaryInput<'r, F, E, B::Aux, B::Resident> {
        let adjacency_spec = self
            .adjacency
            .iter()
            .zip(&reduction.adjacency)
            .map(|(&adjacent, (weights, target))| (adjacent, weights.as_slice(), target.as_slice()))
            .collect::<Vec<_>>();
        let linear_spec =
            (!self.linear.is_empty() || !adjacency_spec.is_empty()).then(|| rows::LinearSpec {
                claims: self.linear,
                weights: &reduction.linear_weights,
                adjacency: adjacency_spec,
            });
        LocalAuxiliaryInput {
            layout: &self.layout,
            programs: self.programs,
            sources: row_sources,
            lookup: columns,
            mix: &reduction.mix,
            public: PublicRows::ByOwner { values: &self.public, owners: &self.owners },
            beta: self.fingerprints[0].1,
            count_mix: reduction.step_weight,
            count_claim: reduction.initial,
            placed: false,
            site_weights: weights,
            linear: None,
            linear_spec,
        }
    }

    fn finish_rows<A>(
        root: Option<ByteDigest>,
        witness: RowWitness<'_, A>,
        outcome: LocalRows,
    ) -> Endpoint {
        let proof = Proof {
            auxiliary: root.map(|root| auxiliary::Claims { root, values: outcome.inverses }),
            main_strides: Vec::new(),
            auxiliary_strides: Vec::new(),
            sigma: witness.sigma,
            counts: witness.counts,
            joint: outcome.proof,
        };
        Endpoint { proof, point: outcome.point, main: outcome.main, prep: outcome.prep }
    }

    pub fn reduce_group<B: Backend<S>>(
        scopes: &[Self],
        backend: &B,
        rows: &[Vec<RowSources<'_, F, B::Resident>>],
        root: ByteDigest,
        witnesses: Vec<RowWitness<'_, B::Aux>>,
        member_tapes: &mut [ProtocolDriver<S>],
        tape: &mut ProtocolDriver<S>,
    ) -> Result<Vec<Endpoint>, &'static str> {
        let reductions = scopes
            .iter()
            .zip(&witnesses)
            .zip(member_tapes)
            .map(|((scope, witness), local)| {
                let reduction = scope.begin(Some(root), &witness.sigma, &witness.counts, local)?;
                bind_group_member(tape, local);
                Ok(reduction)
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        let weights = scopes
            .iter()
            .zip(&reductions)
            .map(|(scope, reduction)| scope.site_weights(reduction))
            .collect::<Vec<_>>();
        let mut inputs = scopes
            .iter()
            .zip(rows)
            .zip(&reductions)
            .zip(&witnesses)
            .zip(&weights)
            .map(|((((scope, rows), reduction), witness), weights)| {
                scope.input::<B>(rows, reduction, &witness.columns, weights.as_deref())
            })
            .collect::<Vec<_>>();
        let outcomes = backend.prove_local_auxiliary(&mut inputs, tape)?;
        drop(inputs);
        Ok(witnesses
            .into_iter()
            .zip(outcomes)
            .map(|(witness, outcome)| Self::finish_rows(Some(root), witness, outcome))
            .collect())
    }

    pub fn verify(
        &self,
        proof: &Proof,
        main: &[Vec<E>],
        prep: impl FnOnce(&[E]) -> Result<Vec<Vec<E>>, &'static str>,
        tape: &mut ProtocolDriver<S>,
    ) -> Result<Vec<E>, &'static str> {
        for (sites, counts) in
            self.sites.iter().filter(|sites| counts::needed(sites)).zip(&proof.counts)
        {
            counts::validate::<F, E>(sites, counts)?;
        }
        let root = proof.auxiliary.as_ref().map(|auxiliary| auxiliary.root);
        let reduction = self.begin(root, &proof.sigma, &proof.counts, tape)?;
        let (point, expected) = rows::verify_auxiliary_many(
            &[(self.layout.height, self.layout.degree, reduction.initial, &proof.joint)],
            tape,
        )?
        .pop()
        .unwrap();
        let inverse = proof.auxiliary.as_ref().map_or(&[][..], |a| a.values.as_slice());
        if self.endpoint(&reduction, &point, main, &prep(&point)?, inverse)? != expected {
            return Err("native row endpoint");
        }
        Ok(point)
    }
}

struct Reduction {
    mix: RowMix<E>,
    step_weight: E,
    accounts: Vec<Option<counts::Weights<E>>>,
    linear_weights: Vec<Vec<E>>,
    adjacency: Vec<(Vec<E>, Vec<E>)>,
    initial: E,
}

pub struct Endpoint {
    pub proof: Proof,
    pub point: Vec<E>,
    pub main: Vec<Vec<E>>,
    pub prep: Vec<Vec<E>>,
}

/// Main batch membership is resolved by the trusted physical geometry.
/// Only dynamically selected Prep roots require original PCS queries.
pub struct Originals {
    directory: OriginalDirectory,
}

impl Originals {
    pub fn grouped(
        mains: Vec<(ByteDigest, Vec<Dimensions>)>,
        root: ByteDigest,
        sources: &[auxiliary::SourceLayout],
        packing: NativePacking,
    ) -> Result<Self, &'static str> {
        let geometry = CompactGeometry::CORE;
        let mains = mains.into_iter().map(|(root, dims)| {
            (root, dims.into_iter().map(|d| stride_dimensions(d, 1, geometry)).collect())
        });
        let mut directory =
            OriginalDirectory::with_mains(ConfigClass::Hart, geometry, Vec::new(), mains)?;
        auxiliary::append_compact::<S>(&mut directory.context, sources, Some(packing))?;
        directory.roots.push(root);
        directory.dimensions.push(
            sources
                .iter()
                .map(|s| stride_dimensions(s.dimensions(), COEFFICIENTS, packing))
                .collect(),
        );
        Ok(Self { directory })
    }

    pub fn new(
        prep: &[(ByteDigest, Vec<Dimensions>)],
        main_root: ByteDigest,
        main: Vec<Dimensions>,
        aux: Option<ByteDigest>,
        layout: &[auxiliary::SourceLayout],
        packing: NativePacking,
    ) -> Result<Self, &'static str> {
        let geometry = packing.geometry;
        if aux.is_some() == layout.is_empty() {
            return Err("native original Aux root");
        }
        let named = prep
            .iter()
            .map(|(_, sources)| {
                sources.iter().copied().map(|d| (String::new(), d)).collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let prep = prep
            .iter()
            .zip(&named)
            .enumerate()
            .map(|(id, ((root, _), sources))| PrepOriginal {
                catalog_id: id,
                root: *root,
                sources,
                selected: (0..sources.len()).collect(),
            })
            .collect::<Vec<_>>();
        let main = main.into_iter().map(|d| stride_dimensions(d, 1, geometry)).collect::<Vec<_>>();
        let auxiliary = layout
            .iter()
            .map(auxiliary::SourceLayout::dimensions)
            .map(|d| stride_dimensions(d, COEFFICIENTS, packing))
            .collect::<Vec<_>>();
        if geometry == CompactGeometry::BUNDLE
            && (!prep.is_empty() || !bundle_fits(&main, &auxiliary))
        {
            return Err("native tail bundle capacity");
        }
        let mut directory =
            OriginalDirectory::new(ConfigClass::Hart, geometry, prep, main_root, main)?;
        auxiliary::append_compact::<S>(&mut directory.context, layout, Some(packing))?;
        if let Some(root) = aux {
            directory.roots.push(root);
            directory.dimensions.push(auxiliary);
        }
        Ok(Self { directory })
    }

    pub fn open<B: Backend<S>>(
        &self,
        suite: &S,
        backend: &B,
        tape: &mut ProtocolDriver<S>,
        batches: Vec<Batch<'_, S, B>>,
        point: &[E],
        values: &[Vec<Vec<E>>],
        storage: OpeningStorage,
    ) -> Result<OpeningProof<S>, &'static str> {
        backend.open(suite, tape, batches, point, values, &self.directory.context, storage)
    }

    pub fn verify(
        self,
        suite: &S,
        tape: &mut ProtocolDriver<S>,
        point: &[E],
        values: &[Vec<Vec<E>>],
        proof: &OpeningProof<S>,
    ) -> Result<(), &'static str> {
        let directory = self.directory;
        tape.verify_compact_batches(
            suite.pcs(),
            directory.roots,
            &directory.dimensions,
            point,
            values,
            proof,
            &directory.context,
        )
        .map_err(|_| "native Compact original authentication")
    }
}
