//! Prepared native reader catalog and capacity-based regional joins.

use super::{
    packet::{ClosedOutput, Registry},
    reader,
    unit::{Forecast, GroupRole},
};
use p3_field::PrimeField32;
use prover_core::{
    engine::{
        backend::{self, Cpu},
        cost::{DeviceRates, ExecutionTopology, StageKind, WorkVector},
    },
    protocol::{
        traits::{OpeningProof, ProverData},
        NativeCompositeApexSuite, NativeRecursiveSuite,
    },
    schema::{
        composite::{
            self, Authority, ComponentRole, PreparedCatalog, PreparedComponent, JOIN_CAPACITIES,
            MAX_FRAGMENTS, MAX_PARTS,
        },
        manifest::{physical::Header, profile::Profile, tree::Digest},
        range::Summary,
        statement::Stage,
    },
    ProofProtocol,
};
use recursion::{
    chips::machine::{VerifierProgram, VerifierRecord},
    dsl::circuit::{ExecutionPlan, Program},
    join_fragments, prepare_fragment_join,
    readers::{
        physical::RegionalRequest,
        reader::regional as region,
        recursive::{self, Verifier},
    },
    seal::{
        config::ChildOpeningProof,
        ladder::{Ladder, RecursionBackend, SealMode, FRONTIER_CAPACITY},
    },
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, OnceLock},
};

pub type Certificate = composite::Certificate<ChildOpeningProof>;
type Prep = Arc<PreparedComponent<ProverData<NativeRecursiveSuite>>>;
use recursive::{ChildWork, ProducerWork};

pub(super) struct OpenJoin<P = ProverData<NativeRecursiveSuite>> {
    prepared: Arc<PreparedComponent<P>>,
    _credit: Option<prover_core::engine::working_set::Lease>,
}

#[derive(Clone, Copy)]
pub(super) struct FragmentWork {
    pub ops: WorkVector,
    component: u16,
    bundle: bool,
    input: ChildWork,
    original_bytes: usize,
}

pub(super) struct RecordedFragment {
    component: u16,
    ports: Vec<recursion::readers::coverage::FragmentPort>,
    record: VerifierRecord,
    private: region::PrivateRows,
    storage: Option<prover_core::engine::working_set::Lease>,
}

impl RecordedFragment {
    pub(super) fn port_count(&self) -> usize {
        self.ports.len()
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct FoldJob {
    pub start: u64,
    pub end: u64,
    pub work: ProducerWork,
}

#[derive(Clone)]
pub(super) struct RequestPlan {
    pub native_order: Vec<(usize, usize, Option<usize>)>,
    pub regions: Vec<std::ops::Range<usize>>,
    pub region_work: Vec<ProducerWork>,
    pub direct: bool,
    pub folds: Vec<FoldJob>,
    pub seal_work: ProducerWork,
    pub peak: usize,
    pub deferred_regions: Vec<bool>,
}

impl RequestPlan {
    pub(super) fn cohorts(&self) -> Vec<(usize, usize)> {
        let mut cohorts =
            self.native_order.iter().map(|&(first, size, _)| (first, size)).collect::<Vec<_>>();
        cohorts.sort_unstable();
        cohorts
    }
}

#[derive(Clone, Default)]
pub(super) struct GroupChoices {
    pub candidates: [Option<GroupCandidate>; pcs::whir::paired::MAX_COMPACT_MAIN_ROOTS - 1],
    pub shared_main_follower: bool,
    pub lane: usize,
    pub single_lanes: u8,
}

#[derive(Clone, Copy)]
pub(super) struct GroupCandidate {
    pub work: FragmentWork,
    pub lanes: u8,
    pub prefetch_headroom: [usize; 2],
}

impl GroupChoices {
    pub fn lanes(&self, size: usize) -> u8 {
        if size == 1 {
            self.single_lanes
        } else {
            self.candidates[size - 2].unwrap().lanes
        }
    }
}

pub(super) fn select_native_lane(lanes: u8, preferred: usize, assigned: &[f64; 2]) -> usize {
    let other = 1 - preferred;
    if lanes & (1 << preferred) == 0
        || (lanes & (1 << other) != 0 && assigned[other] < assigned[preferred])
    {
        other
    } else {
        preferred
    }
}

pub(super) fn proof_groups(
    mut region: std::ops::Range<usize>,
    choices: &[GroupChoices],
) -> impl Iterator<Item = (usize, usize)> + '_ {
    std::iter::from_fn(move || {
        if region.is_empty() {
            return None;
        }
        let first = region.start;
        let size = (2..=region.len().min(pcs::whir::paired::MAX_COMPACT_MAIN_ROOTS))
            .rev()
            .find(|&size| {
                choices[first].candidates[size - 2].is_some()
                    && choices.get(first + size).is_none_or(|choice| !choice.shared_main_follower)
            })
            .unwrap_or(1);
        region.start += size;
        Some((first, size))
    })
}

#[derive(Clone)]
struct Subtree {
    input: ChildWork,
    output_bytes: usize,
    peak: usize,
    regions: Vec<std::ops::Range<usize>>,
    region_work: Vec<ProducerWork>,
    folds: Vec<FoldJob>,
}

struct PartitionContext<'a> {
    choices: &'a [GroupChoices],
    ladder: &'a Ladder,
    topology: ExecutionTopology,
    rates: DeviceRates,
    capacity: usize,
    early_device_bytes: usize,
}

struct ScoredPlan {
    above_target: bool,
    seconds: f64,
    size: Option<usize>,
    graph: RequestPlan,
}

// Reconsider Direct after ranking only when it uses the same regions and
// cohorts as Single. Streaming can overlap part of the extra Seal work.
fn prefer_streaming_terminal(
    candidates: &mut [ScoredPlan],
    topology: ExecutionTopology,
    rates: DeviceRates,
    available_bytes: usize,
) -> bool {
    if topology.worker_count != 1 || topology.cooperative_stage || !topology.streaming_seal {
        return false;
    }
    let eligible = |plan: &ScoredPlan| {
        plan.graph.regions.len() == 1
            && plan.graph.folds.is_empty()
            && plan.graph.peak <= available_bytes
            && plan
                .size
                .is_some_and(|bytes| bytes <= recursion::seal::proof::TARGET_SEAL_PROOF_BYTES)
            && plan.seconds.is_finite()
    };
    let Some(single) = candidates.first().filter(|plan| !plan.graph.direct && eligible(plan))
    else {
        return false;
    };
    let Some(direct_index) = candidates.iter().position(|plan| plan.graph.direct && eligible(plan))
    else {
        return false;
    };
    let direct = &candidates[direct_index];
    if direct.graph.regions != single.graph.regions
        || direct.graph.cohorts() != single.graph.cohorts()
    {
        return false;
    }
    // Paired single-device runs exposed 57–66% of the estimated increment.
    // Charge 75% of the extra Seal execution time and keep all other costs.
    const SEAL_INCREMENT_DISCOUNT: f64 = 0.25;
    let seal_seconds = |plan: &ScoredPlan| rates.price(&plan.graph.seal_work.ops).lane_exec;
    let extra_seal_seconds = seal_seconds(direct) - seal_seconds(single);
    if !extra_seal_seconds.is_finite()
        || extra_seal_seconds <= 0.0
        || direct.seconds - SEAL_INCREMENT_DISCOUNT * extra_seal_seconds >= single.seconds
    {
        return false;
    }
    // Keep Single first among compatible fallbacks.
    candidates[..=direct_index].rotate_right(1);
    true
}

struct Component {
    id: u16,
    plan: Option<Arc<ExecutionPlan>>,
}

impl Component {
    fn plan(&self) -> &Arc<ExecutionPlan> {
        self.plan.as_ref().expect("retained regional plan")
    }
}

pub(super) fn join_index(ports: usize) -> Option<usize> {
    (1..=MAX_FRAGMENTS)
        .contains(&ports)
        .then(|| JOIN_CAPACITIES.partition_point(|&capacity| capacity < ports))
}

struct Join<P = ProverData<NativeRecursiveSuite>> {
    component: Component,
    opening: OnceLock<OpenJoin<P>>,
    prepare: Mutex<()>,
}

pub(super) struct RegionRecord {
    staged: region::PreparedRegion,
    roster: Vec<u16>,
    summary: Summary,
    discovery: Option<recursive::Discovery>,
}

pub struct PreparedRegions {
    recursive: Verifier<NativeRecursiveSuite>,
    complete: Verifier<NativeCompositeApexSuite>,
    authority: Arc<Authority>,
    prepared: Vec<Prep>,
    catalog: [PreparedCatalog<ProverData<NativeRecursiveSuite>>; 2],
    readers: BTreeMap<Profile, Component>,
    shared_readers: BTreeMap<(GroupRole, usize), Component>,
    joins: [Vec<Join>; 2],
    entry_pc: u32,
    sources: recursive::SourceCatalog,
    budget: Option<Arc<prover_core::engine::working_set::WorkingSet>>,
    _prepared_storage: Vec<prover_core::engine::working_set::Lease>,
}

impl PreparedRegions {
    pub fn prepare(
        registry: &Registry,
        retention: super::application::RetentionMode,
    ) -> Result<(Arc<Authority>, Option<Self>), String> {
        let proving = retention.keeps_prover();
        prover_core::schema::compression::Layout::prepare();
        let budget = registry.cpu.working_set.clone();
        let mut recursive = region::machine(NativeRecursiveSuite::default(), region::CONTEXTS);
        recursive.set_working_set(budget.clone())?;
        let mut complete = region::machine(NativeCompositeApexSuite::default(), region::CONTEXTS);
        complete.set_working_set(budget.clone())?;
        let mut prepared_storage = Vec::new();
        let entry_pc = registry.key(Profile::Cpu).pc_start.as_canonical_u32();
        let empty = VerifierProgram::for_arithmetic(Arc::new(Program::default()));
        let mut prepared = vec![Arc::new(region::prepare_component(
            &recursive,
            ComponentRole::Common,
            &empty,
            None,
            true,
        )?)];
        let reserve = |part: &PreparedComponent<ProverData<NativeRecursiveSuite>>| -> Result<Option<_>, String> {
            Ok(budget.as_ref().map(|b| b.reserve(part.matrix_bytes(), "regional prepared original")).transpose()?)
        };
        prepared_storage.extend(reserve(&prepared[0])?);
        let mut insert = |role, program: Arc<Program>, tape| -> Result<Component, String> {
            let id = prepared.len() as u16;
            if let Some(budget) = budget.as_ref().filter(|_| proving) {
                prepared_storage.push(budget.reserve(
                    ExecutionPlan::activation_bytes(&program, &tape),
                    "regional exact plan",
                )?);
            }
            let plan = proving.then(|| Arc::new(ExecutionPlan::new(Arc::clone(&program), tape)));
            let program = VerifierProgram::for_arithmetic(program);
            let part = region::prepare_component(
                &recursive,
                role,
                &program,
                Some(&prepared[0].key),
                proving || !matches!(role, ComponentRole::Join { .. }),
            )?;
            prepared_storage.extend(reserve(&part)?);
            prepared.push(Arc::new(part));
            Ok(Component { id, plan })
        };
        let mut readers = BTreeMap::new();
        for profile in Profile::ALL.into_iter().chain([Profile::TailBundle]) {
            let fragment = reader::compile_member(registry, profile)
                .map_err(|error| format!("native reader geometry {profile:?}: {error}"))?;
            readers.insert(
                profile,
                insert(
                    ComponentRole::Fragment { profile: profile as u8 },
                    fragment.program,
                    fragment.tape,
                )?,
            );
        }
        let mut shared_readers = BTreeMap::new();
        let uniform_groups = Profile::ALL.into_iter().flat_map(|profile| {
            (2..=super::unit::max_shared_members(profile))
                .map(move |members| (GroupRole::Uniform(profile), members))
        });
        for (role, members) in uniform_groups.chain([(GroupRole::HighByte, 2)]) {
            let fragment = reader::compile_group(registry, role, members)
                .map_err(|error| format!("native group geometry {role:?}/{members}: {error}"))?;
            shared_readers.insert(
                (role, members),
                insert(
                    ComponentRole::SharedFragment {
                        profile: role.catalog_tag(),
                        members: members as u8,
                    },
                    fragment.program,
                    fragment.tape,
                )?,
            );
        }
        let catalog_size = 1 + readers.len() + shared_readers.len();
        let mut joins = [Vec::new(), Vec::new()];
        let header = reader::geometry_header(registry, Profile::Cpu, 1);
        let request = RegionalRequest::from_geometry(&header)?;
        for (i, complete_stage) in [false, true].into_iter().enumerate() {
            for capacity in JOIN_CAPACITIES {
                let compiled = prepare_fragment_join(
                    capacity,
                    registry.application,
                    entry_pc,
                    &request,
                    complete_stage,
                )?;
                let component = insert(
                    ComponentRole::Join { fragments: capacity as u8, complete: complete_stage },
                    compiled.program,
                    compiled.tape,
                )?;
                joins[i].push(Join {
                    component,
                    opening: OnceLock::new(),
                    prepare: Mutex::new(()),
                });
            }
        }
        let hot = [
            Profile::Cpu,
            Profile::RamOrigin,
            Profile::SortedRam,
            Profile::Bitwise,
            Profile::WideHigh,
            Profile::ByteMem,
            Profile::Shift,
            Profile::Mul,
            Profile::Program,
            Profile::Image,
            Profile::Byte,
            Profile::KeccakRounds,
            Profile::ShaExtendRounds,
            Profile::ShaCompressRounds,
            Profile::KeccakSponge,
            Profile::Shift256,
            Profile::TailBundle,
            Profile::ReverseCopy32,
            Profile::MemcpyStream,
            Profile::Copy32,
            Profile::StoreU32Zext256,
            Profile::ProjectedDivRem,
            Profile::ShortReverse,
            Profile::ShortMulLo,
            Profile::ShortShift,
            Profile::MemsetZero,
            Profile::Jumpdest,
            Profile::InputWords,
            Profile::DivRem,
            Profile::Uint256MulLo,
            Profile::BnDouble,
            Profile::Swap256,
            Profile::AddSubCmp256,
            Profile::EqIsZero256,
            Profile::Uint256DivRem,
            Profile::K1Recover,
            Profile::RlpBranchScan,
        ]
        .map(|profile| readers[&profile].id as usize)
        .into_iter()
        .chain(shared_readers.values().map(|reader| reader.id as usize))
        .collect::<Vec<_>>();
        let prepare_catalog = |hot_directory| {
            PreparedCatalog::prepare(
                recursive.config(),
                prepared[..catalog_size]
                    .iter()
                    .enumerate()
                    .filter(|(id, _)| (*id == 0 || hot.contains(id)) == hot_directory),
                proving,
            )
        };
        let [(hot_key, hot), (cold_key, cold)] = [prepare_catalog(true), prepare_catalog(false)];
        let authority = Arc::new(Authority {
            application: registry.application,
            registry: recursive::Registry::new(&recursive)?.identity(),
            shared: region::shared(&recursive),
            common: prepared[0].key.clone(),
            catalog: prepared[1..].iter().map(|p| p.key.clone()).collect(),
            catalog_prep: Some([hot_key, cold_key]),
        });
        if !proving {
            return Ok((authority, None));
        }
        let catalog =
            [hot.expect("retained hot catalogue"), cold.expect("retained cold catalogue")];
        if let Some(budget) = &budget {
            use pcs::whir::{MlPCS, PairedBatchKind};
            use prover_core::ProofProtocol;
            let options =
                recursive.config().batch_commit_options(PairedBatchKind::Preprocessed, None);
            for directory in &catalog {
                let dims = directory.key.sources.iter().map(|(_, d)| *d).collect::<Vec<_>>();
                let stored = directory
                    .matrices
                    .iter()
                    .map(|m| {
                        (m.main.values.capacity() + m.cached_padding_row.capacity())
                            * size_of::<prover_core::protocol::Val>()
                    })
                    .sum::<usize>();
                let retained = recursive.config().pcs().retained_memory_need(&dims, options)?;
                prepared_storage.push(budget.reserve(stored + retained, "regional CatalogPrep")?);
            }
        }
        let sources = recursive::SourceCatalog::for_machine(&recursive, Vec::new(), Vec::new());
        let regions = Self {
            recursive,
            complete,
            authority: Arc::clone(&authority),
            prepared,
            catalog,
            readers,
            shared_readers,
            joins,
            entry_pc,
            sources,
            budget,
            _prepared_storage: prepared_storage,
        };
        Ok((authority, Some(regions)))
    }

    pub fn authority(&self) -> &Authority {
        &self.authority
    }
    pub(super) fn catalog_matrices(
        &self,
    ) -> impl Iterator<Item = &prover_core::engine::backend::OriginalMatrix> {
        self.catalog.iter().flat_map(|directory| &directory.matrices)
    }
    pub fn terminal_programs(
        &self,
    ) -> Vec<(&prover_core::ir::program::Program<prover_core::protocol::Challenge>, bool)> {
        let mut out = Vec::new();
        for chip in self.recursive.chips.iter().chain(&self.complete.chips) {
            out.push((chip.terminal_program(), false));
            out.push((chip.terminal_program(), true));
        }
        out
    }

    pub(super) fn estimate_fragment(
        &self,
        registry: &Registry,
        profile: Profile,
        facts: &super::unit::NativeCommitFacts,
        members: &[super::unit::TailMember],
        was_retained: bool,
    ) -> Result<FragmentWork, String> {
        let shape = facts.names.iter().map(String::as_str).zip(facts.heights.iter().copied());
        self.estimate_geometry(registry, profile, shape, members, was_retained, Forecast::Schedule)
    }

    /// Arithmetic/Main geometry is owned by the same shape builders as the
    /// committed sources. The reader costs each real Compact context once.
    fn estimate_geometry<'a>(
        &self,
        registry: &Registry,
        profile: Profile,
        mut shape: impl ExactSizeIterator<Item = (&'a str, usize)>,
        members: &[super::unit::TailMember],
        was_retained: bool,
        usage: Forecast,
    ) -> Result<FragmentWork, String> {
        use pcs::whir::{paired::CompactGeometry, PairedBatchKind};
        let reader = self.readers.get(&profile).ok_or("unprepared native fragment")?;
        let bundle = profile == Profile::TailBundle;
        let geometry = if bundle { CompactGeometry::BUNDLE } else { CompactGeometry::CORE };
        let mut ops = WorkVector::new(StageKind::NativeClose);
        let (batches, degree, height, accounts) = if bundle {
            let mut main = Vec::new();
            let mut auxiliary = Vec::new();
            let mut degree = 0;
            let mut height = 0;
            let mut accounts = 0;
            for (member, source) in members.iter().zip(shape) {
                let member =
                    registry.forecast_shard(member.profile, &mut [source], geometry, usage)?;
                ops.row_ops += member.row_ops;
                for (kind, dims) in member.batches {
                    match kind {
                        PairedBatchKind::Main => main.extend(dims),
                        PairedBatchKind::P => auxiliary.extend(dims),
                        PairedBatchKind::Preprocessed => {
                            return Err("tail forecast Prep geometry".into())
                        }
                    }
                }
                degree = degree.max(member.degree);
                height = height.max(member.log_height);
                accounts += usize::from(member.counted);
            }
            let mut batches = vec![(PairedBatchKind::Main, main)];
            if !auxiliary.is_empty() {
                batches.push((PairedBatchKind::P, auxiliary));
            }
            (batches, degree, height, accounts)
        } else {
            let source = if shape.len() == 1 {
                registry.forecast_shard(profile, &mut [shape.next().unwrap()], geometry, usage)?
            } else {
                registry.forecast_shard(profile, &mut shape.collect::<Vec<_>>(), geometry, usage)?
            };
            ops.row_ops = source.row_ops;
            (source.batches, source.degree, source.log_height, usize::from(source.counted))
        };
        let observations =
            22 + registry.descriptor_fields(profile) + 2 + 17 + 5 * (3 + degree * height);
        let samples = 5 * (5 + 2 * height);
        let flushes = 4 + height;
        self.estimate_opening(
            registry,
            reader.id,
            profile,
            geometry,
            &batches,
            observations,
            samples,
            flushes,
            accounts,
            degree * height,
            was_retained,
            ops,
        )
    }

    pub(super) fn estimate_group(
        &self,
        registry: &Registry,
        role: GroupRole,
        shapes: &[(&str, usize)],
    ) -> Result<FragmentWork, String> {
        use pcs::whir::{paired::CompactGeometry, PairedBatchKind};
        let geometry = CompactGeometry::CORE;
        let reader =
            self.shared_readers.get(&(role, shapes.len())).ok_or("unprepared shared reader")?;
        let profiles = role.profiles(shapes.len()).ok_or("shared forecast profiles")?;
        let first_profile = profiles[0];
        let mut batches = Vec::new();
        let mut auxiliary = Vec::new();
        let mut degree_height = 0;
        let mut max_height = 0;
        let mut observations = 40 + registry.descriptor_fields(first_profile) + 12 * shapes.len();
        let mut samples = 0;
        let mut flushes = 4;
        let mut accounts = 0;
        let mut ops = WorkVector::new(StageKind::NativeClose);
        for (&shape, profile) in shapes.iter().zip(profiles) {
            let member =
                registry.forecast_shard(profile, &mut [shape], geometry, Forecast::Schedule)?;
            ops.row_ops += member.row_ops;
            for (kind, dims) in member.batches {
                if kind == PairedBatchKind::P {
                    auxiliary.extend(dims);
                } else if profile == Profile::SortedRam {
                    if batches.is_empty() {
                        batches.push((kind, Vec::new()));
                    }
                    batches[0].1.extend(dims);
                } else {
                    batches.push((kind, dims));
                }
            }
            let (degree, height) = (member.degree, member.log_height);
            max_height = max_height.max(height);
            degree_height += degree * height;
            // Each member retains its own row endpoint and local transcript.
            // Only the opening transcript and the P and IOPP trees are shared.
            observations +=
                24 + 2 * registry.descriptor_fields(profile) + 5 * (3 + degree * height);
            samples += 5 * (7 + 2 * height);
            flushes += 6 + height;
            accounts += usize::from(member.counted);
        }
        batches.push((PairedBatchKind::P, auxiliary));
        flushes += max_height;
        self.estimate_opening(
            registry,
            reader.id,
            first_profile,
            geometry,
            &batches,
            observations,
            samples,
            flushes,
            accounts,
            degree_height,
            true,
            ops,
        )
    }

    fn estimate_opening(
        &self,
        registry: &Registry,
        component: u16,
        profile: Profile,
        geometry: pcs::whir::paired::CompactGeometry,
        batches: &[(pcs::whir::PairedBatchKind, Vec<p3_matrix::Dimensions>)],
        mut observations: usize,
        mut samples: usize,
        mut flushes: usize,
        accounts: usize,
        degree_height: usize,
        was_retained: bool,
        mut ops: WorkVector,
    ) -> Result<FragmentWork, String> {
        use pcs::whir::{paired::CompactTranscriptLayout, MlCommitOptions, MlPCS, PairedBatchKind};
        use prover_core::protocol::{protocol_config, ConfigClass};
        let pcs = registry.cpu.machine.config().pcs();
        let mut work = pcs::whir::mlpcs::CpuPcsWork::default();
        let mut auxiliary_leaf_tiles = 0;
        let mut columns = 0;
        let mut sources = 0;
        let mut aux_sources = 0;
        let options = batches
            .iter()
            .map(|(kind, dims)| {
                (dims.as_slice(), MlCommitOptions::paired_with_geometry(*kind, geometry))
            })
            .collect::<Vec<_>>();
        for ((kind, dimensions), (_, options)) in batches.iter().zip(&options) {
            let batch = pcs.cpu_batch_work(dimensions, *options)?;
            if *kind == PairedBatchKind::P || (*kind == PairedBatchKind::Main && !was_retained) {
                ops.add_pcs(&batch);
            }
            let width = dimensions.iter().map(|d| d.width).sum::<usize>();
            let coeffs = if *kind == PairedBatchKind::P {
                auxiliary_leaf_tiles += recursive::auxiliary_leaf_tiles(&batch);
                aux_sources += dimensions.len();
                prover_core::engine::auxiliary::COEFFICIENTS
            } else {
                1
            };
            columns += width / coeffs;
            sources += dimensions.len();
            work.add(&batch);
        }
        let physical_height = work.height;
        let iopp = pcs.cpu_iopp_work(physical_height, true)?;
        ops.add_opening(&iopp);
        work.add(&iopp);
        let cfg = protocol_config().stage(ConfigClass::Hart);
        let queries = cfg.num_queries;
        let schedule = CompactTranscriptLayout::with_geometry(
            columns,
            physical_height,
            queries,
            geometry,
            cfg.grinding_bits_folding != 0,
        )
        .map_err(|_| "native shard Compact transcript inventory")?;
        let folding_work = schedule.rounds.iter().filter(|r| r.pow_offset.is_some()).count();
        let opening_samples = 5
            * (geometry.prefix_bits()
                + pcs::whir::paired::COMPACT_BATCH_EQ_BITS
                + schedule.rounds.len())
            + queries
            + 4
            + folding_work;
        observations += schedule.end_offset - opening_samples + 4 * aux_sources;
        samples += opening_samples;
        flushes += schedule.rounds.len() + schedule.roots.len() + folding_work;
        if accounts != 0 {
            let fields = 2 * prover_core::schema::summary::ACCOUNT_COUNT + 1;
            observations += accounts * 5 * (2 + 4 * fields);
            samples += accounts * 5 * (fields + 1);
            flushes += accounts;
        }
        let transcript_fields = observations + samples;
        let transcript_parents = (4 * observations + 32 * flushes) / 1024;
        let (parents, results) =
            prover_core::protocol::blake3::tree_work(work.reader_leaves.iter().copied());
        let input = recursive::ChildWork {
            parents: parents + transcript_parents,
            merkle_results: results,
            transcript_results: transcript_parents.min(flushes),
            leaf: work.leaf,
            node: work.nodes,
            opened: work.opened,
            leaf_units: work.leaf_units,
            auxiliary_leaf_tiles,
            columns,
            sources,
            transcript_fields,
            transcript_flush_work: observations.div_ceil(16) + 2 * flushes + samples.div_ceil(8),
            queries,
            rounds: schedule.roots.len(),
            children: 1,
            flushes,
            preparation_rows: work.preparation_rows,
            grouped_rows: work.grouped_rows,
            terminal_rows: recursive::compact_terminal_rows(physical_height),
            ..Default::default()
        };
        let original_bytes = pcs.compact_group_output_need(&options)?
            + (columns + degree_height) * size_of::<prover_core::protocol::Challenge>()
            + (64 << 10);
        ops.sync_rounds = (degree_height + schedule.rounds.len()) as u32;
        ops.host_hash_work = input.hash_work() as u64;
        ops.host_opened = input.opened as u64;
        Ok(FragmentWork {
            ops,
            component,
            bundle: profile == Profile::TailBundle,
            input,
            original_bytes,
        })
    }

    pub(super) fn admits_native(
        &self,
        registry: &Registry,
        profile: Profile,
        members: &[&[(String, usize)]],
        offloaded_codewords: bool,
    ) -> bool {
        let [shape] = members else {
            return false;
        };
        let shape = shape.iter().map(|(name, h)| (name.as_str(), *h));
        self.estimate_geometry(registry, profile, shape, &[], false, Forecast::Reader)
            .is_ok_and(|fragment| self.forecast(&[fragment], false, offloaded_codewords).is_ok())
    }

    fn forecast(
        &self,
        fragments: &[FragmentWork],
        complete: bool,
        offloaded_codewords: bool,
    ) -> Result<ProducerWork, &'static str> {
        if complete {
            self.forecast_for(fragments, Stage::Apex, self.complete.config(), offloaded_codewords)
        } else {
            self.forecast_for(
                fragments,
                Stage::Bridge,
                self.recursive.config(),
                offloaded_codewords,
            )
        }
    }

    fn forecast_for<S: ProofProtocol>(
        &self,
        fragments: &[FragmentWork],
        role: Stage,
        config: &S,
        offloaded_codewords: bool,
    ) -> Result<ProducerWork, &'static str> {
        use pcs::whir::{MlPCS, PairedBatchKind, PairedBatchLayout};
        use prover_core::{protocol::protocol_config, schema::compression::Layout};
        let pcs = config.pcs();
        let role_for =
            |fragment: &FragmentWork| self.prepared[fragment.component as usize].key.role;
        let ports =
            fragments.iter().map(|fragment| role_for(fragment).fragment_ports()).sum::<usize>();
        if fragments.len() >= MAX_PARTS || !(1..=MAX_FRAGMENTS).contains(&ports) {
            return Err("regional forecast roster or port capacity");
        }
        let join =
            self.joins[usize::from(role.complete())][join_index(ports).unwrap()].component.id;
        let join_key = &self.prepared[join as usize].key;
        let mut shapes = std::collections::BTreeMap::<&str, usize>::new();
        let mut total = recursive::ChildWork::default();
        for fragment in fragments {
            total.add(fragment.input);
            let key = &self.prepared[fragment.component as usize].key;
            for (name, d) in key
                .prep
                .iter()
                .chain(key.common_prep.iter().map(|&i| &self.prepared[0].key.prep[i]))
            {
                *shapes.entry(name.as_str()).or_default() += d.height;
            }
        }
        for (name, d) in &join_key.prep {
            *shapes.entry(name).or_default() += d.height;
        }
        let sources = &self.sources;
        use prover_core::ir::air::BridgeGeometry;
        let geometry = |name: &str| sources.identity(name).and_then(|chip| chip.bridge_geometry());
        for (name, d) in &self.prepared[0].key.prep {
            if geometry(name).is_none() {
                shapes.insert(name, d.height);
            }
        }
        let dynamic = |name: &str, chip: &prover_core::ir::air::ChipIdentity| {
            let keyed = shapes.get(name).copied().unwrap_or(0);
            let dynamic = if let Some(bundle_geometry) = chip.bridge_geometry() {
                fragments
                    .iter()
                    .map(|fragment| {
                        let fits = match bundle_geometry {
                            BridgeGeometry::Shared => true,
                            BridgeGeometry::Original => !fragment.bundle,
                            BridgeGeometry::Bundle => fragment.bundle,
                        };
                        let rows =
                            if fits { recursive::forecast_rows(chip, fragment.input) } else { 0 };
                        if rows == 0 {
                            0
                        } else {
                            rows.next_power_of_two()
                        }
                    })
                    .sum::<usize>()
            } else {
                recursive::forecast_rows(chip, total)
            };
            keyed.max(dynamic)
        };
        let live = recursive::forecast_compression(total);
        let roster =
            fragments.iter().map(|f| f.component).chain(std::iter::once(join)).collect::<Vec<_>>();
        let prep = self
            .authority
            .original_prep(&roster)?
            .map(|(_, _, sources)| sources.iter().map(|(_, d)| *d).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let prep_dims = prep.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let budget = self.budget.as_ref().map_or(usize::MAX, |b| b.packet_limit());
        let cfg = protocol_config().stage(role.class());
        let geometry = S::compact_geometry();
        let price = |bound: [usize; prover_core::schema::compression::NAMES.len()]| {
            let admitted = sources.forecast_shapes_with_compression(bound, dynamic);
            let inventory = sources.inventory(&admitted, role)?;
            let mut blocks = 0;
            let mut pool_workspace = 0;
            let mut pool_output_row = 0;
            for (kind, dims) in [
                (PairedBatchKind::Main, &inventory.main),
                (PairedBatchKind::P, &inventory.auxiliary),
            ] {
                let pooled = PairedBatchLayout::with_geometry(kind, dims, geometry)
                    .map_err(|_| "regional forecast Compact layout")?
                    .physical_dimensions();
                let mut separate = Vec::with_capacity(dims.len());
                for dim in dims {
                    let single =
                        PairedBatchLayout::with_geometry(kind, std::slice::from_ref(dim), geometry)
                            .map_err(|_| "regional forecast source layout")?;
                    blocks += single.pools().iter().map(|pool| pool.blocks).sum::<usize>();
                    separate.extend(single.physical_dimensions());
                }
                let encoded_fields = |dims: &[p3_matrix::Dimensions]| {
                    dims.iter().map(|d| (d.width * d.height) << cfg.log_blowup).sum::<usize>()
                };
                let query_row = |dims: &[p3_matrix::Dimensions]| {
                    dims.iter()
                        .map(|d| d.width * size_of::<recursion::seal::config::F>() + 64)
                        .sum::<usize>()
                };
                // Componentwise height maxima can merge pools that are separate
                // in the real shape. Bound codewords and local twiddle tables per
                // source. The single mixed digest pyramid is already priced by
                // maximum height, and the existing fixed margin covers layouts.
                let codewords = encoded_fields(&separate) - encoded_fields(&pooled);
                let twiddles = separate.iter().map(|d| d.height << cfg.log_blowup).sum::<usize>();
                if !offloaded_codewords {
                    pool_workspace +=
                        (codewords + twiddles) * size_of::<recursion::seal::config::F>();
                }
                pool_output_row += query_row(&separate) - query_row(&pooled);
            }
            let [workspace, _, _, _, _, wide_algebra] =
                inventory.workspace_for(config, &prep_dims, offloaded_codewords)?;
            let workspace = workspace + pool_workspace;
            let output_bytes = inventory.compact_output_for(config, &prep_dims)?
                + 2 * cfg.num_queries * pool_output_row;
            let prep_opts = config.batch_commit_options(PairedBatchKind::Preprocessed, None);
            let join_workspace = pcs.cpu_commit_memory_need(&prep[1], prep_opts)?;
            let workspace = workspace + join_workspace + 2 * total.record_bytes;
            if workspace + output_bytes > budget {
                return Err("stable regional finishing capacity");
            }
            let main_opts = config.batch_commit_options(PairedBatchKind::Main, None);
            let aux_opts = config.batch_commit_options(PairedBatchKind::P, None);
            let mut read = pcs.cpu_batch_work(&inventory.main, main_opts)?;
            let main_fields = read.encoded_fields;
            let mut ops = WorkVector::new(if role == Stage::Apex {
                StageKind::DirectBridge
            } else {
                StageKind::Bridge
            });
            ops.add_pcs(&read);
            for &dims in &prep_dims {
                blocks +=
                    PairedBatchLayout::with_geometry(PairedBatchKind::Preprocessed, dims, geometry)
                        .map_err(|_| "regional forecast Prep layout")?
                        .pools()
                        .iter()
                        .map(|p| p.blocks)
                        .sum::<usize>();
                read.add(&pcs.cpu_batch_work(dims, prep_opts)?);
            }
            if blocks > pcs::whir::paired::COMPACT_BATCH_BLOCKS {
                return Err("regional forecast Compact batching");
            }
            let auxiliary = pcs.cpu_batch_work(&inventory.auxiliary, aux_opts)?;
            read.add(&auxiliary);
            let height = read.height;
            let iopp = pcs.cpu_iopp_work(height, true)?;
            ops.add_pcs(&auxiliary);
            ops.add_opening(&iopp);
            read.add(&iopp);
            let queries = cfg.num_queries;
            let columns = prep_dims
                .iter()
                .flat_map(|&d| d)
                .chain(&inventory.main)
                .map(|d| d.width)
                .sum::<usize>()
                + inventory.auxiliary.iter().map(|d| d.width / 5).sum::<usize>();
            let row_rounds = inventory.height;
            let transcript_fields = 5 * columns
                + 5 * (inventory.phase.auxiliary_degree + 2) * row_rounds
                + 4 * inventory.auxiliary.len()
                + 128 * height
                + 8 * queries;
            let (parents, results) =
                prover_core::protocol::blake3::tree_work(read.reader_leaves.iter().copied());
            let flushes = row_rounds + height + queries + 7;
            let transcript_parents = (4 * transcript_fields + 32 * flushes) / 1024;
            let next = recursive::ChildWork {
                parents: parents + transcript_parents,
                merkle_results: results,
                transcript_results: transcript_parents.min(flushes),
                leaf: read.leaf,
                node: read.nodes,
                opened: read.opened,
                leaf_units: read.leaf_units,
                auxiliary_leaf_tiles: recursive::auxiliary_leaf_tiles(&auxiliary),
                columns,
                sources: prep_dims.iter().map(|d| d.len()).sum::<usize>()
                    + inventory.main.len()
                    + inventory.auxiliary.len(),
                transcript_fields,
                transcript_flush_work: transcript_fields.div_ceil(16) + 2 * flushes,
                queries,
                rounds: height.saturating_sub(6).div_ceil(3),
                flushes,
                preparation_rows: read.preparation_rows,
                grouped_rows: read.grouped_rows,
                terminal_rows: recursive::compact_terminal_rows(height),
                children: 1,
                ..Default::default()
            };
            ops.row_ops = inventory.phase.row_ops as u64;
            ops.sync_rounds = (row_rounds + height.saturating_sub(cfg.log_final_poly_len)) as u32;
            ops.host_hash_work = total.hash_work() as u64;
            ops.host_opened = total.opened as u64;
            let overlap_bytes = wide_algebra
                + 4 * (main_fields + auxiliary.encoded_fields)
                + 64 * read.writer_leaves.iter().map(|&(_, leaves)| leaves).max().unwrap_or(0);
            Ok(ProducerWork {
                ops,
                overlap_bytes,
                workspace,
                output_bytes,
                next,
                predicted_seal_bytes: None,
                seal_size_upper_bound: None,
            })
        };
        let envelope = Layout::envelope(live, false);
        let admitted = price(envelope).or_else(|reason| {
            Layout::reachable(live, false)
                .filter(|&layout| layout != envelope)
                .filter_map(|layout| price(layout).ok())
                .max_by_key(|work| work.workspace + work.output_bytes)
                .ok_or(reason)
        })?;
        // The head, tail and remainder maxima can come from different tables.
        // Retain their capacity bounds and price the one table the writer will use
        // at this estimate of the number of live compressions.
        let physical = Layout::new(live, false).heights;
        if physical != envelope {
            if let Ok(nominal) = price(physical) {
                return Ok(ProducerWork { ops: nominal.ops, ..admitted });
            }
        }
        Ok(admitted)
    }

    pub(super) fn pack_fragment_work(
        &self,
        fragments: &[FragmentWork],
        start: usize,
        choices: &[GroupChoices],
    ) -> Vec<FragmentWork> {
        proof_groups(start..start + fragments.len(), choices)
            .map(|(at, size)| {
                if size == 1 {
                    fragments[at - start]
                } else {
                    choices[at].candidates[size - 2].unwrap().work
                }
            })
            .collect()
    }

    fn subtree(
        &self,
        fragments: &[FragmentWork],
        start: usize,
        max_regions: usize,
        context: &PartitionContext<'_>,
    ) -> [Vec<Subtree>; FRONTIER_CAPACITY] {
        let end = start + fragments.len();
        let choices = context.choices;
        let mut results: [Vec<Subtree>; FRONTIER_CAPACITY] = std::array::from_fn(|_| Vec::new());
        if choices[start].shared_main_follower
            || choices.get(end).is_some_and(|choice| choice.shared_main_follower)
        {
            return results;
        }
        let offloaded = context.topology.device_offloaded_codewords;
        if fragments.len() <= MAX_FRAGMENTS {
            let packed = self.pack_fragment_work(fragments, start, choices);
            if let Ok(work) = self.forecast(&packed, false, offloaded) {
                let originals = packed.iter().map(|f| f.original_bytes).sum::<usize>();
                let peak = originals + work.workspace + work.output_bytes;
                if peak <= context.capacity {
                    results[0].push(Subtree {
                        input: work.next,
                        output_bytes: work.output_bytes,
                        peak,
                        regions: std::iter::once(start..end).collect(),
                        region_work: vec![work],
                        folds: Vec::new(),
                    });
                }
            }
        }
        if fragments.len() <= 1 || max_regions <= 1 {
            return results;
        }
        let split = prover_core::schema::manifest::physical::left_count(fragments.len());
        let (left, right) = fragments.split_at(split);
        let left_min = left.len().div_ceil(MAX_FRAGMENTS);
        let right_min = right.len().div_ceil(MAX_FRAGMENTS);
        if left_min + right_min > max_regions {
            return results;
        }
        let left = self.subtree(left, start, max_regions - right_min, context);
        let right = self.subtree(right, start + split, max_regions - left_min, context);
        for (i, left) in left.iter().enumerate() {
            for (j, right) in right.iter().enumerate().take(FRONTIER_CAPACITY - i - 1) {
                for l in left {
                    for r in right {
                        if l.regions.len() + r.regions.len() > max_regions {
                            continue;
                        }
                        let mut input = l.input;
                        input.add(r.input);
                        let output_bytes = l.output_bytes + r.output_bytes;
                        let peak = if context.topology.worker_count > 1 {
                            l.peak + r.peak
                        } else {
                            l.peak.max(l.output_bytes + r.peak)
                        }
                        .max(output_bytes);
                        if peak > context.capacity {
                            continue;
                        }
                        let plan = Subtree {
                            input,
                            output_bytes,
                            peak,
                            regions: l.regions.iter().chain(&r.regions).cloned().collect(),
                            region_work: l
                                .region_work
                                .iter()
                                .chain(&r.region_work)
                                .copied()
                                .collect(),
                            folds: l.folds.iter().chain(&r.folds).copied().collect(),
                        };
                        if i == 0 && j == 0 {
                            if let Ok(work) = context.ladder.fold_work(input, offloaded) {
                                let peak =
                                    peak.max(output_bytes + work.workspace + work.output_bytes);
                                if peak <= context.capacity {
                                    let mut folded = plan.clone();
                                    folded.input = work.next;
                                    folded.output_bytes = work.output_bytes;
                                    folded.peak = peak;
                                    folded.folds.push(FoldJob {
                                        start: start as u64,
                                        end: end as u64,
                                        work,
                                    });
                                    results[0].push(folded);
                                }
                            }
                        }
                        results[i + j + 1].push(plan);
                    }
                }
            }
        }
        let prune_bucket = |bucket: &mut Vec<Subtree>| {
            if bucket.len() <= 4 {
                return;
            }
            const MAX_PER_SHAPE: usize = 4;
            let ops_cost = |subtree: &Subtree| -> f64 {
                subtree
                    .region_work
                    .iter()
                    .map(|work| context.rates.price(&work.ops).lane_exec)
                    .chain(
                        subtree
                            .folds
                            .iter()
                            .map(|fold| context.rates.price(&fold.work.ops).lane_exec),
                    )
                    .sum()
            };
            let mut by_shape = BTreeMap::<(usize, usize), Vec<(f64, Subtree)>>::new();
            for subtree in bucket.drain(..) {
                let cost = ops_cost(&subtree);
                by_shape
                    .entry((subtree.regions.len(), subtree.folds.len()))
                    .or_default()
                    .push((cost, subtree));
            }
            for (_, mut entries) in by_shape {
                entries.sort_by(|(cost_a, a), (cost_b, b)| {
                    cost_a.total_cmp(cost_b).then_with(|| a.peak.cmp(&b.peak))
                });
                let mut kept = Vec::<(f64, Subtree)>::new();
                for (cost, candidate) in entries {
                    let dominated = kept.iter().any(|(_, best)| {
                        best.peak <= candidate.peak && best.output_bytes <= candidate.output_bytes
                    });
                    if !dominated {
                        kept.push((cost, candidate));
                        if kept.len() >= MAX_PER_SHAPE {
                            break;
                        }
                    }
                }
                bucket.extend(kept.into_iter().map(|(_, subtree)| subtree));
            }
        };
        for bucket in &mut results {
            prune_bucket(bucket);
        }
        results
    }

    fn score(
        &self,
        mut graph: RequestPlan,
        fragments: &[FragmentWork],
        context: &PartitionContext<'_>,
        apex: Option<ProducerWork>,
    ) -> ScoredPlan {
        use crate::pipeline::schedule::{NativeJob, Region, TimelineSimulator};
        use pcs::whir::{MlPCS, PairedBatchKind};

        let rates = context.rates;
        let choices = context.choices;
        let config = self.recursive.config();
        let mut join_times = BTreeMap::new();
        graph.deferred_regions = graph
            .region_work
            .iter()
            .map(|work| {
                context.topology.cooperative_stage
                    && work.overlap_bytes > context.early_device_bytes
            })
            .collect();
        let mut regions = graph
            .regions
            .iter()
            .zip(&graph.region_work)
            .enumerate()
            .map(|(region_index, (span, work))| {
                let mut native = proof_groups(span.clone(), choices)
                    .map(|(first, members)| {
                        let ops = if members == 1 {
                            fragments[first].ops
                        } else {
                            choices[first].candidates[members - 2].unwrap().work.ops
                        };
                        NativeJob {
                            first,
                            members,
                            preferred: choices[first].lane,
                            lanes: choices[first].lanes(members),
                            cost: rates.price(&ops),
                        }
                    })
                    .collect::<Vec<_>>();
                native.sort_by(|left, right| {
                    let total = |job: &NativeJob| job.cost.lane_exec + job.cost.host_prep;
                    total(right).total_cmp(&total(left))
                });

                let index = join_index(span.len()).expect("admitted Region arity");
                let join_ready = *join_times.entry(index).or_insert_with(|| {
                    if self.join_cached(index, graph.direct) {
                        return 0.0;
                    }
                    let component = &self.joins[usize::from(graph.direct)][index].component;
                    let key = &self.prepared[component.id as usize].key;
                    let dims = key.prep.iter().map(|(_, d)| *d).collect::<Vec<_>>();
                    let options = config.batch_commit_options(PairedBatchKind::Preprocessed, None);
                    let mut ops = WorkVector::new(StageKind::Manifest);
                    ops.add_pcs(
                        &config
                            .pcs()
                            .cpu_batch_work(&dims, options)
                            .expect("admitted Join Prep geometry"),
                    );
                    DeviceRates::cpu().price(&ops).lane_exec
                });
                Region {
                    span: span.clone(),
                    native,
                    join_ready,
                    cost: rates.price(&work.ops),
                    wait_native: graph.deferred_regions[region_index],
                }
            })
            .collect::<Vec<_>>();
        let timeline = TimelineSimulator::new(context.topology);
        let dispatch = timeline.dispatch(&regions);
        timeline.place_native(&mut regions, &dispatch);
        let folds = graph
            .folds
            .iter()
            .map(|fold| (fold.start as usize..fold.end as usize, rates.price(&fold.work.ops)))
            .collect::<Vec<_>>();
        let seconds = timeline.finish(
            &regions,
            &folds,
            &dispatch,
            apex.map(|work| rates.price(&work.ops)),
            rates.price(&graph.seal_work.ops),
        );
        graph.native_order = dispatch
            .iter()
            .flat_map(|&index| {
                regions[index]
                    .native
                    .iter()
                    .map(|job| (job.first, job.members, Some(job.preferred)))
            })
            .collect();

        let size = graph.seal_work.predicted_seal_bytes;
        let above_target =
            size.is_some_and(|bytes| bytes > recursion::seal::proof::TARGET_SEAL_PROOF_BYTES);
        ScoredPlan { above_target, seconds, size, graph }
    }

    fn reprice(
        &self,
        candidate: &RequestPlan,
        fragments: &[FragmentWork],
        context: &PartitionContext<'_>,
    ) -> Option<ScoredPlan> {
        let mut graph = candidate.clone();
        let offloaded = context.topology.device_offloaded_codewords;
        let mut live = BTreeMap::new();
        let mut region_peaks = Vec::with_capacity(graph.regions.len());
        graph.region_work.clear();
        for region in &graph.regions {
            let packed =
                self.pack_fragment_work(&fragments[region.clone()], region.start, context.choices);
            let work = self.forecast(&packed, graph.direct, offloaded).ok()?;
            let originals = packed.iter().map(|f| f.original_bytes).sum::<usize>();
            region_peaks.push(originals + work.workspace + work.output_bytes);
            live.insert((region.start, region.end), work);
            graph.region_work.push(work);
        }
        region_peaks.sort_unstable_by(|left, right| right.cmp(left));
        let mut live_bytes = live.values().map(|work| work.output_bytes).sum::<usize>();
        let mut peak =
            live_bytes + region_peaks.iter().take(context.topology.worker_count).sum::<usize>();
        for fold in &mut graph.folds {
            let start = fold.start as usize;
            let end = fold.end as usize;
            let split = start + prover_core::schema::manifest::physical::left_count(end - start);
            let left = live.remove(&(start, split))?;
            let right = live.remove(&(split, end))?;
            let mut input = left.next;
            input.add(right.next);
            let work = context.ladder.fold_work(input, offloaded).ok()?;
            peak = peak.max(live_bytes + work.workspace + work.output_bytes);
            live_bytes = live_bytes - left.output_bytes - right.output_bytes + work.output_bytes;
            fold.work = work;
            live.insert((start, end), work);
        }
        let mut input = ChildWork::default();
        for work in live.values() {
            input.add(work.next);
        }
        let apex = if graph.direct {
            graph.seal_work = context.ladder.seal_work(SealMode::Direct, input, offloaded).ok()?;
            None
        } else {
            let (work, seal) =
                context.ladder.terminal_work(input, live.len(), true, offloaded).ok()?;
            graph.seal_work = seal?;
            peak = peak.max(live_bytes + work.workspace + work.output_bytes);
            live_bytes = work.output_bytes;
            Some(work)
        };
        let seal = graph.seal_work;
        graph.peak = peak.max(live_bytes + seal.workspace + seal.output_bytes);
        (graph.peak <= context.capacity).then(|| self.score(graph, fragments, context, apex))
    }

    pub(super) fn partition(
        &self,
        fragments: &[FragmentWork],
        choices: &[GroupChoices],
        ladder: &Ladder,
        topology: ExecutionTopology,
        rates: DeviceRates,
        early_device_bytes: usize,
        qualification_mode: Option<SealMode>,
    ) -> Result<Vec<RequestPlan>, String> {
        let count = fragments.len();
        if count == 0 {
            return Err("empty native recursive graph".into());
        }
        let frontier_arity_matches = |arity: usize| match qualification_mode {
            Some(SealMode::Single) => arity == 1,
            Some(SealMode::Pair) => arity == 2,
            Some(SealMode::Multi) => arity >= 3,
            Some(SealMode::Direct) => false,
            None => true,
        };
        let capacity = self.budget.as_ref().map_or(usize::MAX, |b| b.packet_limit());
        let context =
            PartitionContext { choices, ladder, topology, rates, capacity, early_device_bytes };
        let offloaded = topology.device_offloaded_codewords;
        let mut candidates = Vec::new();
        if count <= MAX_FRAGMENTS && matches!(qualification_mode, Some(SealMode::Direct) | None) {
            let packed = self.pack_fragment_work(fragments, 0, choices);
            if let Ok(work) = self.forecast(&packed, true, offloaded) {
                if let Ok(seal) = ladder.seal_work(SealMode::Direct, work.next, offloaded) {
                    let terminal_peak = work.output_bytes + seal.workspace + seal.output_bytes;
                    let originals = packed.iter().map(|f| f.original_bytes).sum::<usize>();
                    if originals + work.workspace + work.output_bytes <= capacity
                        && terminal_peak <= capacity
                    {
                        candidates.push(
                            self.score(
                                RequestPlan {
                                    regions: std::iter::once(0..count).collect(),
                                    region_work: vec![work],
                                    direct: true,
                                    folds: Vec::new(),
                                    seal_work: seal,
                                    peak: (originals + work.workspace + work.output_bytes)
                                        .max(terminal_peak),
                                    native_order: Vec::new(),
                                    deferred_regions: Vec::new(),
                                },
                                fragments,
                                &context,
                                None,
                            ),
                        );
                    }
                }
            }
        }

        if qualification_mode != Some(SealMode::Direct) {
            let first_budget = FRONTIER_CAPACITY.max(count.div_ceil(MAX_FRAGMENTS)).min(count);
            let max_budget = count;
            for budget in first_budget..=max_budget {
                candidates
                    .truncate(usize::from(candidates.first().is_some_and(|p| p.graph.direct)));
                for (index, subtrees) in
                    self.subtree(fragments, 0, budget, &context).into_iter().enumerate()
                {
                    if !frontier_arity_matches(index + 1) {
                        continue;
                    }
                    for subtree in subtrees {
                        let Ok((apex, Some(seal))) =
                            ladder.terminal_work(subtree.input, index + 1, true, offloaded)
                        else {
                            continue;
                        };
                        if subtree.output_bytes + apex.workspace + apex.output_bytes > capacity
                            || apex.output_bytes + seal.workspace + seal.output_bytes > capacity
                        {
                            continue;
                        }
                        candidates.push(
                            self.score(
                                RequestPlan {
                                    regions: subtree.regions,
                                    region_work: subtree.region_work,
                                    direct: false,
                                    folds: subtree.folds,
                                    seal_work: seal,
                                    peak: subtree
                                        .peak
                                        .max(
                                            subtree.output_bytes
                                                + apex.workspace
                                                + apex.output_bytes,
                                        )
                                        .max(
                                            apex.output_bytes + seal.workspace + seal.output_bytes,
                                        ),
                                    native_order: Vec::new(),
                                    deferred_regions: Vec::new(),
                                },
                                fragments,
                                &context,
                                Some(apex),
                            ),
                        );
                    }
                }
                if candidates.iter().any(|c| !c.above_target && c.seconds.is_finite()) {
                    break;
                }
            }
        }

        candidates.retain(|plan| plan.seconds.is_finite());
        candidates.sort_by(|a, b| {
            a.above_target
                .cmp(&b.above_target)
                .then_with(|| a.seconds.total_cmp(&b.seconds))
                .then_with(|| a.size.cmp(&b.size))
        });
        if let Some(best) = candidates.first() {
            let best_time = best.seconds * 1.01;
            let count = candidates.partition_point(|plan| {
                plan.above_target == best.above_target && plan.seconds <= best_time
            });
            candidates[..count].sort_by_key(|plan| {
                // Equal timing estimates favor less recursive materialization.
                plan.graph.regions.len() + plan.graph.folds.len() + usize::from(!plan.graph.direct)
            });
        }
        let primary = candidates
            .first()
            .ok_or("no requested complete graph fits canonical subtree capacity")?;
        // A cold replan consumes the already closed originals. Only retain an
        // alternate evaluated against exactly those openings and port bounds.
        let primary_cohorts = primary.graph.cohorts();
        let original_bytes = |cohorts: &[(usize, usize)]| {
            cohorts
                .iter()
                .map(|&(first, size)| {
                    if size == 1 {
                        fragments[first].original_bytes
                    } else {
                        choices[first].candidates[size - 2].unwrap().work.original_bytes
                    }
                })
                .sum::<usize>()
        };
        let retained = original_bytes(&primary_cohorts);
        if qualification_mode.is_none() && retained <= capacity {
            // Identical cohorts preserve the retained byte count and legal cuts.
            prefer_streaming_terminal(&mut candidates, topology, rates, capacity - retained);
        }
        let primary = &candidates[0];
        let primary_above_target = primary.above_target;
        let retry_needed = primary
            .graph
            .seal_work
            .seal_size_upper_bound
            .is_none_or(|bytes| bytes > recursion::seal::proof::TARGET_SEAL_PROOF_BYTES);
        let mut candidates = candidates.into_iter();
        let primary = candidates.next().unwrap().graph;
        if !retry_needed || primary.peak.saturating_add(retained) > capacity {
            return Ok(vec![primary]);
        }
        let mut alternates = Vec::new();
        let mut has_target_alternate = false;
        for alternate in candidates {
            let alternate_within_target =
                !alternate.above_target
                    || alternate.graph.seal_work.seal_size_upper_bound.is_some_and(|bytes| {
                        bytes <= recursion::seal::proof::TARGET_SEAL_PROOF_BYTES
                    });
            let alternate = alternate.graph;
            if alternate.cohorts() == primary_cohorts
                && alternate.peak.saturating_add(retained) <= capacity
            {
                has_target_alternate |= alternate_within_target;
                alternates.push(alternate);
                continue;
            }
            if has_target_alternate {
                continue;
            }
            let mut cuts = choices.to_vec();
            let mut legal = true;
            for end in primary.regions.iter().chain(&alternate.regions).map(|r| r.end) {
                if cuts.get(end).is_some_and(|choice| choice.shared_main_follower) {
                    legal = false;
                    break;
                }
                let first = end.saturating_sub(pcs::whir::paired::MAX_COMPACT_MAIN_ROOTS - 1);
                for (offset, entry) in cuts[first..end].iter_mut().enumerate() {
                    for size in end - first - offset + 1..=pcs::whir::paired::MAX_COMPACT_MAIN_ROOTS
                    {
                        entry.candidates[size - 2] = None;
                    }
                }
            }
            if !legal {
                continue;
            }
            let cut_context = PartitionContext { choices: &cuts, ..context };
            let Some(first) = self.reprice(&primary, fragments, &cut_context) else { continue };
            let Some(second) = self.reprice(&alternate, fragments, &cut_context) else { continue };
            let revised = first.graph.cohorts();
            let retained = original_bytes(&revised);
            if revised == second.graph.cohorts()
                && (!first.above_target || primary_above_target)
                && (!second.above_target || primary_above_target)
                && first.seconds.is_finite()
                && second.seconds.is_finite()
                && first.graph.peak.max(second.graph.peak).saturating_add(retained) <= capacity
            {
                return Ok(vec![first.graph, second.graph]);
            }
        }
        Ok(std::iter::once(primary).chain(alternates).collect())
    }

    pub fn prove<P, Facts>(
        &self,
        registry: &Registry<P, Facts>,
        header: &Header,
        final_cv: Digest,
        fragments: Vec<ClosedOutput>,
        complete: bool,
    ) -> Result<(Certificate, Option<prover_core::engine::working_set::Lease>, Summary), String>
    {
        let request = RegionalRequest::new(header, final_cv)?;
        let fragments = fragments
            .into_iter()
            .map(|closed| {
                let fragment = self.record_fragment(registry, &request, &closed)?;
                Ok::<_, String>(self.prepare_fragment_rows(fragment))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let opening = self.open_join(fragments.iter().map(|f| f.ports.len()).sum(), complete)?;
        self.prove_recorded(registry, &request, fragments, complete, opening, &Cpu)
    }

    pub(super) fn record_fragment<P, Facts>(
        &self,
        registry: &Registry<P, Facts>,
        request: &RegionalRequest<'_>,
        closed: &ClosedOutput,
    ) -> Result<RecordedFragment, String> {
        let reader =
            self.readers.get(&closed.region.profile).ok_or("unprepared native fragment")?;
        let bytes = closed.owned_bytes;
        let discovery =
            self.budget.as_ref().map(|b| b.discover(96 * bytes + (64 << 20))).transpose()?;
        let mut fragment = reader::member(
            registry,
            request,
            &closed.region,
            Some(reader.plan()),
            true,
            discovery.as_ref().map(recursive::Discovery::record_credit),
        )?;
        let port = fragment.port.take().ok_or("regional fragment port")?;
        self.finish_fragment(reader.id, vec![port], fragment.into_record(), discovery)
    }

    pub(super) fn record_group<P, Facts>(
        &self,
        registry: &Registry<P, Facts>,
        request: &RegionalRequest<'_>,
        proof: &super::unit::Cohort,
    ) -> Result<RecordedFragment, String> {
        let reader = self
            .shared_readers
            .get(&(proof.role, proof.members.len()))
            .ok_or("unprepared native group")?;
        let bytes = prover_core::protocol::compact_opening_owned_bytes(&proof.opening)
            + proof.members.len() * (256 << 10);
        let discovery =
            self.budget.as_ref().map(|b| b.discover(96 * bytes + (64 << 20))).transpose()?;
        let group = reader::group(
            registry,
            request,
            proof,
            Some(reader.plan()),
            discovery.as_ref().map(recursive::Discovery::record_credit),
        )?;
        self.finish_fragment(reader.id, group.ports, group.record, discovery)
    }

    fn finish_fragment(
        &self,
        component: u16,
        ports: Vec<recursion::readers::coverage::FragmentPort>,
        mut record: VerifierRecord,
        discovery: Option<recursive::Discovery>,
    ) -> Result<RecordedFragment, String> {
        record.presort_blake_inputs();
        let storage = discovery
            .map(|credit| {
                let bytes =
                    record.owned_bytes() + region::fragment_private_bytes(&self.recursive, &record);
                credit.finish(bytes, bytes)
            })
            .transpose()?;
        Ok(RecordedFragment { component, ports, record, private: BTreeMap::new(), storage })
    }

    pub(super) fn prepare_fragment_rows(&self, mut fragment: RecordedFragment) -> RecordedFragment {
        fragment.private = region::fragment_private_rows(&self.recursive, &fragment.record);
        fragment
    }

    pub(super) fn open_join(&self, arity: usize, complete: bool) -> Result<&OpenJoin, String> {
        let index = join_index(arity).ok_or("regional Join arity")?;
        self.open_join_at(index, complete)
    }

    pub(super) fn open_join_at(&self, index: usize, complete: bool) -> Result<&OpenJoin, String> {
        let join = self.joins[usize::from(complete)].get(index).ok_or("regional Join capacity")?;
        self.materialize_join(join, &self.prepared, self.recursive.config())
    }

    pub(super) fn join_cached(&self, index: usize, complete: bool) -> bool {
        self.joins[usize::from(complete)][index].opening.get().is_some()
    }

    fn materialize_join<'a, S>(
        &self,
        join: &'a Join<ProverData<S>>,
        components: &[Arc<PreparedComponent<ProverData<S>>>],
        config: &S,
    ) -> Result<&'a OpenJoin<ProverData<S>>, String>
    where
        S: ProofProtocol,
        S::Pcs: pcs::whir::MlPCS<Commitment = prover_core::protocol::hash::ByteDigest>,
    {
        use pcs::whir::{MlPCS, PairedBatchKind};
        let opening = &join.opening;
        if let Some(opening) = opening.get() {
            return Ok(opening);
        }
        let _prepare = join.prepare.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(opening) = opening.get() {
            return Ok(opening);
        }
        let component = &components[join.component.id as usize];
        let options = config.batch_commit_options(PairedBatchKind::Preprocessed, None);
        let dims = component.key.prep.iter().map(|(_, d)| *d).collect::<Vec<_>>();
        let credit = self
            .budget
            .as_ref()
            .map(|budget| -> Result<_, String> {
                let retained = config.pcs().retained_memory_need(&dims, options)?;
                let workspace = config.pcs().cpu_commit_memory_need(&dims, options)?;
                Ok((budget.reserve_finisher(workspace, retained)?, retained))
            })
            .transpose()?;
        let prepared = Arc::new(component.prepare_join_opening(config)?);
        let credit = credit
            .map(|(lease, retained)| -> Result<_, String> {
                lease.shrink(retained)?;
                lease.retain();
                Ok(lease)
            })
            .transpose()?;
        Ok(opening.get_or_init(|| OpenJoin { prepared, _credit: credit }))
    }

    pub(super) fn prepare_recorded<P, Facts>(
        &self,
        registry: &Registry<P, Facts>,
        request: &RegionalRequest<'_>,
        fragments: Vec<RecordedFragment>,
        complete: bool,
    ) -> Result<RegionRecord, String> {
        let arity = fragments.iter().map(|fragment| fragment.ports.len()).sum();
        if !(1..=MAX_FRAGMENTS).contains(&arity)
            || registry.application != self.authority.application
        {
            return Err("regional native fragment admission".into());
        }
        let discovery = self.budget.as_ref().map(|b| b.discover(64 << 20)).transpose()?;
        let mut children_storage = Vec::with_capacity(arity);
        let (staged, roster, summary) = {
            let mut roster = Vec::with_capacity(arity + 1);
            let mut records = Vec::with_capacity(arity + 1);
            let mut ports = Vec::with_capacity(arity);
            let mut private_rows = Vec::with_capacity(arity + 1);
            for RecordedFragment { component, ports: fragment_ports, record, private, storage } in
                fragments
            {
                roster.push(component);
                ports.extend(fragment_ports);
                records.push(record);
                private_rows.push(private);
                children_storage.extend(storage);
            }
            let index = join_index(arity).expect("admitted port arity");
            let join = &self.joins[usize::from(complete)][index].component;
            let compiled = join_fragments(
                &ports,
                JOIN_CAPACITIES[index],
                registry.application,
                self.entry_pc,
                request,
                complete,
                Some(join.plan()),
                discovery.as_ref().map(recursive::Discovery::record_credit),
            )?;
            records.push(compiled.record.ok_or("regional join record")?);
            roster.push(join.id);
            let staged =
                region::prepare(&self.recursive, records, private_rows, discovery.as_ref())?;
            (staged, roster, compiled.summary.ok_or("regional join summary")?)
        };
        // Region staging has admitted the expanded records and controller rows.
        drop(children_storage);
        Ok(RegionRecord { staged, roster, summary, discovery })
    }

    pub(super) fn prove_recorded<P, Facts>(
        &self,
        registry: &Registry<P, Facts>,
        request: &RegionalRequest<'_>,
        fragments: Vec<RecordedFragment>,
        complete: bool,
        join: &OpenJoin,
        backend: &impl RecursionBackend,
    ) -> Result<(Certificate, Option<prover_core::engine::working_set::Lease>, Summary), String>
    {
        let record = self.prepare_recorded(registry, request, fragments, complete)?;
        self.prove_prepared_region(record, complete, join, backend, true, || Ok(()), |_, _| ())
    }

    pub(super) fn prove_prepared_region(
        &self,
        record: RegionRecord,
        complete: bool,
        join: &OpenJoin,
        backend: &impl RecursionBackend,
        cooperate: bool,
        before_admission: impl FnOnce() -> Result<(), String>,
        publish_rows: impl FnOnce(&Arc<composite::CertificateBody>, &Summary),
    ) -> Result<(Certificate, Option<prover_core::engine::working_set::Lease>, Summary), String>
    {
        if complete {
            self.prove_staged(
                record,
                &self.complete,
                &self.authority,
                &self.prepared,
                &self.catalog,
                join,
                backend,
                cooperate,
                before_admission,
                prover_core::protocol::compact_opening_owned_bytes,
                publish_rows,
            )
        } else {
            self.prove_staged(
                record,
                &self.recursive,
                &self.authority,
                &self.prepared,
                &self.catalog,
                join,
                backend,
                cooperate,
                before_admission,
                prover_core::protocol::compact_opening_owned_bytes,
                publish_rows,
            )
        }
    }

    fn prove_staged<S, B>(
        &self,
        record: RegionRecord,
        machine: &Verifier<S>,
        authority: &Authority,
        parts: &[Arc<PreparedComponent<ProverData<S>>>],
        catalog: &[PreparedCatalog<ProverData<S>>; 2],
        join_opening: &OpenJoin<ProverData<S>>,
        backend: &B,
        cooperate: bool,
        before_admission: impl FnOnce() -> Result<(), String>,
        opening_bytes: impl FnOnce(&OpeningProof<S>) -> usize,
        publish_rows: impl FnOnce(&Arc<composite::CertificateBody>, &Summary),
    ) -> Result<
        (
            composite::Certificate<OpeningProof<S>>,
            Option<prover_core::engine::working_set::Lease>,
            Summary,
        ),
        String,
    >
    where
        S: ProofProtocol,
        S::Pcs: pcs::whir::MlPCS<Commitment = prover_core::protocol::hash::ByteDigest>,
        B: backend::Backend<S, Ready: region::NativeWitnessWriter>,
    {
        use prover_core::schema::statement::Statement;
        let RegionRecord { mut staged, roster, summary, discovery } = record;
        let families = std::mem::take(&mut staged.families);
        let statement = std::mem::take(&mut staged.statement);
        let role = Statement::from_fields(&statement)?.stage;
        let join = *roster.last().ok_or("regional Prep join")? as usize;
        let plan = composite::AdmittedPlan::new(machine, authority, roster, families, statement)?;
        let sources = self.sources.inventory(&staged.shapes, role)?;
        let prep = plan.prep_dimensions().to_vec();
        let prep_dims = prep.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let config = machine.config();
        let [bytes, early, rows, opening, base, device_algebra] = sources.workspace_for(
            config,
            &prep_dims,
            backend.execution_topology().device_offloaded_codewords,
        )?;
        let output = sources.compact_output_for(config, &prep_dims)?;
        // Host planning uses recorded fragments. Wait for Native before
        // admitting the workspace or submitting device work.
        before_admission()?;
        let (workspace, storage, record_credit) = if let Some(discovery) = discovery {
            let lease = discovery.finish(bytes + output + staged.record_bytes, output)?;
            let storage = lease.carve(output)?;
            let record_credit = lease.carve(staged.record_bytes)?;
            (
                Some(
                    prover_core::engine::working_set::LocalWorkspace::admitted(
                        Arc::new(lease),
                        early,
                        rows,
                        opening,
                        None,
                    )
                    .with_limits(base)
                    .with_device_algebra(device_algebra),
                ),
                Some(storage),
                Some(record_credit),
            )
        } else {
            (None, None, None)
        };
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_BRIDGE_ADMISSION role={role:?} prep_roots={} main_sources={} lookup_sites={} workspace={bytes} output={output}",
            prep_dims.len(), sources.main.len(), sources.phase.lookups);
        }
        let prepared = |i| Arc::clone(if i == join { &join_opening.prepared } else { &parts[i] });
        let shape = backend::ReadyMainShape {
            main: &sources.main,
            prep: &prep_dims,
            auxiliary: &sources.auxiliary,
            raw_bytes: staged.raw_bytes,
            cooperate,
        };
        let proof =
            backend.with_ready_main(config, shape, workspace.as_ref(), |ready, workspace| {
                let started = std::time::Instant::now();
                let traces = staged.write(ready)?;
                drop(record_credit);
                let witness_ms = started.elapsed().as_secs_f64() * 1000.0;
                let commit = std::time::Instant::now();
                let main =
                    backend::commit_named(machine, traces, plan.statement().to_vec(), None, ready)?;
                if prover_core::diag_enabled() {
                    tracing::debug!(target: "zkdtvm::diagnostics",
                        "ZKDTVM_BRIDGE_MAIN role={role:?} witness_ms={witness_ms:.3} commit_ms={:.3}",
                        commit.elapsed().as_secs_f64() * 1000.0
                    );
                }
                composite::prove_with(
                    plan,
                    prepared,
                    Some(catalog),
                    main,
                    workspace,
                    ready,
                    |head| publish_rows(head, &summary),
                )
            })?;
        drop(workspace);
        let bytes = bincode::serialized_size(&proof).map_err(|e| e.to_string())?;
        if prover_core::diag_enabled() {
            let values =
                proof.prep.iter().flatten().chain(&proof.main_values).map(Vec::len).sum::<usize>();
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_BRIDGE_CERT role={role:?} bytes={bytes} prep_roots={} main_sources={} original_ext_values={values} auxiliary_ext_values={} row_rounds={}",
            proof.prep.len(), proof.families.len(), proof.auxiliary.as_ref().map_or(0, |c| c.values.iter().map(Vec::len).sum::<usize>()), proof.joint.rounds.len());
        }
        if let Some(lease) = &storage {
            lease.shrink(proof.owned_bytes(opening_bytes) + std::mem::size_of_val(&proof))?;
            lease.retain();
        }
        Ok((proof, storage, summary))
    }
}

pub fn verify(authority: &Authority, proof: &Certificate) -> Result<(), &'static str> {
    use prover_core::schema::statement::{Stage, Statement};
    match Statement::from_fields(&proof.statement)?.stage {
        Stage::Bridge => verify_with(NativeRecursiveSuite::default(), authority, proof),
        Stage::Apex => verify_with(NativeCompositeApexSuite::default(), authority, proof),
        _ => Err("native regional proof role"),
    }
}

fn verify_with<S>(suite: S, authority: &Authority, proof: &Certificate) -> Result<(), &'static str>
where
    S: prover_core::ProofProtocol,
    S::Pcs: pcs::whir::mlpcs::MlPCS<
        Commitment = prover_core::protocol::hash::ByteDigest,
        BatchProof = ChildOpeningProof,
    >,
{
    let machine = region::machine(suite, region::CONTEXTS);
    if recursive::Registry::new(&machine)?.identity() != authority.registry
        || region::shared(&machine) != authority.shared
    {
        return Err("regional trusted AIR authority");
    }
    composite::verify(&machine, authority, proof)
}

#[cfg(test)]
mod streaming_terminal_tests {
    use super::*;

    fn candidate(direct: bool) -> ScoredPlan {
        let mut ops = WorkVector::new(StageKind::Seal);
        ops.encoded_fields = if direct { 4_000_000_000 } else { 2_000_000_000 };
        let work = ProducerWork {
            ops,
            overlap_bytes: 0,
            workspace: 0,
            output_bytes: 0,
            predicted_seal_bytes: Some(250_000),
            seal_size_upper_bound: None,
            next: ChildWork::default(),
        };
        ScoredPlan {
            above_target: false,
            seconds: if direct { 1.02 } else { 1.0 },
            size: work.predicted_seal_bytes,
            graph: RequestPlan {
                native_order: vec![(0, 2, Some(0))],
                regions: std::iter::once(0..2).collect(),
                region_work: vec![work],
                direct,
                folds: Vec::new(),
                seal_work: work,
                peak: if direct { 20 } else { 10 },
                deferred_regions: vec![false],
            },
        }
    }

    #[test]
    fn streaming_terminal_rotation_preserves_fallback() {
        let mut pair = [candidate(false), candidate(true)];
        let rates = DeviceRates::cuda(170);
        let gpu = ExecutionTopology::cuda(1, true);
        assert!(!prefer_streaming_terminal(
            &mut pair,
            ExecutionTopology::CPU,
            DeviceRates::cpu(),
            20
        ));
        assert!(!prefer_streaming_terminal(&mut pair, ExecutionTopology::cuda(2, true), rates, 20));
        assert!(!prefer_streaming_terminal(&mut pair, gpu, rates, 19));
        assert!(prefer_streaming_terminal(&mut pair, gpu, rates, 20));
        assert!(pair[0].graph.direct && !pair[1].graph.direct);
        assert!(!prefer_streaming_terminal(&mut pair, gpu, rates, 20));
    }

    #[test]
    fn streaming_terminal_rejects_unmatched_or_expensive_paths() {
        for case in 0..7 {
            let mut pair = [candidate(false), candidate(true)];
            let plan = &mut pair[1];
            match case {
                0 => plan.size = None,
                1 => plan.size = Some(recursion::seal::proof::TARGET_SEAL_PROOF_BYTES + 1),
                2 => plan.graph.native_order = vec![(0, 1, None), (1, 1, None)],
                3 => plan.seconds = 1.10,
                4 => plan.graph.regions = vec![0..1, 1..2],
                5 => pair[0].size = None,
                _ => pair[0].graph.folds.push(FoldJob {
                    start: 0,
                    end: 2,
                    work: candidate(false).graph.seal_work,
                }),
            }
            assert!(!prefer_streaming_terminal(
                &mut pair,
                ExecutionTopology::cuda(1, true),
                DeviceRates::cuda(170),
                20,
            ));
            assert!(!pair[0].graph.direct && pair[1].graph.direct);
        }
    }
}
