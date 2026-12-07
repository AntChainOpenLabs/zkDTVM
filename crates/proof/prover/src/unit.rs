//! Physical native shard ownership from a replayed commitment to Compact.

use super::packet::{ClosedOutput, CommitPass, ComputationKeys, Registry};
use crate::backend::CoreBackend;
use ::protocol::interaction::native_request::NATIVE_RELATION_BUDGETS;
use p3_field::{AbstractExtensionField, AbstractField, PrimeField32};
use p3_matrix::Dimensions;
use pcs::whir::{
    mlpcs::{MlCommitOptions, MlPCS},
    paired::CompactGeometry,
    PairedBatchKind,
};
use prover_core::{
    engine::{
        backend::{Backend, Batch, NativeGroupRows, Original, OriginalUse},
        hart_rows,
        proof::ProvingKey,
        raw::{BackendTrace, HostTrace, RowBacking},
        rows::{PrepRows, RowSources},
        twist,
        working_set::{Lease, LocalWorkspace, NativeAllocation, PhaseInventory, SourceWork},
    },
    ir::{
        air::{AirSchema, ChipIdentity},
        program::Program,
    },
    protocol::{hash::ByteDigest, traits::OpeningProof, Challenge as E, HartSuite as S, Val as F},
    schema::{
        manifest::{profile::Profile, tree::Digest, GlobalChallenges, MemberDescription},
        range::BYTE_DEMAND_CLASSES,
        static_provider::{CatalogWindow, PreprocessingSource},
    },
    AirSet, ProofProtocol,
};
use serde::{Deserialize, Serialize};
use std::{sync::Arc, time::Instant};

#[derive(Default)]
pub(super) struct LookupInventory {
    pub poles: u64,
    pub byte_sends: u64,
    pub byte_classes: [u64; BYTE_DEMAND_CLASSES],
    pub input_global_sites: u64,
    pub relation_sites: [u64; NATIVE_RELATION_BUDGETS],
}

pub(super) fn into_backend_rows<R>(
    rows: Vec<(String, HostTrace)>,
) -> Vec<(String, BackendTrace<R>)> {
    rows.into_iter().map(|(identity, trace)| (identity, trace.into())).collect()
}

#[derive(Clone, Serialize, Deserialize)]
pub struct TailMember {
    pub profile: Profile,
    pub ordinal: u64,
    pub byte_scope: u8,
    pub public: Vec<F>,
}

impl TailMember {
    pub(super) fn facts(&self, root: ByteDigest, name: &str, height: usize) -> NativeCommitFacts {
        NativeCommitFacts {
            root,
            names: vec![name.to_owned()],
            heights: vec![height],
            public: self.public.clone(),
            byte_scope: self.byte_scope,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Unit {
    pub profile: Profile,
    pub ordinal: u64,
    pub facts: NativeCommitFacts,
    pub members: Vec<TailMember>,
    pub registers: Option<rv32_air::cpu::RegistersProof>,
    pub algebra: hart_rows::Proof,
    pub main: Vec<Vec<E>>,
    pub prep: Vec<Vec<E>>,
    pub opening: Arc<OpeningProof<S>>,
    pub membership: Vec<CatalogWindow>,
}

/// Facts fixed by a native shard's Main commitment before challenges.
#[derive(Clone, Serialize, Deserialize)]
pub struct NativeCommitFacts {
    pub root: ByteDigest,
    pub names: Vec<String>,
    pub heights: Vec<usize>,
    pub public: Vec<F>,
    pub byte_scope: u8,
}
impl NativeCommitFacts {
    pub fn from_rows<R>(
        root: ByteDigest,
        public: &[F],
        rows: &[(String, impl RowBacking<F, R>)],
    ) -> Self {
        Self {
            root,
            public: public.to_vec(),
            byte_scope: 0,
            names: rows.iter().map(|(n, _)| n.clone()).collect(),
            heights: rows.iter().map(|(_, m)| m.rows().height().ilog2() as usize).collect(),
        }
    }

    pub fn validate_shape(&self, public_width: usize) -> Result<(), &'static str> {
        if self.names.is_empty()
            || self.names.len() != self.heights.len()
            || self.public.len() != public_width
        {
            return Err("native Main shard geometry");
        }
        for (names, heights) in self.names.windows(2).zip(self.heights.windows(2)) {
            if heights[0] < heights[1] || heights[0] == heights[1] && names[0] >= names[1] {
                return Err("native Main source order");
            }
        }
        Ok(())
    }
}

pub(super) struct GroupMember {
    pub ordinal: u64,
    pub facts: NativeCommitFacts,
    pub registers: Option<rv32_air::cpu::RegistersProof>,
    pub algebra: hart_rows::Proof,
    pub main: Vec<Vec<E>>,
}

pub(super) struct Cohort {
    pub profile: Profile,
    pub members: Vec<GroupMember>,
    pub auxiliary_strides: Vec<Vec<E>>,
    pub opening: Arc<OpeningProof<S>>,
}

pub(super) fn physical_root<T: Sync>(
    entries: &[T],
    leaf: &(impl Fn(&T) -> Digest + Sync),
) -> Result<Digest, &'static str> {
    if entries.is_empty() {
        return Err("empty physical manifest");
    }
    if let [one] = entries {
        return Ok(leaf(one));
    }
    let half = prover_core::schema::manifest::physical::left_count(entries.len());
    let left = || physical_root(&entries[..half], leaf);
    let right = || physical_root(&entries[half..], leaf);
    let (a, b) = if entries.len() >= 64 { rayon::join(left, right) } else { (left(), right()) };
    prover_core::schema::manifest::physical::branch(
        &mut prover_core::schema::manifest::tree::NativeHasher,
        F::from_canonical_usize(half),
        F::from_canonical_usize(entries.len() - half),
        &a?,
        &b?,
    )
}

/// A shared reader has a statically ordered profile at every port.
pub(super) fn shared_profiles(profile: Profile, members: usize) -> Option<Vec<Profile>> {
    (2..=max_shared_members(profile)).contains(&members).then(|| vec![profile; members])
}

pub(super) fn max_shared_members(profile: Profile) -> usize {
    match profile {
        Profile::Cpu => 6,
        Profile::SortedRam => 2,
        Profile::RamOrigin | Profile::KeccakRounds => 4,
        Profile::Shift | Profile::Bitwise | Profile::Mul => 2,
        Profile::ReverseCopy32 | Profile::Uint256MulLo => 2,
        _ => 1,
    }
}

pub(crate) struct Pending<B: CoreBackend> {
    pub facts: NativeCommitFacts,
    pub members: Vec<TailMember>,
    pub committed_at: Instant,
    pub byte_counts: Vec<(u8, rv32::byte::ByteCounts)>,
    pub profile: Profile,
    pub ordinal: u64,
    pub(super) register_cuts: Option<[twist::Cut<F>; 2]>,
    original: Option<Batch<'static, S, B>>,
    traces: Vec<(String, BackendTrace<B::Resident>)>,
    workspace: LocalWorkspace,
    preprocessing: Vec<(ChipIdentity, prover_core::engine::backend::OriginalMatrix)>,
    selected: Vec<Arc<PreprocessingSource>>,
    membership: Vec<CatalogWindow>,
    allocations: Vec<Arc<Lease>>,
}

pub(super) struct MainRows<B: CoreBackend> {
    profile: Profile,
    ordinal: u64,
    traces: Vec<(String, BackendTrace<B::Resident>)>,
    public: Vec<F>,
    preprocessing: Vec<(ChipIdentity, prover_core::engine::backend::OriginalMatrix)>,
    byte_counts: Option<rv32::byte::ByteCounts>,
    byte_scope: u8,
    allocation: Option<NativeAllocation>,
    raw_owner: Option<Arc<Lease>>,
}

fn compact_geometry(profile: Profile) -> CompactGeometry {
    if profile == Profile::TailBundle {
        CompactGeometry::BUNDLE
    } else {
        CompactGeometry::CORE
    }
}

struct LogicalUnit {
    profile: Profile,
    ordinal: u64,
    facts: NativeCommitFacts,
    description: MemberDescription,
    sites: Vec<prover_core::engine::global_rows::Site<E>>,
}

impl LogicalUnit {
    fn rows(&self) -> hart_rows::Member<'_> {
        hart_rows::Member {
            profile: self.profile,
            ordinal: self.ordinal,
            group: group_field(self.profile, &self.facts.public),
            byte_scope: self.facts.byte_scope,
            names: &self.facts.names,
            public: &self.facts.public,
            description: &self.description,
            sites: &self.sites,
        }
    }
}

impl<B: CoreBackend> MainRows<B> {
    pub(super) fn with_byte_scope(mut self, scope: u8) -> Self {
        self.byte_scope = scope;
        self
    }

    pub(super) fn retain_bundle_rows(mut self) -> Self {
        if let Some(owner) = &self.raw_owner {
            owner.retain();
        }
        self.allocation = None;
        self
    }

    pub(super) fn materialize<A: AirSchema<F>>(
        profile: Profile,
        ordinal: u64,
        machine: &AirSet<S, A>,
        key: &ProvingKey<S>,
        shapes: &[(String, usize)],
        external_preprocessing: &[Dimensions],
        packed: bool,
        materialize: impl FnOnce(
            Option<&Arc<Lease>>,
        ) -> Result<
            (Vec<(String, BackendTrace<B::Resident>)>, Vec<F>, Option<rv32::byte::ByteCounts>),
            &'static str,
        >,
    ) -> Result<Self, &'static str> {
        let (names, heights): (Vec<_>, Vec<_>) = shapes.iter().cloned().unzip();
        let allocation = machine
            .reserve_native(&names, &heights, key, external_preprocessing, |_| false, packed)
            .map_err(|error| {
                tracing::error!("{error}");
                "native Main workspace capacity"
            })?;
        let raw_owner = allocation
            .as_ref()
            .map(|w| {
                let bytes = shapes
                    .iter()
                    .map(|(name, height)| {
                        let chip = machine.chips.iter().find(|chip| chip.name() == *name).unwrap();
                        chip.terminal_program().main_width
                            * ((1 << height) + 2 * usize::from(packed))
                            * size_of::<F>()
                    })
                    .sum();
                w.lease.split(bytes).map_err(|_| "native Main raw ownership")
            })
            .transpose()?;
        let (mut traces, public, byte_counts) = materialize(raw_owner.as_ref().filter(|_| packed))?;
        traces.sort_unstable_by(|a, b| {
            b.1.rows().height().cmp(&a.1.rows().height()).then(a.0.cmp(&b.0))
        });
        Ok(Self {
            profile,
            ordinal,
            traces,
            public,
            byte_counts,
            byte_scope: 0,
            allocation,
            raw_owner,
            preprocessing: prover_core::engine::row_protocol::original_preprocessing(key),
        })
    }

    pub(super) fn commit(
        self,
        suite: &S,
        backend: &B,
        pass: CommitPass,
    ) -> Result<Pending<B>, &'static str> {
        let Self {
            profile,
            ordinal,
            traces,
            public,
            byte_counts,
            byte_scope,
            allocation,
            raw_owner,
            preprocessing,
        } = self;
        let (names, mut raw): (Vec<_>, Vec<_>) = traces.into_iter().unzip();
        let usage = allocation.as_ref().map_or(OriginalUse::Late, |w| OriginalUse::Early {
            workspace: w.early_bytes.max(w.row_bytes).max(w.opening_bytes) - w.base_bytes,
        });
        let host = allocation.as_ref().map(|w| w.lease.cuda_backing(0));
        let (root, mut original) = backend.commit_original_traces(
            suite,
            &raw,
            host.as_ref(),
            pass.storage(usage),
            Some(CompactGeometry::CORE),
        )?;
        if pass.keeps_commitment() {
            backend.park_original_traces(&mut raw, &mut original, profile)?;
        }
        let traces = names.into_iter().zip(raw.iter().cloned()).collect::<Vec<_>>();
        let committed_at = Instant::now();
        let mut facts = NativeCommitFacts::from_rows(root, &public, &traces);
        facts.byte_scope = byte_scope;
        let mut allocations = Vec::new();
        if pass.keeps_commitment() {
            if let Some(w) = allocation {
                let dimensions = raw
                    .iter()
                    .map(|m| {
                        hart_rows::stride_dimensions(
                            m.rows().dimensions(),
                            1,
                            CompactGeometry::CORE,
                        )
                    })
                    .collect::<Vec<_>>();
                w.lease
                    .retire_commit(backend.parked_bytes(
                        suite,
                        &dimensions,
                        CompactGeometry::CORE,
                    )?)
                    .map_err(|_| "native Main commitment ownership")?;
                w.lease.retain();
                if let Some(raw_lease) = raw_owner.as_ref() {
                    if backend.uses_packed_originals() {
                        let actual: usize = raw
                            .iter()
                            .map(|t| match t {
                                BackendTrace::Packed(m) if m.lease.is_some() => m.bytes.len(),
                                _ => 0,
                            })
                            .sum();
                        raw_lease.retire_commit(actual).map_err(|_| "native Main raw ownership")?;
                    }
                    raw_lease.retain();
                }
                allocations.push(w.lease);
            }
        }
        allocations.extend(raw_owner);
        let byte_counts = byte_counts
            .filter(|_| pass.collects_bytes())
            .into_iter()
            .map(|counts| (byte_scope, counts))
            .collect();
        Ok(Pending {
            profile,
            ordinal,
            facts,
            members: Vec::new(),
            committed_at,
            byte_counts,
            register_cuts: None,
            original: Some(Batch { raw, original: Original::Request(original) }),
            traces,
            workspace: LocalWorkspace::default(),
            allocations,
            preprocessing,
            selected: Vec::new(),
            membership: Vec::new(),
        })
    }

    pub(super) fn commit_bundle(
        registry: &Registry,
        ordinal: u64,
        members: impl IntoIterator<Item = Result<Self, &'static str>>,
        backend: &B,
        pass: CommitPass,
    ) -> Result<Pending<B>, &'static str> {
        let suite = registry.cpu.machine.config();
        let mut directory = Vec::new();
        let mut traces = Vec::new();
        let mut preprocessing = Vec::new();
        let mut allocations = Vec::new();
        let mut member_owners = Vec::new();
        let mut byte_counts = Vec::new();
        for member in members {
            let Self {
                profile,
                ordinal,
                public,
                traces: rows,
                preprocessing: prep,
                byte_counts: counts,
                byte_scope,
                allocation: _,
                raw_owner,
            } = member?;
            if rows.len() != 1 {
                return Err("tail member must have one Main source");
            }
            directory.push(TailMember { profile, ordinal, public, byte_scope });
            if let Some(raw_owner) = raw_owner {
                member_owners.push((
                    traces.len(),
                    matches!(rows[0].1, BackendTrace::Resident(_)),
                    raw_owner,
                ));
            }
            traces.extend(rows);
            preprocessing.extend(prep);
            if let Some(counts) = counts.filter(|_| pass.collects_bytes()) {
                byte_counts.push((byte_scope, counts));
            }
        }
        let (names, mut raw): (Vec<_>, Vec<_>) = traces.into_iter().unzip();
        let geometry = CompactGeometry::BUNDLE;
        let dims = raw
            .iter()
            .map(|trace| hart_rows::stride_dimensions(trace.rows().dimensions(), 1, geometry))
            .collect::<Vec<_>>();
        let options = MlCommitOptions::paired_with_geometry(PairedBatchKind::Main, geometry);
        let parked = backend.parked_bytes(suite, &dims, geometry)?;
        let peak = if backend.uses_packed_originals() {
            parked + (128 << 20)
        } else {
            suite.pcs().cpu_commit_memory_need(&dims, options)?
        };
        let lease = registry
            .cpu
            .working_set
            .as_ref()
            .map(|budget| {
                budget.reserve_finisher(peak.max(parked), parked).map(Arc::new).map_err(|error| {
                    tracing::error!("{error}");
                    "tail Main commitment capacity"
                })
            })
            .transpose()?;
        let host = lease.as_ref().map(|lease| lease.cuda_backing(0));
        let (root, mut original) = backend.commit_original_traces(
            suite,
            &raw,
            host.as_ref(),
            pass.storage(OriginalUse::Late),
            Some(geometry),
        )?;
        if pass.keeps_commitment() {
            backend.park_original_traces(&mut raw, &mut original, Profile::TailBundle)?;
        }
        for (index, device, owner) in member_owners {
            if pass.keeps_commitment() && device {
                let bytes = match &raw[index] {
                    BackendTrace::Packed(m) if m.lease.is_some() => m.bytes.len(),
                    _ => 0,
                };
                owner.retire_commit(bytes).map_err(|_| "tail Main raw ownership")?;
            }
            allocations.push(owner);
        }
        let traces = names.into_iter().zip(raw.iter().cloned()).collect::<Vec<_>>();
        let committed_at = Instant::now();
        if let Some(lease) = lease {
            if pass.keeps_commitment() {
                lease.retire_commit(parked).map_err(|_| "tail Main commitment ownership")?;
                lease.retain();
                allocations.push(lease);
            }
        }
        let facts = NativeCommitFacts::from_rows(root, &[], &traces);
        Ok(Pending {
            facts,
            members: directory,
            committed_at,
            byte_counts,
            profile: Profile::TailBundle,
            ordinal,
            register_cuts: None,
            original: Some(Batch { raw, original: Original::Request(original) }),
            traces,
            workspace: LocalWorkspace::default(),
            preprocessing,
            selected: Vec::new(),
            membership: Vec::new(),
            allocations,
        })
    }

    pub(super) fn commit_ram_pair(
        members: [Self; 2],
        registry: &Registry,
        backend: &B,
    ) -> Result<[Pending<B>; 2], &'static str> {
        let mut owners = [None, None];
        let mut packets = members.map(|member| {
            let member = member.retain_bundle_rows();
            let mut facts = NativeCommitFacts::from_rows(
                ByteDigest::from([0; 32]),
                &member.public,
                &member.traces,
            );
            facts.byte_scope = member.byte_scope;
            Pending {
                facts,
                profile: member.profile,
                ordinal: member.ordinal,
                members: Vec::new(),
                committed_at: Instant::now(),
                byte_counts: member
                    .byte_counts
                    .into_iter()
                    .map(|counts| (member.byte_scope, counts))
                    .collect(),
                original: None,
                traces: member.traces,
                register_cuts: None,
                workspace: LocalWorkspace::default(),
                preprocessing: member.preprocessing,
                selected: Vec::new(),
                membership: Vec::new(),
                allocations: member.raw_owner.into_iter().collect(),
            }
        });
        for (owner, packet) in owners.iter_mut().zip(&packets) {
            *owner = packet.allocations.first().cloned();
        }
        Pending::attach_ram_main(&mut packets, registry, backend)?;
        for (packet, owner) in packets.iter().zip(owners) {
            if let Some(owner) = owner.filter(|_| backend.uses_packed_originals()) {
                let bytes = match &packet.traces[0].1 {
                    BackendTrace::Packed(m) if m.lease.is_some() => m.bytes.len(),
                    _ => 0,
                };
                owner.retire_commit(bytes).map_err(|_| "shared RAM raw ownership")?;
            }
        }
        Ok(packets)
    }
}

impl<B: CoreBackend> Pending<B> {
    pub(super) fn group_shape(&self) -> (&str, usize, usize, usize, usize) {
        let (name, trace) = &self.traces[0];
        let rows = trace.rows();
        let extent = rows.extent();
        let packed = match trace {
            BackendTrace::Packed(packed) => packed.bytes.len(),
            _ => 0,
        };
        (name, rows.height(), extent.start, extent.end, packed)
    }

    pub(super) fn request_original(&mut self) -> Option<&mut B::Data> {
        match &mut self.original.as_mut()?.original {
            Original::Request(data) => Some(data),
            Original::Prepared(_) => None,
        }
    }

    pub(super) fn original_portable(&self, backend: &B) -> bool {
        match &self.original {
            Some(Batch { original: Original::Request(data), .. }) => {
                backend.original_portable(data)
            }
            Some(_) => false,
            None => {
                self.traces.iter().all(|(_, trace)| !matches!(trace, BackendTrace::Resident(_)))
            }
        }
    }

    pub(super) fn attach_ram_main(
        packets: &mut [Self],
        registry: &Registry,
        backend: &B,
    ) -> Result<(), &'static str> {
        if packets.len() != 2
            || !Self::shared_inventory(&packets.iter().collect::<Vec<_>>())
            || packets[0].facts.heights != packets[1].facts.heights
        {
            return Err("paired SortedRam Main shape");
        }
        let geometry = CompactGeometry::CORE;
        let suite = registry.cpu.machine.config();
        let (names, mut raw): (Vec<_>, Vec<_>) = packets
            .iter_mut()
            .map(|packet| {
                drop(packet.original.take());
                packet.traces.pop().expect("shared SortedRam has one trace")
            })
            .unzip();
        let dims = raw
            .iter()
            .map(|trace| hart_rows::stride_dimensions(trace.rows().dimensions(), 1, geometry))
            .collect::<Vec<_>>();
        let parked = backend.parked_bytes(suite, &dims, geometry)?;
        let peak = if backend.uses_packed_originals() {
            parked + (128 << 20)
        } else {
            suite.pcs().cpu_commit_memory_need(
                &dims,
                MlCommitOptions::paired_with_geometry(PairedBatchKind::Main, geometry),
            )?
        };
        let lease = registry
            .cpu
            .working_set
            .as_ref()
            .map(|budget| {
                budget
                    .reserve_finisher(peak.max(parked), parked)
                    .map(Arc::new)
                    .map_err(|_| "shared RAM Main capacity")
            })
            .transpose()?;
        let host = lease.as_ref().map(|lease| lease.cuda_backing(0));
        let (root, mut original) = backend.commit_original_traces(
            suite,
            &raw,
            host.as_ref(),
            OriginalUse::Late,
            Some(geometry),
        )?;
        backend.park_original_traces(&mut raw, &mut original, Profile::SortedRam)?;
        let committed = Instant::now();
        for ((packet, name), trace) in packets.iter_mut().zip(names).zip(&raw) {
            packet.facts.root = root;
            packet.traces.push((name, trace.clone()));
            packet.committed_at = committed;
        }
        if let Some(lease) = lease {
            lease.retire_commit(parked).map_err(|_| "shared RAM Main ownership")?;
            lease.retain();
            packets[0].allocations.push(lease);
        }
        packets[0].original = Some(Batch { raw, original: Original::Request(original) });
        Ok(())
    }

    pub(super) fn shared_inventory(group: &[&Self]) -> bool {
        let Some(first) = group.first() else {
            return false;
        };
        let Some(profiles) = shared_profiles(first.profile, group.len()) else {
            return false;
        };
        if group.iter().zip(profiles).any(|(p, profile)| {
            p.profile != profile || p.traces.len() != 1 || !p.selected.is_empty()
        }) {
            return false;
        }
        group.windows(2).all(|pair| {
            pair[1].ordinal == pair[0].ordinal + 1 && pair[0].facts.heights >= pair[1].facts.heights
        })
    }

    pub(super) fn shared_bytes(
        group: &[&Self],
        registry: &Registry,
        backend: &B,
        challenges: &GlobalChallenges<E>,
        capacity: usize,
    ) -> Result<Option<usize>, &'static str> {
        if !Self::shared_inventory(group) {
            return Ok(None);
        }
        let plans = group
            .iter()
            .map(|p| registry.logical_shards(p.profile, p.ordinal, &p.facts, &[], challenges))
            .collect::<Result<Vec<_>, _>>()?;
        let scopes = plans
            .iter()
            .map(|(logical, programs)| {
                let facts = &logical[0].facts;
                let adjacency = rv32_air::row_adjacency(&facts.names);
                let linear_points =
                    adjacency.len() + if logical[0].profile == Profile::Cpu { 2 } else { 0 };
                let scope = hart_rows::Scope::new(
                    challenges,
                    programs,
                    &facts.heights,
                    &[logical[0].rows()],
                    &[],
                    adjacency,
                    CompactGeometry::CORE,
                )?;
                Ok((scope, linear_points))
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        let inputs = group
            .iter()
            .zip(&scopes)
            .map(|(packet, (scope, linear_points))| NativeGroupRows {
                main: &packet.traces[0].1,
                program: &scope.programs[0],
                auxiliary: scope.sources.first(),
                linear_points: *linear_points,
            })
            .collect::<Vec<_>>();
        let dims = inputs
            .iter()
            .filter_map(|input| {
                input.auxiliary.as_ref().map(|source| {
                    hart_rows::stride_dimensions(
                        source.layout.dimensions(),
                        5,
                        CompactGeometry::CORE,
                    )
                })
            })
            .collect::<Vec<_>>();
        let layout = pcs::whir::PairedBatchLayout::with_geometry(
            PairedBatchKind::P,
            &dims,
            CompactGeometry::CORE,
        )
        .map_err(|_| "shared native auxiliary capacity layout")?;
        let blowup = registry.cpu.machine.config().pcs().config.fri.log_blowup;
        let tree_bytes = layout
            .physical_dimensions()
            .iter()
            .map(|d| (64 * d.height) << blowup)
            .max()
            .ok_or("empty shared native auxiliary capacity layout")?;
        backend.resident_group_row_bytes(&inputs, capacity, tree_bytes).map(Some)
    }

    pub(super) fn prove_group(
        mut packets: Vec<Self>,
        registry: &Registry,
        backend: &B,
        context: &Digest<E>,
        challenges: &GlobalChallenges<E>,
    ) -> Result<(Cohort, Vec<Lease>), String> {
        if !Self::shared_inventory(&packets.iter().collect::<Vec<_>>()) {
            return Err("native group inventory".into());
        }
        let profile = packets[0].profile;
        let shared_main = profile == Profile::SortedRam;
        let geometry = CompactGeometry::CORE;
        let suite = registry.cpu.machine.config();
        let plans = packets
            .iter()
            .map(|p| {
                let (logical, programs) =
                    registry.logical_shards(p.profile, p.ordinal, &p.facts, &[], challenges)?;
                let descriptor = registry.descriptor_for(p.profile, &p.facts, &[])?;
                Ok((logical, programs, descriptor, p.facts.clone()))
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        let descriptors = plans
            .iter()
            .map(|(_, _, descriptor, _)| {
                descriptor.iter().copied().map(E::from_base).collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let main_shapes = plans
            .iter()
            .map(|(_, programs, _, facts)| original_dimensions(facts, programs))
            .collect::<Vec<_>>();
        let members_rows = plans
            .iter()
            .map(|(logical, _, _, _)| logical.iter().map(LogicalUnit::rows).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let scopes = plans
            .iter()
            .zip(&members_rows)
            .map(|((_, programs, _, facts), members)| {
                hart_rows::Scope::new(
                    challenges,
                    programs,
                    &facts.heights,
                    members,
                    &[],
                    rv32_air::row_adjacency(&facts.names),
                    geometry,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let auxiliary_layout = scopes
            .iter()
            .enumerate()
            .flat_map(|(member, scope)| {
                scope.layout.sources.iter().cloned().map(move |mut source| {
                    source.member = member;
                    source
                })
            })
            .collect::<Vec<_>>();
        let auxiliary_dims =
            auxiliary_layout.iter().map(|source| source.dimensions()).collect::<Vec<_>>();
        let mut workspace = std::mem::take(&mut packets[0].workspace);
        if let Some(budget) = &registry.cpu.working_set {
            let offloaded = backend.execution_topology().device_offloaded_codewords;
            let (scratch, output) = scopes.iter().zip(&main_shapes).try_fold(
                (0, 0),
                |(scratch, output), (scope, dims)| {
                    let (local, wire) = scope.workspace(suite, &[], dims, offloaded)?;
                    Ok::<_, &'static str>((scratch + local, output + wire))
                },
            )?;
            workspace.admit_shard_rows(budget, scratch, output)?;
        }
        workspace.before_early()?;
        backend.prefetch_originals(
            &mut packets.iter_mut().filter_map(Self::request_original).collect::<Vec<_>>(),
            usize::MAX,
        )?;
        let group = backend.with_auxiliary_phase(Some(&workspace), Some(profile), |ready| {
            let staged = Instant::now();
            let mut main_upload_bytes = 0;
            let mut main_batches = packets.iter_mut()
                .map(|packet| packet.original.take().map(Batch::rebind))
                .collect::<Vec<_>>();
            for i in 0..packets.len() {
                let Some(original) = &mut main_batches[i] else { continue; };
                for (rank, trace) in ready.stage_native_main(original)? {
                    let target = if shared_main { &mut packets[rank].traces[0].1 }
                        else { &mut packets[i].traces[rank].1 };
                    if let BackendTrace::Packed(old) = target { main_upload_bytes += old.bytes.len(); }
                    *target = trace;
                }
            }
            let rows = packets.iter().zip(&scopes).map(|(packet, scope)| {
                let mut rows = packet.traces.iter().map(|(_, trace)| RowSources::with_main(trace.rows(), None))
                    .collect::<Vec<_>>();
                scope.bind_index_origins(&mut rows);
                rows
            }).collect::<Vec<_>>();
            let witnesses = scopes.iter().zip(&rows).map(|(scope, rows)| scope.write_rows(ready, rows))
                .collect::<Result<Vec<_>, _>>()?;
            let columns = witnesses.iter().flat_map(|witness| witness.columns.iter().map(|c| &c.witness))
                .collect::<Vec<_>>();
            let (p_root, auxiliary) = ready.commit_auxiliary(suite, &columns, Some(geometry))?;
            let p_digest = prover_core::protocol::hash::digest_limbs::<F>(p_root.as_ref()).map(E::from_base);
            let committed = Instant::now();
            let mut member_tapes = packets.iter().zip(&plans).map(|(packet, plan)| {
                let mut tape = hart_rows::shard_tape(suite, context, packet.profile, packet.ordinal, &plan.2);
                hart_rows::observe_group(&mut tape, &descriptors, &p_digest);
                tape
            }).collect::<Vec<_>>();
            let (registers, linear): (Vec<_>, Vec<Vec<_>>) = if profile == Profile::Cpu {
                let cuts = packets.iter().map(|packet| {
                    let cut = packet.register_cuts.as_ref().ok_or("group Cpu Twist cuts")?;
                    rv32_air::cpu::RegistersProof::check_cuts(&packet.facts.public, &cut[0], &cut[1])?;
                    Ok::<_, &'static str>(cut)
                }).collect::<Result<Vec<_>, _>>()?;
                let inputs = cuts.iter().zip(&rows).map(|(cut, member)| prover_core::engine::backend::TwistInput {
                    rows: member[0].main(), initial: &cut[0].words, final_: &cut[1].words,
                }).collect::<Vec<_>>();
                cuts.into_iter().zip(ready.prove_twists(&inputs, rv32_air::cpu::REGISTERS, &mut member_tapes)?)
                    .map(|(cut, (polynomial, claims))| (Some(rv32_air::cpu::RegistersProof {
                        initial: cut[0].clone(), final_: cut[1].clone(), polynomial,
                    }), Vec::from(claims))).unzip()
            } else {
                (vec![None; packets.len()], (0..packets.len()).map(|_| Vec::new()).collect())
            };
            let bound = plans.iter().zip(&members_rows).zip(&linear)
                .map(|(((_, programs, _, facts), members), claims)| {
                    hart_rows::Scope::new(challenges, programs, &facts.heights, members, claims,
                        rv32_air::row_adjacency(&facts.names), geometry)
                }).collect::<Result<Vec<_>, _>>()?;
            let mut tape = hart_rows::shard_tape(suite, context, profile, packets[0].ordinal, &plans[0].2);
            hart_rows::observe_group(&mut tape, &descriptors, &p_digest);
            let endpoint_start = Instant::now();
            let endpoints = hart_rows::Scope::reduce_group(&bound, ready, &rows, p_root, witnesses,
                &mut member_tapes, &mut tape)?;
            drop(rows);
            let point = endpoints.iter().max_by_key(|endpoint| endpoint.point.len()).unwrap().point.clone();
            let mut members = Vec::with_capacity(packets.len());
            let mut values = Vec::with_capacity(packets.len() + 1);
            let mut auxiliary_values = Vec::new();
            let paired_dims = main_shapes.iter().flatten().copied().collect::<Vec<_>>();
            let mut paired_strides = if shared_main {
                ready.native_stride_claims(main_batches[0].as_ref().ok_or("shared RAM Main")?,
                    &paired_dims, 1, &point, geometry)?.into_iter()
            } else {
                Vec::new().into_iter()
            };
            let mut paired_values = Vec::new();
            for (((packet, (mut endpoint, registers)), dims), original) in packets.iter()
                .zip(endpoints.into_iter().zip(registers)).zip(&main_shapes).zip(&main_batches)
            {
                if !point.starts_with(&endpoint.point) { return Err("native group opening point"); }
                endpoint.proof.main_strides = if shared_main {
                    let count = dims.iter().filter(|&&d| hart_rows::stride_dimensions(d, 1, geometry).width != d.width).count();
                    paired_strides.by_ref().take(count).collect()
                } else {
                    ready.native_stride_claims(original.as_ref().ok_or("group Main")?, dims, 1, &point, geometry)?
                };
                let columns = hart_rows::opening_columns(&endpoint.main, dims, &endpoint.proof.main_strides,
                    1, &point, geometry)?;
                if shared_main { paired_values.extend(columns); } else { values.push(columns); }
                auxiliary_values.extend(endpoint.proof.auxiliary.as_ref().unwrap().values.iter().cloned());
                members.push(GroupMember { ordinal: packet.ordinal, facts: packet.facts.clone(),
                    registers, algebra: endpoint.proof, main: endpoint.main });
            }
            if shared_main { values.push(paired_values); }
            let auxiliary_strides = ready.native_stride_claims(&auxiliary, &auxiliary_dims, 5, &point, geometry)?;
            values.push(hart_rows::opening_columns(&auxiliary_values, &auxiliary_dims, &auxiliary_strides,
                5, &point, geometry)?);
            let mains = if shared_main {
                vec![(members[0].facts.root, paired_dims)]
            } else {
                members.iter().zip(main_shapes).map(|(member, dims)| (member.facts.root, dims)).collect()
            };
            let originals = hart_rows::Originals::grouped(mains, p_root, &auxiliary_layout)?;
            let _ownership = packets
                .into_iter()
                .map(|packet| (packet.allocations, packet.workspace))
                .collect::<Vec<_>>();
            let batches = main_batches.into_iter().flatten().chain(std::iter::once(auxiliary)).collect();
            let open_start = Instant::now();
            let opening = originals.open(suite, ready, &mut tape, batches, &point, &values, Default::default())?;
            tracing::debug!("NATIVE_SHARED_PHASES profile={profile:?} h={} main_upload_bytes={main_upload_bytes} p_ms={} twist_ms={} rows_ms={} opening_ms={}",
                point.len(), committed.duration_since(staged).as_millis(),
                endpoint_start.duration_since(committed).as_millis(),
                open_start.duration_since(endpoint_start).as_millis(), open_start.elapsed().as_millis());
            Ok(Cohort { profile, members, auxiliary_strides, opening: Arc::new(opening) })
        })?;
        let bytes = prover_core::protocol::compact_opening_owned_bytes(&group.opening)
            + group.members.len() * (256 << 10);
        let storage = workspace.finish_output(bytes)?.into_iter().collect();
        Ok((group, storage))
    }

    pub(super) fn retained_bytes(&self) -> usize {
        self.allocations.iter().map(|lease| lease.admitted_bytes()).sum()
    }

    pub(super) fn commit<A: AirSchema<F>>(
        profile: Profile,
        ordinal: u64,
        machine: &AirSet<S, A>,
        key: &ProvingKey<S>,
        shapes: &[(String, usize)],
        backend: &B,
        pass: CommitPass,
        materialize: impl FnOnce(
            Option<&Arc<Lease>>,
        ) -> Result<
            (Vec<(String, BackendTrace<B::Resident>)>, Vec<F>, Option<rv32::byte::ByteCounts>),
            &'static str,
        >,
    ) -> Result<Self, &'static str> {
        MainRows::materialize(
            profile,
            ordinal,
            machine,
            key,
            shapes,
            &[],
            backend.uses_packed_originals(),
            materialize,
        )?
        .commit(machine.config(), backend, pass)
    }

    pub(super) fn bind_catalog(
        &mut self,
        name: ChipIdentity,
        block: Arc<PreprocessingSource>,
        window: CatalogWindow,
    ) {
        self.preprocessing.push((name, block.sources()[0].clone()));
        self.selected.push(block);
        self.membership.push(window);
    }

    pub fn prove(
        self,
        registry: &Registry,
        backend: &B,
        context: &Digest<E>,
        challenges: &GlobalChallenges<E>,
    ) -> Result<ClosedOutput, String> {
        let Self {
            profile,
            ordinal,
            facts,
            members,
            register_cuts,
            original,
            mut traces,
            mut workspace,
            preprocessing,
            selected,
            membership,
            allocations: _allocations,
            ..
        } = self;
        let mut original = original.ok_or("shared Main cannot be proved as a singleton")?;
        let suite = registry.cpu.machine.config();
        let descriptor = registry.descriptor_for(profile, &facts, &members)?;
        let (logical, programs) =
            registry.logical_shards(profile, ordinal, &facts, &members, challenges)?;
        let members_rows = logical.iter().map(LogicalUnit::rows).collect::<Vec<_>>();
        let adjacency = rv32_air::row_adjacency(&facts.names);
        let geometry = compact_geometry(profile);
        let prep_roots = selected
            .iter()
            .map(|source| (source.root, source.dimensions.clone()))
            .collect::<Vec<_>>();
        let main = original_dimensions(&facts, &programs);
        {
            let probe = hart_rows::Scope::new(
                challenges,
                &programs,
                &facts.heights,
                &members_rows,
                &[],
                adjacency.clone(),
                geometry,
            )?;
            let original_sites = programs
                .iter()
                .zip(&facts.heights)
                .map(|(p, &h)| p.lookups.len() << h)
                .sum::<usize>()
                + logical
                    .iter()
                    .flat_map(|member| &member.sites)
                    .map(|s| 1usize << s.height)
                    .sum::<usize>();
            let (denominators, inverses) =
                probe.sources.iter().fold((0, 0), |(denominators, inverses), source| {
                    let rows = 1usize << source.layout.log_height;
                    (
                        denominators + rows * source.sites.len() * source.layout.fingerprints(),
                        inverses + rows * source.layout.batches.len(),
                    )
                });
            tracing::debug!("NATIVE_AUX_INVENTORY profile={profile:?} ordinal={ordinal} padded_sites={original_sites} effective_denominators={denominators} inverse_cells={inverses}");
            if let Some(budget) = &registry.cpu.working_set {
                let offloaded = backend.execution_topology().device_offloaded_codewords;
                let (scratch, output) = probe.workspace(suite, &prep_roots, &main, offloaded)?;
                workspace.admit_shard_rows(budget, scratch, output)?;
            }
        }
        let mut tape = hart_rows::shard_tape(suite, context, profile, ordinal, &descriptor);
        workspace.before_early()?;
        if let Original::Request(data) = &mut original.original {
            backend.prefetch_originals(&mut [data], usize::MAX)?;
        }
        let (endpoint, prep, opening, registers) =
            backend.with_auxiliary_phase(Some(&workspace), Some(profile), |ready| {
                let mut original = original.rebind();
                let t0 = Instant::now();
                let mut linear = Vec::new();
                let stage = Instant::now();
                for (rank, trace) in ready.stage_native_main(&mut original)? {
                    traces[rank].1 = trace;
                }
                let stage_ms = stage.elapsed().as_millis();
                let mut twist_ms = 0u128;
                let registers = if profile == Profile::Cpu {
                    let [initial, final_] = register_cuts.ok_or("Cpu Twist cuts missing")?;
                    rv32_air::cpu::RegistersProof::check_cuts(
                        &facts.public,
                        &initial,
                        &final_,
                    )?;
                    let tt = Instant::now();
                    let (polynomial, claims) = ready.prove_twist(
                        traces[0].1.rows(),
                        rv32_air::cpu::REGISTERS,
                        &initial.words,
                        &final_.words,
                        &mut tape,
                    )?;
                    twist_ms = tt.elapsed().as_millis();
                    linear.extend(claims);
                    Some(rv32_air::cpu::RegistersProof { initial, final_, polynomial })
                } else {
                    None
                };
                let rows = traces
                    .iter()
                    .map(|(name, trace)| {
                        let prep = preprocessing
                            .iter()
                            .find(|(id, _)| id.name().as_ref() == name)
                            .map(|(_, m)| PrepRows::Original(m.view()));
                        RowSources::with_main(trace.rows(), prep)
                    })
                    .collect::<Vec<_>>();
                let scope = hart_rows::Scope::new(challenges, &programs, &facts.heights,
                    &members_rows, &linear, adjacency, geometry)?;
                let t_scope = Instant::now();
                let (endpoint, aux) = scope.prove(ready, suite, &rows, &mut tape, &mut original)?;
                let scope_ms = t_scope.elapsed().as_millis();
                let root = endpoint.proof.auxiliary.as_ref().map(|a| a.root);
                let directory = hart_rows::Originals::new(
                    &prep_roots,
                    facts.root,
                    main.clone(),
                    root,
                    &scope.layout.sources,
                    geometry,
                )?;
                let prep = preprocessing[preprocessing.len() - selected.len()..]
                    .iter()
                    .map(|(name, _)| {
                        let rank = facts
                            .names
                            .iter()
                            .position(|n| name.name().as_ref() == n)
                            .ok_or("selected Prep source missing")?;
                        Ok(endpoint.prep[rank].clone())
                    })
                    .collect::<Result<Vec<_>, &'static str>>()?;
                let values = opening_values(
                    &endpoint.main, &prep, &endpoint.proof, &main, &scope.layout.sources, &endpoint.point, geometry,
                )?;
                let mut batches = selected
                    .iter()
                    .map(|source| Batch::prepared(source.sources().to_vec(), source.prover_data()))
                    .collect::<Vec<_>>();
                batches.push(original);
                batches.extend(aux);
                let t_open = Instant::now();
                let opening = directory.open(
                    suite,
                    ready,
                    &mut tape,
                    batches,
                    &endpoint.point,
                    &values,
                    Default::default(),
                )?;
                let open_ms = t_open.elapsed().as_millis();
                if facts.heights[0] >= 18 && prover_core::diag_enabled() {
                    tracing::debug!(target: "zkdtvm::diagnostics",
                        "ZKDTVM_HART_SHARD_PHASES profile={profile:?} ordinal={ordinal} h={} stage_ms={stage_ms} twist_ms={twist_ms} scope_ms={scope_ms} open_ms={open_ms} total_ms={}",
                        facts.heights[0],
                        t0.elapsed().as_millis()
                    );
                }
                Ok((endpoint, prep, opening, registers))
            })?;
        let shard = Unit {
            profile,
            ordinal,
            facts,
            members,
            registers,
            algebra: endpoint.proof,
            main: endpoint.main,
            prep,
            opening: Arc::new(opening),
            membership,
        };
        let owned_bytes = shard.owned_bytes();
        let storage = workspace.finish_output(owned_bytes)?.into_iter().collect();
        Ok(ClosedOutput { region: shard, storage, owned_bytes })
    }
}

impl Unit {
    fn owned_bytes(&self) -> usize {
        use pcs::whir::whir_types::vector_owned_bytes;
        let values =
            |rows: &Vec<Vec<E>>| vector_owned_bytes(rows, |row| vector_owned_bytes(row, |_| 0));
        let twist_bytes = self
            .registers
            .as_ref()
            .map_or(0, |r| size_of::<rv32_air::cpu::RegistersProof>() + r.polynomial.owned_bytes());
        std::mem::size_of::<Self>()
            + twist_bytes
            + vector_owned_bytes(&self.facts.names, String::capacity)
            + vector_owned_bytes(&self.facts.heights, |_| 0)
            + vector_owned_bytes(&self.facts.public, |_| 0)
            + vector_owned_bytes(&self.members, |member| vector_owned_bytes(&member.public, |_| 0))
            + values(&self.main)
            + values(&self.prep)
            + values(&self.algebra.joint.rounds)
            + vector_owned_bytes(&self.algebra.counts, |_| 0)
            + values(&self.algebra.main_strides)
            + values(&self.algebra.auxiliary_strides)
            + self.algebra.auxiliary.as_ref().map_or(0, |aux| aux.owned_bytes())
            + vector_owned_bytes(&self.membership, |m| vector_owned_bytes(&m.siblings, |_| 0))
            + prover_core::protocol::compact_opening_owned_bytes(&self.opening)
    }
}

fn original_dimensions(facts: &NativeCommitFacts, programs: &[Program<E>]) -> Vec<Dimensions> {
    programs
        .iter()
        .zip(&facts.heights)
        .map(|(program, &height)| Dimensions { width: program.main_width, height: 1 << height })
        .collect()
}

pub(super) struct NativeGeometry {
    pub batches: Vec<(PairedBatchKind, Vec<Dimensions>)>,
    pub degree: usize,
    pub log_height: usize,
    pub counted: bool,
    pub row_ops: u64,
}

fn opening_values(
    main: &[Vec<E>],
    prep: &[Vec<E>],
    proof: &hart_rows::Proof,
    main_dimensions: &[Dimensions],
    aux_layout: &[prover_core::engine::auxiliary::SourceLayout],
    point: &[E],
    geometry: CompactGeometry,
) -> Result<Vec<Vec<Vec<E>>>, &'static str> {
    let mut values = prep.iter().map(|v| vec![v.clone()]).collect::<Vec<_>>();
    values.push(hart_rows::opening_columns(
        main,
        main_dimensions,
        &proof.main_strides,
        1,
        point,
        geometry,
    )?);
    if let Some(aux) = &proof.auxiliary {
        let dims = aux_layout.iter().map(|layout| layout.dimensions()).collect::<Vec<_>>();
        values.push(hart_rows::opening_columns(
            &aux.values,
            &dims,
            &proof.auxiliary_strides,
            5,
            point,
            geometry,
        )?);
    } else if !proof.auxiliary_strides.is_empty() {
        return Err("extra native auxiliary stride claims");
    }
    Ok(values)
}

fn geometry<A: AirSchema<F>>(
    machine: &AirSet<S, A>,
    facts: &NativeCommitFacts,
    profile: impl Fn(&A) -> rv32_air::SourceProfile,
) -> Result<Vec<Program<E>>, &'static str> {
    facts.validate_shape(machine.num_pv_elts())?;
    let mut programs = vec![None; facts.names.len()];
    for chip in &machine.chips {
        let source = profile(&chip.air);
        let Some(rank) = facts.names.iter().position(|name| *name == chip.name()) else {
            if source.mandatory {
                return Err("native mandatory source");
            }
            continue;
        };
        let height = facts.heights[rank];
        if height > source.maximum_height || source.exact_height.is_some_and(|h| height != h) {
            return Err("native source height");
        }
        programs[rank] = Some(chip.terminal_program().clone());
    }
    programs.into_iter().map(|p| p.ok_or("unknown native source")).collect()
}

impl<P, Facts> Registry<P, Facts> {
    fn logical_shards(
        &self,
        profile: Profile,
        ordinal: u64,
        facts: &NativeCommitFacts,
        members: &[TailMember],
        challenges: &GlobalChallenges<E>,
    ) -> Result<(Vec<LogicalUnit>, Vec<Program<E>>), &'static str> {
        let facts = if profile == Profile::TailBundle {
            members
                .iter()
                .zip(facts.names.iter().zip(&facts.heights))
                .map(|(member, (name, &height))| {
                    (member.profile, member.ordinal, member.facts(facts.root, name, height))
                })
                .collect::<Vec<_>>()
        } else {
            vec![(profile, ordinal, facts.clone())]
        };
        let mut programs = Vec::new();
        let mut logical = Vec::new();
        for (profile, ordinal, facts) in facts {
            let shard_programs = self.shard_geometry(profile, &facts)?;
            if profile == Profile::Cpu {
                self.cpu.check_layout(&facts.names, &facts.heights, &facts.public)?;
            }
            let description = self.global_description_for(profile, &facts)?;
            let sites = prover_core::engine::global_rows::request_sites(
                &description,
                |rank| shard_programs.get(rank),
                challenges,
            );
            programs.extend(shard_programs);
            logical.push(LogicalUnit { profile, ordinal, facts, description, sites });
        }
        Ok((logical, programs))
    }

    pub(super) fn lookup_inventory(
        &self,
        profile: Profile,
        names: &[String],
        heights: &[usize],
    ) -> Result<LookupInventory, &'static str> {
        fn padded<A: AirSchema<F>>(
            machine: &AirSet<S, A>,
            names: &[String],
            heights: &[usize],
            dedup: bool,
        ) -> Result<LookupInventory, &'static str> {
            names.iter().zip(heights).try_fold(
                LookupInventory::default(),
                |mut inventory, (name, height)| {
                    let chip = machine
                        .chips
                        .iter()
                        .find(|chip| chip.name() == *name)
                        .ok_or("lookup source inventory")?;
                    let program = chip.terminal_program();
                    let rows = 1u64 << height;
                    for (total, count) in
                        inventory.byte_classes.iter_mut().zip(program.request_byte_sends_by_class())
                    {
                        *total += count as u64 * rows;
                    }
                    for (total, count) in
                        inventory.relation_sites.iter_mut().zip(program.native_relation_sites)
                    {
                        *total += count as u64 * rows;
                    }
                    let keys =
                        if dedup { program.native_request_poles() } else { program.lookups.len() };
                    inventory.poles += keys as u64 * rows;
                    inventory.byte_sends += program.request_byte_sends() as u64 * rows;
                    Ok(inventory)
                },
            )
        }
        let mut inventory = match profile {
            Profile::Cpu => padded(&self.cpu.machine, names, heights, true),
            Profile::Bitwise => padded(&self.alu.bitwise.machine, names, heights, true),
            Profile::Shift => padded(&self.alu.shift.machine, names, heights, true),
            Profile::Mul => padded(&self.alu.mul.machine, names, heights, true),
            Profile::DivRem => padded(&self.alu.divrem.machine, names, heights, true),
            p @ (Profile::SortedRam | Profile::RamOrigin) => {
                padded(&self.ram(p).machine, names, heights, true)
            }
            p @ (Profile::Program | Profile::Image) => {
                padded(&self.providers[p.dictionary().unwrap()].machine, names, heights, true)
            }
            p if p.input().is_some() => {
                padded(&self.input[p.input().unwrap()].machine, names, heights, false)
            }
            Profile::Byte => padded(&self.byte.machine, names, heights, true),
            p => match &self.computation[&p] {
                ComputationKeys::Numeric(k) => padded(&k.machine, names, heights, true),
                ComputationKeys::Hash(k) => padded(&k.machine, names, heights, true),
            },
        }?;
        let description = self.global_description_geometry(profile, names, heights)?;
        let sample = GlobalChallenges { fingerprints: [(E::zero(), E::one()); 3] };
        let sites = prover_core::engine::global_rows::request_sites(
            &description,
            |rank| {
                let input = &self.input[profile.input()?];
                let chip = input.machine.chips.iter().find(|chip| chip.name() == names[rank])?;
                Some(chip.terminal_program())
            },
            &sample,
        );
        let dims = description.sources.iter().map(|s| (s.log_height, s.width)).collect::<Vec<_>>();
        let layout = prover_core::engine::auxiliary::late_layout(&sites, &dims)?;
        let typed = layout
            .iter()
            .filter(|source| description.source_indices[source.rank].is_some())
            .map(|source| {
                sites[source.sites()]
                    .iter()
                    .map(|site| (site.poles() as u64) << site.height)
                    .sum::<u64>()
            })
            .sum::<u64>();
        inventory.poles += typed + profile.input_budget_endpoints() as u64;
        if profile.input().is_some() {
            inventory.input_global_sites = typed;
        }
        Ok(inventory)
    }

    pub(super) fn forecast_shard(
        &self,
        profile: Profile,
        shape: &[(String, usize)],
        geometry: CompactGeometry,
    ) -> Result<NativeGeometry, &'static str> {
        let facts = self.forecast_facts(profile, shape);
        let programs = self.shard_geometry(profile, &facts)?;
        self.forecast_geometry(profile, facts, programs, geometry)
    }

    fn forecast_facts(&self, profile: Profile, shape: &[(String, usize)]) -> NativeCommitFacts {
        let mut shape = shape.to_vec();
        shape.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let (names, heights) = shape.into_iter().unzip::<_, _, Vec<_>, Vec<_>>();
        let public = match profile {
            Profile::Cpu => rv32_air::cpu::PUBLIC_WIDTH,
            Profile::SortedRam => rv32_air::ram::access::PUBLIC_WIDTH,
            Profile::RamOrigin => rv32_air::ram::PUBLIC_WIDTH,
            p if p.input().is_some() => self.input[p.input().unwrap()].machine.num_pv_elts(),
            Profile::Program | Profile::Image => rv32_air::static_provider::PUBLIC_WIDTH,
            _ => 0,
        };
        NativeCommitFacts {
            names,
            heights,
            public: vec![F::zero(); public],
            root: [0; 32].into(),
            byte_scope: 0,
        }
    }

    pub(super) fn original_geometry(
        &self,
        profile: Profile,
        shape: &[(String, usize)],
    ) -> Result<Vec<Dimensions>, &'static str> {
        let facts = self.forecast_facts(profile, shape);
        let programs = self.shard_geometry(profile, &facts)?;
        Ok(original_dimensions(&facts, &programs))
    }

    pub(super) fn main_commit_ops(
        &self,
        logical: &[Dimensions],
        geometry: CompactGeometry,
    ) -> Result<prover_core::engine::cost::WorkVector, &'static str> {
        use prover_core::engine::cost::{StageKind, WorkVector};
        let mut ops = WorkVector::new(StageKind::Manifest);
        let physical = logical
            .iter()
            .map(|&d| hart_rows::stride_dimensions(d, 1, geometry))
            .collect::<Vec<_>>();
        ops.add_pcs(&self.cpu.machine.config().pcs().cpu_batch_work(
            &physical,
            MlCommitOptions::paired_with_geometry(PairedBatchKind::Main, geometry),
        )?);
        Ok(ops)
    }

    fn forecast_geometry(
        &self,
        profile: Profile,
        facts: NativeCommitFacts,
        programs: Vec<Program<E>>,
        geometry: CompactGeometry,
    ) -> Result<NativeGeometry, &'static str> {
        let desc = self.global_description_for(profile, &facts)?;
        let challenges = GlobalChallenges { fingerprints: [(E::zero(), E::one()); 3] };
        let sites = prover_core::engine::global_rows::request_sites(
            &desc,
            |rank| programs.get(rank),
            &challenges,
        );
        let dims = desc.sources.iter().map(|s| (s.log_height, s.width)).collect::<Vec<_>>();
        let typed = prover_core::engine::auxiliary::late_layout(&sites, &dims)?;
        let mut by_rank = vec![0..0; programs.len()];
        for s in typed {
            if let Some(rank) =
                facts.names.iter().position(|n| n == desc.sources[s.rank].identity.name().as_ref())
            {
                by_rank[rank] = s.sites();
            }
        }
        let mut batches = Vec::new();
        if let Some(slot) = profile.dictionary() {
            batches.push((
                PairedBatchKind::Preprocessed,
                vec![Dimensions {
                    width: self.providers[slot].authority.kind.width(),
                    height: 1 << facts.heights[0],
                }],
            ));
        }
        let originals = original_dimensions(&facts, &programs);
        let main =
            originals.into_iter().map(|d| hart_rows::stride_dimensions(d, 1, geometry)).collect();
        batches.push((PairedBatchKind::Main, main));
        let mut aux = Vec::new();
        let mut degree = 2;
        let mut phase = PhaseInventory::default();
        for (i, program) in programs.iter().enumerate() {
            SourceWork::new::<F, E>(program).add::<F, E>(&mut phase, 1 << facts.heights[i]);
            degree = degree.max(program.gate_degree() + 1);
            if let Some(layout) = prover_core::engine::auxiliary::SourceLayout::native(
                i,
                facts.heights[i],
                program,
                &sites[by_rank[i].clone()],
            ) {
                degree = degree.max(layout.batches.iter().map(|b| b.row_degree()).max().unwrap());
                aux.push(hart_rows::stride_dimensions(layout.dimensions(), 5, geometry));
            }
        }
        if !aux.is_empty() {
            batches.push((PairedBatchKind::P, aux));
        }
        Ok(NativeGeometry {
            batches,
            degree,
            log_height: *facts.heights.iter().max().unwrap(),
            counted: prover_core::engine::counts::needed(&sites),
            row_ops: phase.row_ops as u64,
        })
    }

    fn shard_geometry(
        &self,
        profile: Profile,
        facts: &NativeCommitFacts,
    ) -> Result<Vec<Program<E>>, &'static str> {
        match profile {
            Profile::Cpu => geometry(&self.cpu.machine, facts, |air| air.source_profile()),
            Profile::Bitwise => {
                geometry(&self.alu.bitwise.machine, facts, |_| self.alu.bitwise.source_profile())
            }
            Profile::Shift => {
                geometry(&self.alu.shift.machine, facts, |_| self.alu.shift.source_profile())
            }
            Profile::Mul => {
                geometry(&self.alu.mul.machine, facts, |_| self.alu.mul.source_profile())
            }
            Profile::DivRem => {
                geometry(&self.alu.divrem.machine, facts, |_| self.alu.divrem.source_profile())
            }
            p @ (Profile::SortedRam | Profile::RamOrigin) => {
                let keys = self.ram(p);
                geometry(&keys.machine, facts, |_| keys.source_profile())
            }
            p if p.input().is_some() => {
                geometry(&self.input[p.input().unwrap()].machine, facts, |air| air.source_profile())
            }
            p @ (Profile::Program | Profile::Image) => {
                geometry(&self.providers[p.dictionary().unwrap()].machine, facts, |air| {
                    air.source_profile()
                })
            }
            Profile::Byte => geometry(&self.byte.machine, facts, |air| air.source_profile()),
            profile => match self.computation.get(&profile).ok_or("native computation profile")? {
                ComputationKeys::Numeric(k) => {
                    geometry(&k.machine, facts, |air| air.source_profile())
                }
                ComputationKeys::Hash(k) => geometry(&k.machine, facts, |air| air.source_profile()),
            },
        }
    }

    pub(super) fn verify_shard(
        &self,
        shard: &Unit,
        context: &Digest<E>,
        challenges: &GlobalChallenges<E>,
    ) -> Result<(), &'static str> {
        let Unit {
            profile,
            ordinal,
            facts,
            members,
            registers,
            algebra,
            main,
            prep,
            opening,
            membership,
        } = shard;
        let profile = *profile;
        let ordinal = *ordinal;
        let descriptor = self.descriptor_for(profile, facts, members)?;
        let (logical, programs) =
            self.logical_shards(profile, ordinal, facts, members, challenges)?;
        let members_rows = logical.iter().map(LogicalUnit::rows).collect::<Vec<_>>();
        let geometry = compact_geometry(profile);
        let selected = if let Some(slot) = profile.dictionary() {
            self.providers[slot].selected_geometry(
                &facts.public,
                &facts.names,
                &facts.heights,
                membership,
                prep.len(),
            )?
        } else {
            if !prep.is_empty() || !membership.is_empty() {
                return Err("unexpected selected Prep");
            }
            Vec::new()
        };
        let selected_dims = selected
            .iter()
            .map(|p| {
                use rv32_air::static_provider as air;
                (
                    air::StaticAir { slot: p.slot }.identity(),
                    Dimensions { width: air::kind(p.slot).width(), height: 1 << p.height },
                )
            })
            .collect::<Vec<_>>();
        let prep_roots = selected
            .iter()
            .zip(&selected_dims)
            .map(|(claim, (_, dims))| {
                let mut bytes = [0u8; 32];
                for (dst, value) in bytes.chunks_exact_mut(2).zip(claim.root) {
                    let limb = u16::try_from(value.as_canonical_u32())
                        .map_err(|_| "selected Prep digest limb")?;
                    dst.copy_from_slice(&limb.to_le_bytes());
                }
                Ok((ByteDigest::from(bytes), vec![*dims]))
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        let fixed = logical
            .iter()
            .flat_map(|member| &self.key(member.profile).chip_information)
            .cloned()
            .collect::<Vec<_>>();
        let adjacency = rv32_air::row_adjacency(&facts.names);
        let suite = self.cpu.machine.config();
        let mut tape = hart_rows::shard_tape(suite, context, profile, ordinal, &descriptor);
        let mut linear = Vec::new();
        if profile == Profile::Cpu {
            let regs = registers.as_ref().ok_or("missing Cpu Twist proof")?;
            linear.extend(regs.replay(&facts.public, facts.heights[0], &mut tape)?);
        } else if registers.is_some() {
            return Err("unexpected Twist proof on non-Cpu shard");
        }
        let scope = hart_rows::Scope::new(
            challenges,
            &programs,
            &facts.heights,
            &members_rows,
            &linear,
            adjacency,
            geometry,
        )?;
        let point = scope.verify(
            algebra,
            main,
            |point| {
                let values = prover_core::engine::fixed::evaluate(&fixed, point)?
                    .ok_or("native analytic Prep")?;
                facts
                    .names
                    .iter()
                    .zip(&facts.heights)
                    .zip(&programs)
                    .map(|((name, &height), program)| {
                        let row = fixed
                            .iter()
                            .zip(&values)
                            .chain(selected_dims.iter().zip(prep))
                            .find(|((n, _), _)| n.name().as_ref() == name);
                        match row {
                            Some(((_, dims), values))
                                if dims.width == program.prep_width
                                    && values.len() == dims.width
                                    && dims.height == 1usize << height =>
                            {
                                Ok(values.clone())
                            }
                            None if program.prep_width == 0 => Ok(Vec::new()),
                            _ => Err("native Prep row geometry"),
                        }
                    })
                    .collect()
            },
            &mut tape,
        )?;
        if fixed
            .iter()
            .any(|(chip, _)| !facts.names.iter().any(|name| chip.name().as_ref() == name))
        {
            return Err("missing fixed Prep source");
        }
        let native_geometry = original_dimensions(facts, &programs);
        let values = opening_values(
            main,
            prep,
            algebra,
            &native_geometry,
            &scope.layout.sources,
            &point,
            geometry,
        )?;
        let directory = hart_rows::Originals::new(
            &prep_roots,
            facts.root,
            native_geometry,
            algebra.auxiliary.as_ref().map(|a| a.root),
            &scope.layout.sources,
            geometry,
        )?;
        directory.verify(suite, &mut tape, &point, &values, opening)
    }
}

fn group_field(profile: Profile, public: &[F]) -> Option<F> {
    if profile.input().is_some() {
        public.last().copied()
    } else {
        None
    }
}
