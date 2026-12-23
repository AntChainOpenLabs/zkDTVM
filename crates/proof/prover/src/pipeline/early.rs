//! Stream original roots during execution, then replay sealed facts for proofs.
const CPU_GROUP_WIDTH: usize = 5;

use super::{super::unit::NativeCommitFacts, originals::Originals};
use crate::{
    backend::CoreBackend,
    memory::SortedRamPacket,
    packet::{ClosedOutput, CommitPass, NativeSink, Registry, Sealed},
    static_keys::Demand,
    unit::{GroupRole, MainRows, Pending},
};
use ::protocol::interaction::native_request::{NATIVE_RELATION_BUDGETS, RELATION_BUDGET_NAMES};
use p3_matrix::Dimensions;
use pcs::whir::paired::CompactGeometry;
use prover_core::{
    engine::{
        cost::StageKind,
        working_set::{Ingress, Lease},
    },
    protocol::Challenge,
    schema::{
        manifest::{profile::Profile, tree::Digest, GlobalChallenges},
        range::{BYTE_DEMAND_CLASSES, MAX_BYTE_DEMAND, MAX_BYTE_SCOPES, MAX_NATIVE_POLES},
    },
    witness_diagnostics,
};
use rv64::{byte::ByteCounts, witness::DeviceWitness};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc,
    },
    thread::Scope,
    time::{Duration, Instant},
};

type Tail<W, R> = (Sealed<W, R>, [Vec<Dimensions>; 2]);

struct ProofJob<B: CoreBackend> {
    lane: usize,
    lanes: u8,
    prefetch_headroom: [usize; 2],
    packets: Vec<(usize, ReadyPacket<B>)>,
}

// Pin the initial CPU units to lane 0 to avoid contention during RAM sorting.
const DUAL_CPU_HEAD: u64 = 4;

enum ReadyPacket<B: CoreBackend> {
    Retained(Box<crate::unit::Pending<B>>),
    Replay(Sealed<B::Witness, B::Resident>, Vec<u8>),
}

impl<B: CoreBackend> ReadyPacket<B> {
    fn identity(&self) -> (Profile, u64) {
        match self {
            Self::Retained(pending) => (pending.profile, pending.ordinal),
            Self::Replay(packet, _) => packet.identity(),
        }
    }
}

struct ByteScope<W: DeviceWitness> {
    send_slots: u64,
    counts: Option<ByteCounts>,
    devices: Vec<Option<W::ByteCounts>>,
    _storage: Option<Lease>,
}

pub(super) enum NativeOutput {
    Single(ClosedOutput),
    Shared { group: crate::unit::Cohort, _storage: Vec<Lease> },
}
impl NativeOutput {
    pub fn covered(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Shared { group, .. } => group.members.len(),
        }
    }
}

fn worker_report_times() -> Option<(Instant, Instant)> {
    witness_diagnostics().then(|| {
        let body_end = Instant::now();
        (body_end, body_end)
    })
}

enum Finished<B: CoreBackend> {
    Manifest {
        packet: ReadyPacket<B>,
        facts: NativeCommitFacts,
        members: Vec<crate::unit::TailMember>,
        committed_at: Instant,
        byte_counts: Vec<(u8, ByteCounts)>,
        fragment_work: Option<crate::bridge::FragmentWork>,
        report_times: Option<(Instant, Instant)>,
    },
    Proof {
        index: usize,
        dispatched_lane: usize,
        output: NativeOutput,
    },
    RamPair {
        owner_rank: usize,
        packets: Box<[Pending<B>; 2]>,
        fragments: [crate::bridge::FragmentWork; 2],
        group_close: prover_core::engine::cost::WorkVector,
        report_times: Option<(Instant, Instant)>,
    },
}

enum Event<B: CoreBackend> {
    Finished(Result<Finished<B>, String>),
    Cancelled,
}

pub struct EarlyLane<'scope, 'env, B: CoreBackend> {
    scope: &'scope Scope<'scope, 'env>,
    registry: &'env Registry,
    regions: Option<&'env crate::bridge::PreparedRegions>,
    backend: &'env B,
    pub originals: Originals,
    pending: usize,
    pending_cpu: usize,
    placement: BTreeMap<(Profile, u64), usize>,
    active_workers: [usize; 2],
    inflight_manifest: [f64; 2],
    pinned_close: [f64; 2],
    manifest_jobs: BTreeMap<(Profile, u64), (f64, f64)>,
    finished: mpsc::Receiver<Event<B>>,
    report: mpsc::Sender<Event<B>>,
    cpu_retained: Option<(usize, Arc<AtomicUsize>)>,
    tails: BTreeMap<Profile, Tail<B::Witness, B::Resident>>,
    shared_ram_main: BTreeSet<u64>,
    sealed: Vec<ReadyPacket<B>>,
    replay: VecDeque<ProofJob<B>>,
    proved: BTreeMap<usize, NativeOutput>,
    limit: usize,
    manifest_limit: usize,
    started: Instant,
    last_main: Option<Instant>,
    byte_scopes: Vec<ByteScope<B::Witness>>,
    byte_assignments: BTreeMap<(Profile, u64), u8>,
    first_byte_demand: [u64; BYTE_DEMAND_CLASSES],
    lookup_poles: u64,
    input_global_sites: u64,
    relation_sites: [u64; NATIVE_RELATION_BUDGETS],
    profile_poles: [u64; prover_core::schema::manifest::profile::COUNT],
    ingress: Arc<Ingress>,
}

impl<'scope, 'env, B: CoreBackend> EarlyLane<'scope, 'env, B> {
    pub fn new(
        scope: &'scope Scope<'scope, 'env>,
        registry: &'env Registry,
        backend: &'env B,
        ingress: Arc<Ingress>,
        regions: Option<&'env crate::bridge::PreparedRegions>,
        scheduling: &crate::application::RuntimeConfig,
        started: Instant,
    ) -> Result<Self, String> {
        let (report, finished) = mpsc::channel();
        // CPU MMCS data retains full codewords. Keep space for the next proof
        // and its opening even when the host has a much larger overall budget.
        let cpu_retained = registry
            .cpu
            .working_set
            .as_ref()
            .filter(|_| !backend.uses_packed_originals())
            .map(|b| ((b.packet_limit() / 3).min(32 << 30), Arc::new(AtomicUsize::new(0))));
        for rank in 0..backend.worker_count() {
            backend.worker(rank).set_native_cpu_group_width(CPU_GROUP_WIDTH);
        }
        let mut lane = Self {
            scope,
            registry,
            backend,
            regions,
            originals: Originals::default(),
            pending: 0,
            pending_cpu: 0,
            finished,
            report,
            cpu_retained,
            tails: BTreeMap::new(),
            sealed: Vec::new(),
            replay: VecDeque::new(),
            shared_ram_main: BTreeSet::new(),
            placement: BTreeMap::new(),
            active_workers: [0; 2],
            inflight_manifest: [0.0; 2],
            pinned_close: [0.0; 2],
            manifest_jobs: BTreeMap::new(),
            proved: BTreeMap::new(),
            limit: scheduling.resident,
            manifest_limit: scheduling.manifest,
            started,
            last_main: None,
            ingress,
            byte_scopes: Vec::new(),
            byte_assignments: BTreeMap::new(),
            first_byte_demand: [0; BYTE_DEMAND_CLASSES],
            lookup_poles: 0,
            input_global_sites: 0,
            relation_sites: [0; NATIVE_RELATION_BUDGETS],
            profile_poles: [0; prover_core::schema::manifest::profile::COUNT],
        };
        lane.open_byte_scope()?;
        Ok(lane)
    }

    fn shared_width(&self, profile: Profile) -> usize {
        if profile == Profile::Cpu {
            CPU_GROUP_WIDTH
        } else {
            crate::unit::max_shared_members(profile)
        }
    }

    fn account_member(
        &mut self,
        profile: Profile,
        names: &[String],
        heights: &[usize],
    ) -> Result<(u64, [u64; BYTE_DEMAND_CLASSES]), String> {
        let inventory = self.registry.lookup_inventory(profile, names, heights)?;
        self.lookup_poles += inventory.poles;
        self.profile_poles[profile as usize] += inventory.poles;
        if self.lookup_poles > MAX_NATIVE_POLES - 1 {
            let breakdown = Profile::ALL
                .into_iter()
                .filter_map(|profile| {
                    let poles = self.profile_poles[profile as usize];
                    (poles != 0).then_some((profile, poles))
                })
                .collect::<Vec<_>>();
            return Err(format!(
                "native request lookup pole budget: {} > {}, by profile {breakdown:?}",
                self.lookup_poles,
                MAX_NATIVE_POLES - 1
            ));
        }
        self.input_global_sites += inventory.input_global_sites;
        if self.input_global_sites > MAX_BYTE_DEMAND {
            return Err(format!(
                "native request input_global_sites budget: {} > {MAX_BYTE_DEMAND}",
                self.input_global_sites
            ));
        }
        let budgets = self.relation_sites.iter_mut().zip(inventory.relation_sites);
        for (name, (total, sites)) in RELATION_BUDGET_NAMES.into_iter().zip(budgets) {
            *total += sites;
            if *total > MAX_BYTE_DEMAND {
                return Err(format!("native request {name} budget: {total} > {MAX_BYTE_DEMAND}"));
            }
        }
        Ok((inventory.byte_sends, inventory.byte_classes))
    }

    fn open_byte_scope(&mut self) -> Result<(), String> {
        if self.byte_scopes.len() == MAX_BYTE_SCOPES {
            return Err("native request exceeds the Byte scope limit".into());
        }
        let storage = self
            .registry
            .cpu
            .working_set
            .as_ref()
            .map(|budget| budget.reserve(ByteCounts::STORAGE_BYTES, "request Byte frequencies"))
            .transpose()?;
        self.byte_scopes.push(ByteScope {
            counts: None,
            devices: vec![None; self.backend.worker_count()],
            send_slots: 0,
            _storage: storage,
        });
        Ok(())
    }

    fn assign_byte_scope(
        &mut self,
        id: (Profile, u64),
        shape: &[(String, usize)],
    ) -> Result<(), String> {
        let (names, heights): (Vec<_>, Vec<_>) = shape.iter().cloned().unzip();
        let (sends, classes) = self.account_member(id.0, &names, &heights)?;
        let combined = core::array::from_fn(|i| self.first_byte_demand[i] + classes[i]);
        let chosen_scope = if combined.iter().all(|&count| count <= MAX_BYTE_DEMAND) {
            self.first_byte_demand = combined;
            0
        } else if let Some(index) = self.byte_scopes[1..]
            .iter()
            .position(|scope| scope.send_slots + sends <= MAX_BYTE_DEMAND)
        {
            index + 1
        } else {
            if sends > MAX_BYTE_DEMAND {
                return Err("native member Byte send capacity".into());
            }
            self.open_byte_scope()?;
            self.byte_scopes.len() - 1
        };
        self.byte_scopes[chosen_scope].send_slots += sends;
        self.byte_assignments.insert(id, chosen_scope as u8);
        Ok(())
    }

    fn device_byte_counts(
        &mut self,
        scope: u8,
        lane: usize,
    ) -> Result<Option<<B::Witness as DeviceWitness>::ByteCounts>, &'static str> {
        let counts = &mut self.byte_scopes[usize::from(scope)].devices[lane];
        if counts.is_none() {
            *counts = self.backend.worker(lane).allocate_byte_counts()?;
        }
        Ok(counts.clone())
    }

    fn merge_byte_counts(&mut self, scope: u8, counts: ByteCounts) {
        let target = &mut self.byte_scopes[usize::from(scope)].counts;
        if let Some(target) = target {
            target.merge(counts);
        } else {
            *target = Some(counts);
        }
    }

    fn spawn(
        &mut self,
        lane: usize,
        work: impl FnOnce() -> Result<Finished<B>, String> + Send + 'scope,
    ) -> Result<(), String> {
        let report = self.report.clone();
        std::thread::Builder::new()
            .spawn_scoped(self.scope, move || {
                let mut result = catch_unwind(AssertUnwindSafe(work))
                    .unwrap_or_else(|_| Err("native worker panicked".into()));
                match &mut result {
                    Ok(Finished::Manifest { report_times: Some((_, send)), .. })
                    | Ok(Finished::RamPair { report_times: Some((_, send)), .. }) => {
                        *send = Instant::now();
                    }
                    _ => {}
                }
                let _ = report.send(Event::Finished(result));
            })
            .map_err(|error| format!("start native worker: {error}"))?;
        // Only a successfully started worker owes the lane a completion.
        self.pending += 1;
        self.active_workers[lane] += 1;
        Ok(())
    }

    pub(super) fn wake_on_cancel(&self) -> impl Fn() + use<B> {
        let report = self.report.clone();
        move || {
            let _ = report.send(Event::Cancelled);
        }
    }

    fn retire(&mut self, event: Event<B>) -> Result<(), String> {
        let Event::Finished(result) = event else { return Ok(()) };
        self.pending -= 1;
        match result? {
            Finished::Manifest {
                packet,
                facts,
                members,
                committed_at,
                byte_counts,
                fragment_work,
                report_times,
            } => {
                let received = report_times.map(|_| Instant::now());
                let (profile, ordinal) = packet.identity();
                let lane = self.placement[&(profile, ordinal)];
                self.active_workers[lane] -= 1;
                let (manifest, pinned) = self.manifest_jobs.remove(&(profile, ordinal)).unwrap();
                self.inflight_manifest[lane] -= manifest;
                self.pinned_close[lane] -= pinned;
                let portable = matches!(
                    &packet,
                    ReadyPacket::Retained(pending) if pending.original_portable(self.backend.worker(lane))
                );
                if let Some(fragment) = fragment_work.filter(|_| !portable) {
                    self.pinned_close[lane] +=
                        self.backend.device_rates().price(&fragment.ops).lane_exec;
                }
                if profile == Profile::Cpu {
                    self.pending_cpu -= 1;
                }
                if matches!(profile, Profile::Byte | Profile::Program | Profile::Image) {
                    self.account_member(profile, &facts.names, &facts.heights)?;
                }
                let host_bins = byte_counts.len();
                let merging = report_times.map(|_| Instant::now());
                for (scope, counts) in byte_counts {
                    self.merge_byte_counts(scope, counts);
                }
                let merged = report_times.map(|_| Instant::now());
                self.originals.publish(
                    self.registry,
                    profile,
                    ordinal,
                    &facts,
                    members,
                    fragment_work,
                )?;
                self.last_main = self.last_main.max(Some(committed_at));
                self.sealed.push(packet);
                if let (Some((body, send)), Some(rx), Some(begin), Some(end)) =
                    (report_times, received, merging, merged)
                {
                    let ns = |t: Instant| t.duration_since(self.started).as_nanos();
                    tracing::debug!(target: "zkdtvm::diagnostics",
                        "BYTE_RETIRE profile={profile:?} ordinal={ordinal} root_ns={} body_end_ns={} send_ns={} received_ns={} host_bins={host_bins} merge_begin_ns={} merge_end_ns={} published_ns={}",
                        ns(committed_at), ns(body), ns(send), ns(rx), ns(begin), ns(end),
                        self.started.elapsed().as_nanos());
                }
            }
            Finished::Proof { index, dispatched_lane, output } => {
                self.active_workers[dispatched_lane] -= 1;
                self.proved.insert(index, output);
            }
            Finished::RamPair { owner_rank, packets, fragments, group_close, report_times } => {
                self.active_workers[owner_rank] -= 1;
                self.pinned_close[owner_rank] +=
                    self.backend.device_rates().price(&group_close).lane_exec;
                for (mut packet, fragment) in (*packets).into_iter().zip(fragments) {
                    let (manifest, pinned) =
                        self.manifest_jobs.remove(&(packet.profile, packet.ordinal)).unwrap();
                    self.inflight_manifest[owner_rank] -= manifest;
                    self.pinned_close[owner_rank] -= pinned;
                    let merging = report_times.map(|_| Instant::now());
                    let host_bins = packet.byte_counts.len();
                    for (scope, counts) in packet.byte_counts.drain(..) {
                        self.merge_byte_counts(scope, counts);
                    }
                    let merged = report_times.map(|_| Instant::now());
                    self.originals.publish(
                        self.registry,
                        packet.profile,
                        packet.ordinal,
                        &packet.facts,
                        Vec::new(),
                        Some(fragment),
                    )?;
                    self.last_main = self.last_main.max(Some(packet.committed_at));
                    if let (Some((body, send)), Some(begin), Some(end)) =
                        (report_times, merging, merged)
                    {
                        let ns = |t: Instant| t.duration_since(self.started).as_nanos();
                        tracing::debug!(target: "zkdtvm::diagnostics",
                            "BYTE_PAIR ordinal={} root_ns={} body_end_ns={} send_ns={} host_bins={host_bins} merge_begin_ns={} merge_end_ns={} published_ns={}",
                            packet.ordinal, ns(packet.committed_at), ns(body), ns(send), ns(begin),
                            ns(end), self.started.elapsed().as_nanos());
                    }
                    self.sealed.push(ReadyPacket::Retained(Box::new(packet)));
                }
            }
        }
        Ok(())
    }

    fn retire_ready(&mut self) -> Result<(), String> {
        while let Ok(event) = self.finished.try_recv() {
            self.retire(event)?;
        }
        Ok(())
    }

    pub fn join(&mut self) -> Result<(), String> {
        self.drain(false)
    }

    fn drain(&mut self, trace_byte: bool) -> Result<(), String> {
        let mut first_error = None;
        while self.pending != 0 {
            let waiting = trace_byte.then(|| self.started.elapsed());
            let event = self.finished.recv().expect("native completion channel");
            let received = trace_byte.then(|| self.started.elapsed());
            if let Err(error) = self.retire(event) {
                first_error.get_or_insert(error);
            }
            if let (Some(begin), Some(rx)) = (waiting, received) {
                tracing::debug!(target: "zkdtvm::diagnostics",
                    "BYTE_DRAIN wait_begin_ns={} received_ns={} retired_ns={} remaining={}",
                    begin.as_nanos(), rx.as_nanos(), self.started.elapsed().as_nanos(), self.pending);
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    pub fn commit_facts(&mut self) -> Result<Duration, String> {
        let trace_byte = witness_diagnostics();
        let entering = trace_byte.then(|| self.started.elapsed());
        let pending = self.pending;
        self.drain(trace_byte)?;
        if let Some(begin) = entering {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "BYTE_JOIN pending={pending} enter_ns={} joined_ns={}",
                begin.as_nanos(), self.started.elapsed().as_nanos());
        }
        let mut scopes = std::mem::take(&mut self.byte_scopes);
        for (scope, accumulator) in scopes.iter_mut().enumerate() {
            let mut counts = accumulator.counts.take().unwrap_or_default();
            for (rank, device) in accumulator.devices.iter_mut().enumerate() {
                if let Some(device) = device.take() {
                    let begin = trace_byte.then(|| self.started.elapsed());
                    let bins = self.backend.worker(rank).read_byte_counts(&device)?;
                    let read = trace_byte.then(|| self.started.elapsed());
                    counts.merge_native_bins(&bins);
                    let merged = trace_byte.then(|| self.started.elapsed());
                    drop(bins);
                    drop(device);
                    if let (Some(begin), Some(read), Some(merged)) = (begin, read, merged) {
                        tracing::debug!(target: "zkdtvm::diagnostics",
                            "BYTE_DEVICE scope={scope} rank={rank} read_begin_ns={} read_end_ns={} merge_end_ns={} released_ns={}",
                            begin.as_nanos(), read.as_nanos(), merged.as_nanos(),
                            self.started.elapsed().as_nanos());
                    }
                }
            }
            self.submit(self.registry, Sealed::Byte { scope: scope as u8, counts })?;
        }
        self.join()?;
        self.ingress.finish();
        if prover_core::diag_enabled() {
            let byte_sends = scopes.iter().map(|scope| scope.send_slots).collect::<Vec<_>>();
            tracing::debug!(
                target: "zkdtvm::diagnostics",
                "ZKDTVM_HART_REQUEST_LOOKUPS poles={} byte_scopes={} input_global_sites={} relation_sites={:?} byte_demand={:?} byte_sends={byte_sends:?}",
                self.lookup_poles,
                scopes.len(),
                self.input_global_sites,
                self.relation_sites,
                self.first_byte_demand
            );
        }
        self.byte_scopes = scopes;
        let ready = self.last_main.ok_or("empty native manifest")?;
        Ok(ready.duration_since(self.started))
    }

    fn commit_tails(&mut self) -> Result<(), String> {
        use prover_core::engine::hart_rows::bundle_fits;
        let area = |dims: &[Dimensions]| dims.iter().map(|d| d.width * d.height).sum::<usize>();
        let mut tails = std::mem::take(&mut self.tails).into_values().collect::<Vec<_>>();
        tails.sort_by_key(|(packet, dimensions)| {
            let profile = packet.identity().0;
            (profile.optional_tail(), std::cmp::Reverse(area(&dimensions[0])), profile)
        });
        let mut packs = Vec::<(Vec<Sealed<B::Witness, B::Resident>>, [Vec<Dimensions>; 2])>::new();
        for (packet, [main, auxiliary]) in tails {
            let mut accepted = None;
            for (index, (_, [mm, aa])) in packs.iter().enumerate() {
                let main = mm.iter().chain(&main).copied().collect::<Vec<_>>();
                let auxiliary = aa.iter().chain(&auxiliary).copied().collect::<Vec<_>>();
                if bundle_fits(&main, &auxiliary) {
                    accepted = Some((index, [main, auxiliary]));
                    break;
                }
            }
            if let Some((index, dimensions)) = accepted {
                let (members, capacity) = &mut packs[index];
                members.push(packet);
                *capacity = dimensions;
            } else if !packet.identity().0.optional_tail() {
                packs.push((vec![packet], [main, auxiliary]));
            } else {
                self.enqueue(packet)?;
            }
        }
        for (ordinal, (mut members, [main, auxiliary])) in packs.into_iter().enumerate() {
            if prover_core::diag_enabled() {
                tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_HART_TAIL_BUNDLE ordinal={ordinal} members={} main_cells={} auxiliary_cells={}",
                    members.len(), area(&main), area(&auxiliary) / 5);
            }
            members.sort_by_key(Sealed::identity);
            self.enqueue(Sealed::TailBundle { ordinal: ordinal as u64, members })?;
        }
        Ok(())
    }

    pub fn group_candidates(
        &self,
        challenges: &GlobalChallenges<Challenge>,
    ) -> Result<(Vec<crate::bridge::GroupChoices>, usize), String> {
        let mut choices =
            vec![crate::bridge::GroupChoices::default(); self.originals.entries.len()];
        let Some(regions) = self.regions.filter(|_| self.backend.uses_packed_originals()) else {
            for choice in &mut choices {
                choice.single_lanes = 1;
            }
            return Ok((choices, usize::MAX));
        };
        let capacities = (0..self.backend.worker_count())
            .map(|i| self.backend.worker(i).resident_group_capacity())
            .collect::<Result<Vec<_>, _>>()?;
        let by_id = self
            .sealed
            .iter()
            .filter_map(|packet| {
                let ReadyPacket::Retained(pending) = packet else {
                    return None;
                };
                Some((packet.identity(), pending.as_ref()))
            })
            .collect::<BTreeMap<_, _>>();
        let lanes = self
            .originals
            .entries
            .iter()
            .map(|entry| {
                let id = (entry.profile, entry.ordinal);
                let lane = self.placement[&id];
                if capacities.len() == 2
                    && by_id
                        .get(&id)
                        .is_some_and(|packet| packet.original_portable(self.backend.worker(lane)))
                {
                    0b11
                } else {
                    1 << lane
                }
            })
            .collect::<Vec<_>>();
        let mut estimates = BTreeMap::new();
        for (at, entry) in self.originals.entries.iter().enumerate() {
            let lane = self.placement[&(entry.profile, entry.ordinal)];
            choices[at].lane = lane;
            choices[at].single_lanes = lanes[at];
            if entry.profile == Profile::SortedRam {
                if self.shared_ram_main.contains(&entry.ordinal) {
                    let pair = &self.originals.entries[at..at + 2];
                    let shapes = pair
                        .iter()
                        .map(|e| {
                            let (name, height, ..) = by_id[&(e.profile, e.ordinal)].group_shape();
                            (name, height.ilog2() as usize)
                        })
                        .collect::<Vec<_>>();
                    let work = regions.estimate_group(
                        self.registry,
                        GroupRole::Uniform(entry.profile),
                        &shapes,
                    )?;
                    choices[at].candidates[0] = Some(crate::bridge::GroupCandidate {
                        work,
                        lanes: lanes[at] & lanes[at + 1],
                        prefetch_headroom: if capacities.len() == 2 {
                            [0; 2]
                        } else {
                            [usize::MAX; 2]
                        },
                    });
                    choices[at + 1].shared_main_follower = true;
                }
                continue;
            }
            let mut max_members = self.shared_width(entry.profile);
            if capacities.len() == 2
                && entry.profile == Profile::Cpu
                && entry.ordinal < DUAL_CPU_HEAD
            {
                max_members = max_members.min((DUAL_CPU_HEAD - entry.ordinal) as usize);
            }
            if max_members < 2 {
                continue;
            }
            // A trailing WideHigh shard can pair with a single ByteMem shard.
            // Keep both singleton choices for region, placement and workspace limits.
            let allow_high_byte_pair = entry.profile == Profile::WideHigh
                && entry.ordinal % 2 == 0
                && self
                    .originals
                    .entries
                    .get(at + 2)
                    .is_none_or(|next| next.profile != Profile::ByteMem);
            let candidates = self.originals.entries[at..]
                .iter()
                .take(max_members)
                .take_while(|next| {
                    next.profile == entry.profile
                        || (allow_high_byte_pair
                            && next.profile == Profile::ByteMem
                            && next.ordinal == 0)
                })
                .map_while(|next| by_id.get(&(next.profile, next.ordinal)).copied())
                .collect::<Vec<_>>();
            for count in 2..=candidates.len() {
                let group = &candidates[..count];
                let Some(role) = Pending::shared_role(group) else {
                    continue;
                };
                let possible =
                    lanes[at..at + count].iter().fold(0b11, |common, &mask| common & mask);
                if possible == 0 {
                    continue;
                }
                let shapes = group.iter().map(|p| p.group_shape()).collect::<Vec<_>>();
                let mut fit = 0;
                let mut prefetch_headroom = [0; 2];
                for (rank, &capacity) in capacities.iter().enumerate() {
                    if possible & (1 << rank) == 0 {
                        continue;
                    }
                    let key = (rank, role, shapes.clone());
                    let required = match estimates.entry(key) {
                        std::collections::btree_map::Entry::Occupied(known) => *known.get(),
                        std::collections::btree_map::Entry::Vacant(slot) => {
                            *slot.insert(Pending::shared_bytes(
                                group,
                                self.registry,
                                self.backend.worker(rank),
                                challenges,
                                capacity,
                            )?)
                        }
                    };
                    if count >= 4 && prover_core::diag_enabled() {
                        tracing::debug!(target: "zkdtvm::diagnostics",
                            "ZKDTVM_GROUP_FIT at={at} members={count} rank={rank} required={required:?} capacity={capacity} profile={:?}", entry.profile);
                    }
                    if let Some(headroom) = required.and_then(|bytes| capacity.checked_sub(bytes)) {
                        fit |= 1 << rank;
                        prefetch_headroom[rank] =
                            if capacities.len() == 2 { headroom } else { usize::MAX };
                    }
                }
                if fit != 0 {
                    let shapes = shapes
                        .iter()
                        .map(|&(name, height, ..)| (name, height.ilog2() as usize))
                        .collect::<Vec<_>>();
                    choices[at].candidates[count - 2] = Some(crate::bridge::GroupCandidate {
                        work: regions.estimate_group(self.registry, role, &shapes)?,
                        lanes: fit,
                        prefetch_headroom,
                    });
                }
            }
        }
        Ok((choices, capacities.into_iter().min().unwrap_or(usize::MAX)))
    }

    pub(super) fn close_hart(
        &mut self,
        header: prover_core::schema::manifest::physical::Header,
        final_cv: Digest,
        context: &Digest<Challenge>,
        gamma: &GlobalChallenges<Challenge>,
    ) -> Result<super::HartProofBundle, String> {
        let count = self.originals.entries.len();
        if header.total()? != count as u64 {
            return Err("native physical header inventory".into());
        }
        self.start_proofs((0..count).map(|at| (at, 1, None)), &[])?;
        let mut slots = Vec::with_capacity(count);
        slots.resize_with(count, || None);
        let stop = AtomicBool::new(false);
        for _ in 0..count {
            let (at, closed) =
                self.ready_leaf(&stop, context, gamma)?.ok_or("missing native proof")?;
            let NativeOutput::Single(closed) = closed else {
                return Err("shared native proof in the Hart receipt path".into());
            };
            let slot = slots.get_mut(at).ok_or("unassigned native fragment")?;
            if slot.is_some() {
                return Err("duplicate native fragment".into());
            }
            *slot = Some(closed);
        }
        self.join()?;
        let mut proof = super::HartProofBundle::new(header, final_cv);
        proof.regions.reserve(count);
        for slot in slots {
            let closed = slot.ok_or("missing native proof")?;
            proof.regions.push(closed.region);
            proof.storage.extend(closed.storage);
        }
        Ok(proof)
    }

    pub fn start_proofs(
        &mut self,
        order: impl IntoIterator<Item = (usize, usize, Option<usize>)>,
        choices: &[crate::bridge::GroupChoices],
    ) -> Result<(), String> {
        let mut by_id = self
            .sealed
            .drain(..)
            .map(|packet| (packet.identity(), packet))
            .collect::<BTreeMap<_, _>>();
        for (at, size, selected_lane) in order {
            let group = (at..at + size)
                .map(|index| {
                    let entry = &self.originals.entries[index];
                    by_id
                        .remove(&(entry.profile, entry.ordinal))
                        .map(|packet| (index, packet))
                        .ok_or("unassigned native proof group")
                })
                .collect::<Result<Vec<_>, _>>()?;
            let preferred = self.placement[&group[0].1.identity()];
            let lanes = choices.get(at).map_or(1 << preferred, |choice| choice.lanes(size));
            let lane = selected_lane.unwrap_or(preferred);
            debug_assert!(lanes & (1 << lane) != 0);
            let prefetch_headroom = if size == 1 {
                [usize::MAX; 2]
            } else {
                choices[at].candidates[size - 2].unwrap().prefetch_headroom
            };
            self.replay.push_back(ProofJob { lane, lanes, prefetch_headroom, packets: group });
        }
        if !by_id.is_empty() {
            return Err("unassigned sealed replay facts".into());
        }
        Ok(())
    }

    fn fill_proofs(
        &mut self,
        context: &Digest<Challenge>,
        gamma: &GlobalChallenges<Challenge>,
    ) -> Result<(), String> {
        while self.pending < self.limit {
            let dual = self.backend.worker_count() == 2;
            let available = self.replay.iter().enumerate().find_map(|(slot, group)| {
                let lane = group.lane;
                (!dual || self.active_workers[lane] == 0).then_some((slot, lane))
            });
            let Some((slot, lane)) = available.or_else(|| {
                let idle = self.active_workers.iter().position(|&active| active == 0)?;
                self.replay
                    .iter()
                    .position(|job| job.lanes & (1 << idle) != 0)
                    .map(|slot| (slot, idle))
            }) else {
                break;
            };
            let ProofJob { packets: group, prefetch_headroom, .. } =
                self.replay.remove(slot).unwrap();
            let index = group[0].0;
            let entries = group
                .iter()
                .map(|(i, _)| {
                    let entry = &self.originals.entries[*i];
                    (entry.profile, entry.ordinal, entry.descriptor.clone())
                })
                .collect::<Vec<_>>();
            let registry = self.registry;
            let backend = self.backend.worker(lane);
            let started = self.started;
            let context = *context;
            let gamma = gamma.clone();
            self.spawn(lane, move || {
                let begin = started.elapsed().as_secs_f64();
                let mut packets = group.into_iter().zip(&entries).map(|((_, packet), (profile, _, descriptor))| {
                    let committed = match packet {
                        ReadyPacket::Retained(pending) => *pending,
                        ReadyPacket::Replay(packet, scopes) => {
                            let (profile, ordinal) = packet.identity();
                            let before = Instant::now();
                            let rebuilt = packet.commit_unit(registry, backend, CommitPass::Proof, &scopes, &[])?;
                            tracing::debug!(target:"zkdtvm::diagnostics", "MAIN_REBUILD profile={profile:?} ordinal={ordinal} elapsed_ns={}", before.elapsed().as_nanos());
                            rebuilt
                        },
                    };
                    if *descriptor != registry.descriptor_for(*profile, &committed.facts, &committed.members)? {
                        return Err("replayed native unit changed its original commitment".into());
                    }
                    Ok(committed)
                }).collect::<Result<Vec<_>, String>>()?;
                pcs::whir::profile::reset();
                let closing = Instant::now();
                let output = if packets.len() == 1 {
                    let output = packets.pop().unwrap().prove(registry, backend, &context, &gamma)?;
                    NativeOutput::Single(output)
                } else {
                    let (proof, storage) = crate::unit::Pending::prove_group(packets, registry, backend, &context, &gamma)?;
                    NativeOutput::Shared { group: proof, _storage: storage }
                };
                if prover_core::diag_enabled() {
                    let (profile, ordinal, _) = entries[0];
                    if matches!(&output, NativeOutput::Shared { group, .. }
                        if group.role == GroupRole::HighByte)
                    {
                        tracing::debug!(target:"zkdtvm::diagnostics",
                            "ZKDTVM_HIGH_BYTE_PAIR high={ordinal} byte={} lane={lane}", entries[1].1);
                    }
                    tracing::debug!(target: "zkdtvm::diagnostics",
                        "ZKDTVM_HART_NATIVE_CLOSE profile={profile:?} ordinal={ordinal} members={} lane={lane} begin={begin:.6} rows_begin={:.6} end={:.6} profile_ms={:?}",
                        entries.len(), closing.duration_since(started).as_secs_f64(),
                        started.elapsed().as_secs_f64(), pcs::whir::profile::take());
                }
                Ok(Finished::Proof { index, dispatched_lane: lane, output })
            })?;
            let next = if dual {
                self.replay.iter_mut().find(|group| group.lane == lane)
            } else {
                self.replay.front_mut()
            };
            if let Some(next) = next {
                let mut originals = next
                    .packets
                    .iter_mut()
                    .filter_map(|(_, packet)| match packet {
                        ReadyPacket::Retained(pending) => pending.request_original(),
                        ReadyPacket::Replay(_, _) => None,
                    })
                    .collect::<Vec<_>>();
                if self
                    .backend
                    .worker(lane)
                    .prefetch_originals(&mut originals, prefetch_headroom[lane])?
                {
                    next.lanes = 1 << lane;
                }
            }
        }
        Ok(())
    }

    pub fn ready_leaf(
        &mut self,
        stop: &AtomicBool,
        context: &Digest<Challenge>,
        gamma: &GlobalChallenges<Challenge>,
    ) -> Result<Option<(usize, NativeOutput)>, String> {
        loop {
            if stop.load(Ordering::Acquire) {
                return Ok(None);
            }
            self.retire_ready()?;
            if let Some(ready) = self.proved.pop_first() {
                return Ok(Some(ready));
            }
            self.fill_proofs(context, gamma)?;
            if self.pending == 0 {
                return Err("missing replayed native unit".into());
            }
            let event = self.finished.recv().expect("native completion channel");
            self.retire(event)?;
        }
    }
}

impl<B: CoreBackend> NativeSink for EarlyLane<'_, '_, B> {
    type Witness = B::Witness;
    type Resident = B::Resident;

    fn stage_replayed_ram<R>(
        &mut self,
        produce: impl FnOnce(&mut Self, mpsc::Sender<crate::backend::RamReplay>) -> Result<R, String>,
    ) -> Result<(R, crate::backend::RamInput<B::Witness>), String> {
        let backend = self.backend;
        // The effects already hold WorkingSet credit. Publication must not
        // wait for the upload worker to make room in a second queue.
        let (send, receive) = mpsc::channel();
        std::thread::scope(|scope| {
            let prepared = scope.spawn(|| backend.stage_ram(receive));
            let result = produce(self, send);
            let prepared = prepared.join().map_err(|_| "RAM staging worker panicked")??;
            Ok((result?, prepared))
        })
    }

    fn allocate_program_counts(
        &self,
        size: usize,
    ) -> Result<<B::Witness as DeviceWitness>::ProgramCounts, &'static str> {
        self.backend.allocate_program_counts(size)
    }

    fn program_witness(
        &mut self,
        source: &<B::Witness as DeviceWitness>::ProgramCounts,
        capacity: usize,
    ) -> Result<Vec<Option<prover_core::engine::raw::BackendTrace<B::Resident>>>, String> {
        let wait_start = Instant::now();
        while self.pending_cpu != 0 {
            let event = self.finished.recv().expect("native completion channel");
            self.retire(event)?;
        }
        if prover_core::diag_enabled() {
            tracing::debug!(target:"zkdtvm::diagnostics", "PROGRAM_CPU_DRAIN wait_ns={}", wait_start.elapsed().as_nanos());
        }
        self.backend.program_witness(source, capacity).map_err(Into::into)
    }

    fn image_witness(
        &mut self,
        source: &<B::Witness as DeviceWitness>::ImageCounts,
        capacity: usize,
    ) -> Result<Vec<Option<prover_core::engine::raw::BackendTrace<B::Resident>>>, String> {
        self.backend.image_witness(source, capacity).map_err(Into::into)
    }

    fn prepare_ram_while<R>(
        &mut self,
        image: &<B::Witness as DeviceWitness>::RamImage,
        effects: crate::backend::RamInput<B::Witness>,
        capacity: usize,
        publish: impl FnOnce(&mut Self) -> Result<R, String>,
    ) -> Result<(rv64::witness::RamPlan<B::Witness>, R), String> {
        let backend = self.backend;
        std::thread::scope(|scope| {
            let sort = scope.spawn(move || backend.prepare_ram(image, effects, capacity));
            let published = publish(self)?;
            let sorted = sort.join().map_err(|_| "native RAM sort worker panicked")??;
            Ok((sorted, published))
        })
    }

    fn admits_reader(&self, profile: Profile, members: &[&[(String, usize)]]) -> bool {
        self.regions.is_none_or(|r| {
            r.admits_native(
                self.registry,
                profile,
                members,
                self.backend.execution_topology().device_offloaded_codewords,
            )
        })
    }

    fn finish_tails(&mut self) -> Result<(), String> {
        self.commit_tails()
    }

    fn submit_ram_accesses(
        &mut self,
        registry: &Registry,
        accesses: Vec<SortedRamPacket<B::Witness>>,
        demand: Demand<B::Witness>,
    ) -> Result<(), String> {
        use prover_core::schema::manifest::physical::left_count;
        for packet in &accesses {
            self.assign_byte_scope(
                (Profile::SortedRam, packet.ordinal),
                &[registry.sorted_ram.packet_shape(packet)],
            )?;
        }
        let start =
            self.placement.keys().take_while(|(profile, _)| *profile < Profile::SortedRam).count();
        let dual = self.backend.worker_count() == 2;
        let pairing = self.backend.uses_packed_originals() && self.regions.is_some();
        let boundaries = |total| {
            let cut = left_count(total);
            [
                Some(cut),
                (dual && cut > 1).then(|| left_count(cut)),
                (dual && total - cut > 1).then(|| cut + left_count(total - cut)),
            ]
            .map(|index| index.filter(|&i| i > start && i < start + accesses.len()))
        };
        let byte_providers = self.byte_scopes.len();
        let pending = self.placement.len() + accesses.len() + byte_providers;
        let cuts = boundaries(pending);
        let mut demand = Some(demand);
        // Static demand may omit empty catalogs. When none of its possible
        // counts change the access cuts, access pairs and the tail copy can
        // start while Program still waits for the last CPU witness writers.
        let static_blocks =
            registry.facts.catalogs.iter().map(|catalog| catalog.blocks.len()).sum::<usize>();
        if !(dual && pairing && (1..=static_blocks).all(|n| boundaries(pending + n) == cuts)) {
            demand.take().unwrap().prove(registry, self)?;
        }
        let cuts = boundaries(self.placement.len() + accesses.len() + byte_providers);
        let can_pair = |index: usize,
                        first: &SortedRamPacket<B::Witness>,
                        next: &SortedRamPacket<B::Witness>| {
            !cuts.contains(&Some(start + index + 1)) && first.height() == next.height()
        };
        let mut split_at = None;
        if dual && pairing {
            let mut pair_starts = Vec::new();
            let mut index = 0;
            while index + 1 < accesses.len() {
                if can_pair(index, &accesses[index], &accesses[index + 1]) {
                    pair_starts.push(index);
                    index += 2;
                } else {
                    index += 1;
                }
            }
            if pair_starts.len() >= 2 {
                split_at = Some(pair_starts[pair_starts.len() / 2]);
            }
        }
        let backend = self.backend;
        std::thread::scope(|scope| {
            let mut tail =
                split_at.and_then(|index| accesses[index].access_cut()).map(|(source, cut)| {
                    let source = source.clone();
                    scope.spawn(move || backend.copy_ram_access_tail(&source, cut))
                });
            if tail.is_none() {
                if let Some(demand) = demand.take() {
                    demand.prove(registry, self)?;
                }
            }
            let mut submitted = 0;
            let mut packets = VecDeque::from(accesses);
            while let Some(mut first) = packets.pop_front() {
                let index = submitted;
                submitted += 1;
                if let Some(copy) = tail.take_if(|_| split_at == Some(index)) {
                    if let Some(replica) =
                        copy.join().map_err(|_| "RAM access tail copy panicked")??
                    {
                        first.set_access_source(&replica);
                        for packet in &mut packets {
                            packet.set_access_source(&replica);
                        }
                    }
                }
                let owner = first.owner_rank(backend);
                if pairing
                    && packets.front().is_some_and(|next| {
                        can_pair(index, &first, next) && owner == next.owner_rank(backend)
                    })
                {
                    self.enqueue_ram_pair(
                        [first, packets.pop_front().unwrap()],
                        owner.unwrap_or(0),
                    )?;
                    submitted += 1;
                } else {
                    self.submit(registry, Sealed::SortedRam(first))?;
                }
            }
            if let Some(demand) = demand {
                demand.prove(registry, self)?;
            }
            Ok(())
        })
    }

    // CPU row writers can start before the packets are assigned a lane.
    fn prepare_computations(&self, packets: &mut [crate::packing::Packet]) -> Result<(), String> {
        let Some(budget) = &self.registry.cpu.working_set else { return Ok(()) };
        for packet in packets {
            if !matches!(
                packet.profile,
                Profile::K1Recover
                    | Profile::Jumpdest
                    | Profile::Copy32
                    | Profile::StoreU32Zext256
                    | Profile::ShaCompress
                    | Profile::ShaCompressRounds
                    | Profile::ShaExtend
                    | Profile::ShaExtendRounds
            ) || packet.has_writer()
            {
                continue;
            }
            let geometry = self.registry.original_geometry(packet.profile, &packet.shapes)?;
            let cells = geometry.iter().map(|shape| shape.width * shape.height).sum();
            packet.prepare_cpu_rows(
                self.scope,
                budget,
                cells,
                self.backend.uses_packed_originals(),
            );
        }
        Ok(())
    }

    fn submit(
        &mut self,
        _: &Registry,
        mut packet: Sealed<B::Witness, B::Resident>,
    ) -> Result<(), String> {
        let id = packet.identity();
        let profile = id.0;
        if prover_core::diag_enabled() {
            tracing::debug!(target:"zkdtvm::diagnostics", "MAIN_PACKET profile={profile:?} ordinal={} ready_ns={}", id.1, self.started.elapsed().as_nanos());
        }
        if !self.byte_assignments.contains_key(&id) {
            if let Some(shape) = packet.main_shape(self.registry) {
                self.assign_byte_scope(id, &shape)?;
            }
        }
        match &mut packet {
            Sealed::Computation(packet) => {
                self.prepare_computations(std::slice::from_mut(packet))?
            }
            Sealed::Input { packet, profile, .. } => {
                if let Some(budget) = &self.registry.cpu.working_set {
                    packet.prepare_input(self.scope, budget, *profile);
                }
            }
            _ => {}
        }
        if let Some((previous, _)) = self.tails.remove(&profile) {
            self.enqueue(previous)?;
        }
        if let Some(dimensions) = packet.tail_dimensions(self.registry)? {
            if let (Sealed::Computation(packet), Some(budget)) =
                (&mut packet, &self.registry.cpu.working_set)
            {
                let cells = dimensions[0].iter().map(|d| d.width * d.height).sum();
                packet.prepare_cpu_rows(
                    self.scope,
                    budget,
                    cells,
                    self.backend.uses_packed_originals(),
                );
            }
            self.tails.insert(profile, (packet, dimensions));
            return Ok(());
        }
        self.enqueue(packet)
    }
}

impl<B: CoreBackend> EarlyLane<'_, '_, B> {
    fn enqueue_ram_pair(
        &mut self,
        packets: [SortedRamPacket<B::Witness>; 2],
        owner_rank: usize,
    ) -> Result<(), String> {
        self.retire_ready()?;
        while self.pending >= self.manifest_limit {
            let event = self.finished.recv().expect("native completion channel");
            self.retire(event)?;
        }
        self.shared_ram_main.insert(packets[0].ordinal);
        let registry = self.registry;
        let shapes = packets.each_ref().map(|packet| registry.sorted_ram.packet_shape(packet));
        let mut logical = Vec::with_capacity(2);
        for shape in &shapes {
            logical.extend(
                registry.original_geometry(Profile::SortedRam, std::slice::from_ref(shape))?,
            );
        }
        let mut manifest = registry.main_commit_ops(&logical, CompactGeometry::CORE)?;
        let duration = self.backend.device_rates().price(&manifest).lane_exec;
        manifest.kind = StageKind::NativeClose;
        let close = self.backend.device_rates().price(&manifest).lane_exec;
        for (index, packet) in packets.iter().enumerate() {
            let id = (Profile::SortedRam, packet.ordinal);
            let charges = if index == 0 { (duration, close) } else { (0.0, 0.0) };
            self.manifest_jobs.insert(id, charges);
            self.placement.insert(id, owner_rank);
        }
        self.inflight_manifest[owner_rank] += duration;
        self.pinned_close[owner_rank] += close;
        let backend = self.backend.worker(owner_rank);
        let regions = self.regions.expect("shared Main requires a recursive proof");
        let scopes = packets.each_ref().map(|packet| {
            self.byte_assignments.remove(&(Profile::SortedRam, packet.ordinal)).unwrap()
        });
        let counts = [
            self.device_byte_counts(scopes[0], owner_rank)?,
            self.device_byte_counts(scopes[1], owner_rank)?,
        ];
        let started = self.started;
        self.spawn(owner_rank, move || {
            let row = |index: usize| {
                registry
                    .sorted_ram
                    .main_rows(&packets[index], backend, counts[index].as_ref())
                    .map(|rows| rows.with_byte_scope(scopes[index]))
            };
            let [first, second] = [row(0), row(1)];
            drop(packets);
            let packets = MainRows::commit_ram_pair([first?, second?], registry, backend)?;
            let [a, b] = packets
                .each_ref()
                .map(|p| regions.estimate_fragment(registry, p.profile, &p.facts, &[], true));
            let group_close = regions
                .estimate_group(
                    registry,
                    GroupRole::Uniform(Profile::SortedRam),
                    &[
                        (packets[0].facts.names[0].as_str(), packets[0].facts.heights[0]),
                        (packets[1].facts.names[0].as_str(), packets[1].facts.heights[0]),
                    ],
                )?
                .ops;
            if prover_core::diag_enabled() {
                tracing::debug!(target: "zkdtvm::diagnostics",
                    "ZKDTVM_HART_SHARED_RAM_MAIN first={} height={} seconds={:.6}",
                    packets[0].ordinal, packets[0].facts.heights[0],
                    packets[0].committed_at.duration_since(started).as_secs_f64()
                );
            }
            Ok(Finished::RamPair {
                owner_rank,
                packets: Box::new(packets),
                fragments: [a?, b?],
                group_close,
                report_times: worker_report_times(),
            })
        })
    }

    fn enqueue(&mut self, mut packet: Sealed<B::Witness, B::Resident>) -> Result<(), String> {
        let ready = self.started.elapsed();
        let mut blocked = Duration::ZERO;
        self.retire_ready()?;
        while self.pending >= self.manifest_limit {
            let wait = Instant::now();
            let event = self.finished.recv().expect("native completion channel");
            blocked += wait.elapsed();
            self.retire(event)?;
        }
        match &mut packet {
            Sealed::Cpu(p) => p.transfer(&self.ingress)?,
            Sealed::SortedRam(p) => p.transfer(&self.ingress)?,
            Sealed::Computation(p) => p.transfer(&self.ingress)?,
            Sealed::Input { profile: Profile::Input | Profile::InputWords, packet, .. } => {
                packet.payload.lock().unwrap().transfer(&self.ingress)?;
            }
            Sealed::Static { payload, .. } => payload.transfer(&self.ingress)?,
            Sealed::Alu(_)
            | Sealed::Input { .. }
            | Sealed::Byte { .. }
            | Sealed::TailBundle { .. }
            | Sealed::DeviceStatic { .. } => (),
        }
        let retain = self.registry.cpu.working_set.as_ref().is_none_or(|b| {
            let reserve = (b.limit() / 3).min(96usize << 30);
            b.available() > reserve
        });
        let registry = self.registry;
        let id = packet.identity();
        let owner = match &packet {
            Sealed::SortedRam(packet) => packet.owner_rank(self.backend),
            Sealed::DeviceStatic { trace, .. } => self.backend.original_owner(trace),
            _ => None,
        };
        let manifest = packet.manifest_ops(registry)?;
        let duration = self.backend.device_rates().price(&manifest).lane_exec;
        let lane = if let Some(rank) = owner {
            rank
        } else if self.backend.worker_count() == 1 || (id.0 == Profile::Cpu && id.1 < DUAL_CPU_HEAD)
        {
            0
        } else {
            let width = self.shared_width(id.0) as u64;
            let offset = if id.0 == Profile::Cpu { DUAL_CPU_HEAD } else { 0 };
            let first = id.1 - (id.1 - offset) % width;
            self.placement.get(&(id.0, first)).copied().unwrap_or_else(|| {
                let cost = |rank: usize| self.inflight_manifest[rank] + self.pinned_close[rank];
                // Equal work leaves the RAM sort owner's device available.
                usize::from(cost(1) <= cost(0))
            })
        };
        // An enqueued original commits on this worker. Price its candidate Close before
        // residency is known, then replace the charge with the actual retained geometry.
        let mut close = manifest;
        close.kind = StageKind::NativeClose;
        let pinned = self.backend.device_rates().price(&close).lane_exec;
        self.manifest_jobs.insert(id, (duration, pinned));
        self.inflight_manifest[lane] += duration;
        self.pinned_close[lane] += pinned;
        self.placement.insert(id, lane);
        let backend = self.backend.worker(lane);
        let started = self.started;
        let byte_scopes = match &packet {
            Sealed::TailBundle { members, .. } => members
                .iter()
                .map(|member| self.byte_assignments.remove(&member.identity()).unwrap())
                .collect::<Vec<_>>(),
            _ => self.byte_assignments.remove(&id).into_iter().collect(),
        };
        let device_bytes = byte_scopes
            .iter()
            .map(|&scope| self.device_byte_counts(scope, lane))
            .collect::<Result<Vec<_>, _>>()?;
        let cpu_retained = self.cpu_retained.clone();
        let regions = self.regions;
        self.spawn(lane, move || {
            let (profile, ordinal) = packet.identity();
            let worker_at = started.elapsed();
            let (packet, facts, members, committed_at, byte_counts) = if retain {
                // A bounded CPU backend can still downgrade Retain to Replay.
                let mut pending = if cpu_retained.is_none() {
                    packet.commit_retained(registry, backend, &byte_scopes, &device_bytes)?
                } else {
                    packet.commit_unit(registry, backend, CommitPass::Retain, &byte_scopes, &device_bytes)?
                };
                let facts = pending.facts.clone();
                let members = pending.members.clone();
                let committed_at = pending.committed_at;
                let byte_counts = std::mem::take(&mut pending.byte_counts);
                packet.retire_ingress()?;
                let retain = cpu_retained.as_ref().is_none_or(|(limit, used)| {
                    let bytes = pending.retained_bytes();
                    used.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |previous| {
                        previous.checked_add(bytes).filter(|total| total <= limit)
                    }).is_ok()
                });
                let packet = if retain { ReadyPacket::Retained(Box::new(pending)) } else {
                    ReadyPacket::Replay(packet, byte_scopes)
                };
                (packet, facts, members, committed_at, byte_counts)
            } else {
                let (facts, members, committed_at, byte_counts) = {
                    let pending = packet.commit_unit(registry, backend, CommitPass::Manifest, &byte_scopes, &device_bytes)?;
                    (pending.facts, pending.members, pending.committed_at, pending.byte_counts)
                };
                packet.retire_ingress()?;
                (ReadyPacket::Replay(packet, byte_scopes), facts, members, committed_at, byte_counts)
            };
            if prover_core::diag_enabled() {
                tracing::debug!(target:"zkdtvm::diagnostics","MAIN_WORK profile={profile:?} ordinal={ordinal} worker_ns={} retired_ns={}",worker_at.as_nanos(),started.elapsed().as_nanos());
            }
            let was_retained = matches!(packet, ReadyPacket::Retained(_));
            let fragment_work = regions
                .map(|regions| regions.estimate_fragment(registry, profile, &facts, &members, was_retained))
                .transpose()?;
            if prover_core::diag_enabled() {
                let main = facts.names.iter().zip(&facts.heights).collect::<Vec<_>>();
                tracing::debug!(target: "zkdtvm::diagnostics",
                    "ZKDTVM_HART_MANIFEST_ROOT profile={profile:?} ordinal={ordinal} lane={lane} retained={was_retained} seconds={:.6} main={main:?}",
                    committed_at.duration_since(started).as_secs_f64());
            }
            Ok(Finished::Manifest {
                packet, facts, members, committed_at, byte_counts, fragment_work,
                report_times: worker_report_times(),
            })
        })?;
        if id.0 == Profile::Cpu {
            self.pending_cpu += 1;
        }
        if prover_core::diag_enabled() {
            tracing::debug!(target:"zkdtvm::diagnostics","MAIN_ENQUEUE profile={:?} ordinal={} start_ns={} delivered_ns={} blocked_ns={}",
                id.0,id.1,ready.as_nanos(),self.started.elapsed().as_nanos(),blocked.as_nanos());
        }
        Ok(())
    }
}

impl<B: CoreBackend> Drop for EarlyLane<'_, '_, B> {
    fn drop(&mut self) {
        self.originals.entries.clear();
        self.sealed.clear();
        self.replay.clear();
        while self.pending != 0 {
            if let Ok(Event::Finished(_)) = self.finished.recv() {
                self.pending -= 1;
            }
        }
    }
}
