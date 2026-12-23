//! Input recording shares an immutable witness group across one-chip leaves.
use super::packet::{CommitPass, NativeSink};
use p3_field::AbstractField;
use prover_core::{
    engine::proof::{ProvingKey, VerifyingKey},
    ir::air::AirSchema,
    protocol::{Challenge as E, HartSuite as S, Val as F},
    schema::{
        input::CallState,
        manifest::{profile::Profile, MemberDescription, MemberKind, SourceDescription},
    },
    AirSet, Chip,
};
use recursion::chips::input::{InputAir, InputRecord};
use rv64::byte::ByteCounts;
use rv64_air::input::{self as schema, Call, Frame, InputWord, Prefix};
use rv64_vm::{
    rv64::{Calls, Header},
    syscalls::SyscallCode as Code,
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

pub struct InputKeys<P = ProvingKey<S>> {
    pub machine: AirSet<S, InputAir>,
    pub proving: P,
    pub verifying: VerifyingKey<S>,
}
impl InputKeys {
    pub fn setup_with_budget(
        profile: Profile,
        budget: Option<std::sync::Arc<prover_core::engine::working_set::WorkingSet>>,
    ) -> Result<Self, String> {
        let air = InputAir::for_profile(profile);
        let mut machine =
            AirSet::new(S::default(), vec![Chip::new_terminal(air)], air.public_width());
        machine.set_working_set(budget)?;
        let (proving, verifying) = machine.setup(Default::default(), vec![])?;
        Ok(Self { machine, proving, verifying })
    }
}

impl<P> InputKeys<P> {
    pub fn description_geometry(&self, names: &[String], heights: &[usize]) -> MemberDescription {
        let root_sources = names
            .iter()
            .zip(heights)
            .map(|(name, &log_height)| {
                let chip = self.machine.chips.iter().find(|chip| chip.name() == *name).unwrap();
                SourceDescription {
                    identity: chip.identity(),
                    log_height,
                    width: chip.terminal_program().main_width,
                }
            })
            .collect::<Vec<_>>();
        MemberDescription {
            kind: MemberKind::Input,
            sources: Vec::new(),
            root_sources,
            source_indices: Vec::new(),
        }
    }
}

type QueueNode = (u64, prover_core::schema::manifest::tree::Digest);

/// The hint queue spans all capture windows and proof packets in a request.
pub struct Queue {
    nodes: Vec<QueueNode>,
    has_sponge: bool,
    state: CallState,
}

impl Queue {
    fn new(
        storage: &mut prover_core::engine::working_set::Payload,
        lengths: impl ExactSizeIterator<Item = u64> + DoubleEndedIterator,
    ) -> Result<Self, &'static str> {
        use prover_core::schema::{
            input::{queue_empty, queue_node},
            manifest::tree::{integer, NativeHasher},
        };
        let count = lengths.len();
        let bytes = count.checked_mul(size_of::<QueueNode>()).ok_or("Input queue size")?;
        storage.ensure(bytes).map_err(|_| "Input queue storage")?;
        let mut nodes = Vec::new();
        nodes.try_reserve_exact(count).map_err(|_| "Input queue allocation")?;
        // Build from the tail so the next frame and its tail digest are last.
        let mut root = queue_empty(&mut NativeHasher)?;
        for length in lengths.rev() {
            let tail = root;
            root = queue_node(
                &mut NativeHasher,
                &integer::<prover_core::protocol::Val>(length),
                &tail,
            )?;
            nodes.push((length, tail));
        }
        Ok(Self { nodes, has_sponge: false, state: CallState::initial(root) })
    }

    pub fn state(&self) -> &CallState {
        &self.state
    }

    pub fn observe(
        &mut self,
        call: &Header,
        code: Code,
        returned: u64,
        pushes: impl ExactSizeIterator<Item = u64>,
    ) -> Result<Option<(Call, Vec<Prefix>)>, &'static str> {
        use prover_core::schema::{
            input::queue_node,
            manifest::tree::{integer, NativeHasher},
        };
        if (code as u32 >> 8) & 255 != 0 {
            return if pushes.len() == 0 {
                Ok(None)
            } else {
                Err("hint insertion by numerical precompile")
            };
        }
        if self.state.halted || call.step <= self.state.previous_step {
            return Err("Input capture call chronology");
        }
        let mut fact = Call {
            guest_step: call.step,
            opcode: code.syscall_id(),
            arguments: call.args,
            result: returned,
            sponge_root: code == Code::HALT && self.has_sponge,
            head_empty: false,
            head_length: 0,
            tail: [F::zero(); 16],
            pushes: 0,
            after_queue: self.state.queue,
        };
        let mut prefix = Vec::new();
        match code {
            Code::HINT_LEN | Code::HINT_READ => {
                if pushes.len() != 0 {
                    return Err("hint insertion during a hint read");
                }
                if let Some(&(length, tail)) = self.nodes.last() {
                    fact.head_length = length;
                    fact.tail = tail;
                    if code == Code::HINT_READ {
                        self.nodes.pop();
                        fact.after_queue = tail;
                    }
                } else {
                    fact.head_empty = true;
                }
            }
            Code::HINT_ORACLE => {
                fact.pushes = pushes.len() as u64;
                prefix.reserve_exact(pushes.len());
                for (offset, length) in pushes.enumerate() {
                    let before = fact.after_queue;
                    let after = queue_node(&mut NativeHasher, &integer::<F>(length), &before)?;
                    self.nodes.push((length, before));
                    prefix.push(Prefix {
                        guest_step: fact.guest_step,
                        offset: offset as u64,
                        total: fact.pushes,
                        length,
                        before,
                        after,
                    });
                    fact.after_queue = after;
                }
            }
            Code::COMMIT => {
                if pushes.len() != 0 {
                    return Err("hint insertion during COMMIT");
                }
                let (index, value) =
                    rv64::semantics::decoded::commit_digest_word(call.args[0], call.args[1])
                        .ok_or("COMMIT word index")?;
                self.state.digest[index] = value;
            }
            Code::HALT => {
                if pushes.len() != 0 {
                    return Err("hint insertion during HALT");
                }
                self.state.halted = true;
                self.state.exit_code = rv64::semantics::decoded::halt_exit_code(call.args[0])
                    .ok_or("HALT exit code")?;
            }
            Code::PUBLIC_WRITE | Code::DEBUG_WRITE => {
                if pushes.len() != 0 {
                    return Err("hint insertion during output");
                }
            }
            _ => return Err("unregistered simple call"),
        }
        self.state.queue = fact.after_queue;
        self.state.previous_step = fact.guest_step;
        Ok(Some((fact, prefix)))
    }
}

type PendingRows = std::sync::mpsc::Receiver<Result<Materialized, &'static str>>;

pub struct Packet {
    pub(super) payload: Mutex<prover_core::engine::working_set::Payload>,
    pub(super) shapes: Vec<(Profile, String, usize)>,
    cached: Mutex<Option<Materialized>>,
    pending: Mutex<Option<PendingRows>>,
    trace_bytes: usize,
    pub ordinal: u64,
    private_starts: [u32; Profile::INPUT.len()],
    private_end: u32,
    pub before: CallState,
    pub after: CallState,
    pub calls: Vec<Call>,
    pub prefixes: Vec<Prefix>,
    pub frames: Vec<Frame>,
    pub words: Vec<InputWord>,
}

impl Packet {
    fn empty(ordinal: u64, state: CallState) -> Self {
        Self {
            payload: Default::default(),
            shapes: Vec::new(),
            cached: Mutex::new(None),
            pending: Mutex::new(None),
            trace_bytes: 0,
            ordinal,
            private_starts: [0; Profile::INPUT.len()],
            private_end: 0,
            before: state.clone(),
            after: state,
            calls: Vec::new(),
            prefixes: Vec::new(),
            frames: Vec::new(),
            words: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.calls.is_empty()
            && self.prefixes.is_empty()
            && self.frames.is_empty()
            && self.words.is_empty()
    }
}

struct Materialized {
    pass: CommitPass,
    public: Vec<F>,
    traces: BTreeMap<String, prover_core::engine::trace::CompressedMatrix<F>>,
    byte_counts: [Option<ByteCounts>; Profile::INPUT.len()],
    _lease: Option<prover_core::engine::working_set::Lease>,
}

fn group_public(
    mut values: Vec<F>,
    width: usize,
    group: u64,
    before: u32,
    end: u32,
) -> Result<Vec<F>, &'static str> {
    values.truncate(width - 3);
    let group = u16::try_from(group).map_err(|_| "Input group identifier")?;
    values.extend([
        F::from_canonical_u32(before),
        F::from_canonical_u32(end),
        F::from_canonical_u16(group),
    ]);
    Ok(values)
}

impl Packet {
    fn materialized_bytes(&self, pass: CommitPass) -> usize {
        let tables = if pass.collects_bytes() { self.shapes.len() } else { 0 };
        self.trace_bytes + tables * ByteCounts::STORAGE_BYTES
    }

    fn build_rows(
        &self,
        pass: CommitPass,
        budget: Option<&Arc<prover_core::engine::working_set::WorkingSet>>,
    ) -> Result<Materialized, &'static str> {
        let lease = budget
            .map(|b| b.reserve_payload(self.materialized_bytes(pass)))
            .transpose()
            .map_err(|_| "Input trace group budget")?;
        self.build_reserved(pass, lease)
    }

    fn build_reserved(
        &self,
        pass: CommitPass,
        lease: Option<prover_core::engine::working_set::Lease>,
    ) -> Result<Materialized, &'static str> {
        let InputRecord { traces, public, bytes } = InputRecord::new(
            &self.calls,
            &self.prefixes,
            &self.frames,
            self.before.clone(),
            pass.collects_bytes(),
        )?;
        let [calls, prefixes, frames, compression] = bytes;
        Ok(Materialized {
            pass,
            public,
            traces,
            // Words are materialized independently at slot 3.
            byte_counts: [calls, prefixes, frames, None, compression],
            _lease: lease,
        })
    }

    fn build_words(
        &self,
        pass: CommitPass,
        lease: Option<prover_core::engine::working_set::Lease>,
    ) -> Result<Materialized, &'static str> {
        let mut counts = pass.collects_bytes().then(ByteCounts::default);
        let trace = schema::WordsAir.trace(&self.words, counts.as_mut())?;
        let mut byte_counts = std::array::from_fn(|_| None);
        byte_counts[Profile::InputWords.input().unwrap()] = counts;
        let (_, name, _) = self.shapes.first().ok_or("InputWords missing shape")?;
        Ok(Materialized {
            pass,
            public: Vec::new(),
            traces: BTreeMap::from([(name.clone(), trace)]),
            byte_counts,
            _lease: lease,
        })
    }

    pub(super) fn prepare_input<'scope>(
        self: &Arc<Self>,
        scope: &'scope std::thread::Scope<'scope, '_>,
        budget: &Arc<prover_core::engine::working_set::WorkingSet>,
        profile: Profile,
    ) {
        const MAX_HEADROOM_BYTES: usize = 96 << 30;

        // Deduplication may have already built the rows to determine their exact height.
        if !matches!(profile, Profile::InputWords | Profile::Input)
            || self.cached.lock().unwrap().is_some()
        {
            return;
        }
        let mut pending = self.pending.lock().unwrap();
        if pending.is_some() {
            return;
        }
        let words_only = profile == Profile::InputWords;
        let scratch_bytes = if words_only {
            (1usize << self.shapes[0].2).max(4) * size_of::<&[InputWord]>()
        } else {
            0
        };
        let bytes = self.materialized_bytes(CommitPass::Manifest) + scratch_bytes;
        if budget.available().saturating_sub(bytes) <= (budget.limit() / 3).min(MAX_HEADROOM_BYTES)
        {
            return;
        }
        let Ok(lease) = budget.reserve(bytes, "preparing input rows") else { return };
        let packet = Arc::clone(self);
        let (tx, rx) = std::sync::mpsc::channel();
        *pending = Some(rx);
        scope.spawn(move || {
            let start = std::time::Instant::now();
            let rows = if words_only {
                packet.build_words(CommitPass::Manifest, Some(lease))
            } else {
                packet.build_reserved(CommitPass::Manifest, Some(lease))
            };
            if prover_core::diag_enabled() {
                tracing::debug!(target: "zkdtvm::diagnostics",
                    "EARLY_ROWS profile={profile:?} ordinal={} bytes={bytes} build_ns={}",
                    packet.ordinal, start.elapsed().as_nanos()
                );
            }
            let _ = tx.send(rows);
        });
    }

    fn materialized(
        &self,
        profile: Profile,
        name: &str,
        width: usize,
        pass: CommitPass,
        budget: Option<&Arc<prover_core::engine::working_set::WorkingSet>>,
    ) -> Result<
        (prover_core::engine::trace::CompressedMatrix<F>, Vec<F>, Option<ByteCounts>),
        &'static str,
    > {
        let mut cached = self.cached.lock().unwrap();
        if cached.is_none() {
            let receiver = self.pending.lock().unwrap().take();
            *cached = Some(if let Some(rx) = receiver {
                let start = std::time::Instant::now();
                let rows = rx.recv().map_err(|_| "input row worker stopped")??;
                if prover_core::diag_enabled() {
                    tracing::debug!(target: "zkdtvm::diagnostics",
                        "MAIN_EARLY_WAIT profile={profile:?} ordinal={} wait_ns={}",
                        self.ordinal, start.elapsed().as_nanos()
                    );
                }
                rows
            } else if profile == Profile::InputWords {
                // MainRows already owns this single matrix. Its writer workspace covers
                // the segment index (at most 2^19 slices) and one byte counter table.
                self.build_words(pass, None)?
            } else {
                self.build_rows(pass, budget)?
            });
        }
        let group = cached.as_mut().unwrap();
        if group.pass.collects_bytes() != pass.collects_bytes() {
            return Err("Input replay crossed incomplete group");
        }
        let trace = group.traces.remove(name).ok_or("Input original missing")?;
        let end = if profile == Profile::Input { self.private_end } else { 0 };
        let public = group_public(
            if profile == Profile::Input {
                std::mem::take(&mut group.public)
            } else {
                Vec::with_capacity(width)
            },
            width,
            self.ordinal,
            self.private_starts[profile.input().unwrap()],
            end,
        )?;
        let counts = group.byte_counts[profile.input().unwrap()].take();
        if group.traces.is_empty() {
            *cached = None;
        }
        Ok((trace, public, counts))
    }
}

struct SourceGeometry {
    profile: Profile,
    name: String,
    kind: usize,
    fixed: Option<usize>,
    width: usize,
    lookups: usize,
    private_lookups: usize,
    work: prover_core::engine::working_set::SourceWork,
    preprocessing: Vec<p3_matrix::Dimensions>,
    row_scratch: usize,
    maximum_height: usize,
    mandatory: bool,
}
impl SourceGeometry {
    fn rows(&self, counts: &[usize; 5]) -> usize {
        let n = counts[self.kind];
        self.fixed.unwrap_or_else(|| {
            if n == 0 && !self.mandatory {
                0
            } else {
                let minimum = if self.profile == Profile::InputCompression { 2 } else { 1 };
                n.max(minimum).next_power_of_two()
            }
        })
    }
}
enum Item {
    Call(Call),
    Prefix(Prefix),
    Frame(Frame),
    Words([Option<InputWord>; schema::WORDS_PER_SEGMENT]),
}
impl Item {
    fn kind(&self) -> usize {
        match self {
            Self::Call(_) => 0,
            Self::Prefix(_) => 1,
            Self::Frame(_) => 2,
            Self::Words(_) => 3,
        }
    }
    fn hashes(&self) -> usize {
        match self {
            Self::Call(c) => usize::from(matches!(c.opcode, 240 | 241) && !c.head_empty),
            Self::Prefix(_) => 1,
            _ => 0,
        }
    }
}
/// Native packing uses actual source geometry and a conservative bound on
/// distinct queue hashes (deduplication can only shrink those two sources).
pub struct Builder {
    budget: Option<std::sync::Arc<prover_core::engine::working_set::WorkingSet>>,
    queue: Queue,
    queue_storage: prover_core::engine::working_set::Payload,
    packet: Packet,
    words_payload: prover_core::engine::working_set::Payload,
    sources: Vec<SourceGeometry>,
    counts: [usize; 5],
    private_end: u32,
    maximum_work: usize,
    ordinals: [u64; Profile::INPUT.len()],
}
impl InputKeys {
    pub(super) fn main_rows<B: crate::backend::CoreBackend>(
        &self,
        profile: Profile,
        ordinal: u64,
        packet: &Packet,
        packed: bool,
        pass: CommitPass,
    ) -> Result<super::unit::MainRows<B>, &'static str> {
        let (_, name, height) = packet
            .shapes
            .iter()
            .find(|(p, _, _)| *p == profile)
            .ok_or("Input chip not in group")?;
        super::unit::MainRows::materialize(
            profile,
            ordinal,
            &self.machine,
            &self.proving,
            &[(name.clone(), *height)],
            &[],
            packed,
            |_| {
                let (trace, public, counts) = packet.materialized(
                    profile,
                    name,
                    self.machine.num_pv_elts(),
                    pass,
                    self.machine.working_set.as_ref(),
                )?;
                Ok((vec![(name.clone(), trace.into())], public, counts))
            },
        )
    }

    pub fn builder(
        keys: &[Self; Profile::INPUT.len()],
        lengths: impl ExactSizeIterator<Item = u64> + DoubleEndedIterator,
    ) -> Result<Builder, &'static str> {
        let budget = keys[0].machine.working_set.clone();
        let mut queue_storage = prover_core::engine::working_set::Payload::new(budget.clone());
        let queue = Queue::new(&mut queue_storage, lengths)?;
        let packet = Packet::empty(0, queue.state().clone());
        let sources = keys
            .iter()
            .zip(Profile::INPUT)
            .map(|(key, source)| {
                let chip = &key.machine.chips[0];
                let profile = chip.air.source_profile();
                let fixed = profile.exact_height.map(|h| 1 << h);
                let program = chip.terminal_program();
                // Even an empty BLAKE source has its real two-row padding.
                let mandatory = chip.air.required_in_group();
                SourceGeometry {
                    profile: source,
                    name: chip.name(),
                    kind: source.input().unwrap(),
                    fixed,
                    width: program.main_width,
                    lookups: program.lookups.len(),
                    private_lookups: program.private_lookup_slots(),
                    work: prover_core::engine::working_set::SourceWork::new::<F, _>(program),
                    preprocessing: key
                        .proving
                        .traces
                        .iter()
                        .map(|m| p3_matrix::Dimensions {
                            width: m.main.width,
                            height: m.total_height,
                        })
                        .collect(),
                    row_scratch: prover_core::engine::rows::gate_workspace::<F, E>(program),
                    maximum_height: profile.maximum_height,
                    mandatory,
                }
            })
            .collect();
        let builder = Builder {
            words_payload: prover_core::engine::working_set::Payload::new(budget.clone()),
            budget,
            queue,
            queue_storage,
            packet,
            sources,
            counts: [0; 5],
            private_end: 0,
            ordinals: [0; Profile::INPUT.len()],
            maximum_work: keys[0]
                .machine
                .working_set
                .as_ref()
                .map_or(usize::MAX, |b| b.packet_limit()),
        };
        if !builder.fits(&builder.counts, false, |_, _| true) {
            return Err("Input fixed tables exceed packet budget");
        }
        Ok(builder)
    }
}
impl Builder {
    fn sources(&self, words_only: bool) -> impl Iterator<Item = &SourceGeometry> {
        self.sources
            .iter()
            .filter(move |source| (source.profile == Profile::InputWords) == words_only)
    }
    fn fits(
        &self,
        counts: &[usize; 5],
        words_only: bool,
        admit: impl Fn(&SourceGeometry, usize) -> bool,
    ) -> bool {
        use p3_field::PrimeField32;
        use prover_core::{protocol::Val as F, ProofProtocol};
        let mut heights = [0; Profile::INPUT.len()];
        let mut same = !self.packet.is_empty();
        let mut cells = 0usize;
        for source in self.sources(words_only) {
            let rows = source.rows(counts);
            if rows > (1usize << source.maximum_height)
                || rows * source.lookups >= F::ORDER_U32 as usize
            {
                return false;
            }
            heights[source.kind] = rows;
            cells += rows * source.width;
            same = same && rows == source.rows(&self.counts);
        }
        if same {
            return true;
        }
        let config = S::default();
        // The shared cache owns all materialized originals. Each physical
        // packet has its own Prep, Main, auxiliary and row workspace.
        self.sources(words_only).all(|source| {
            let height = heights[source.kind];
            if height == 0 {
                return true;
            }
            let dimension = p3_matrix::Dimensions { width: source.width, height };
            let auxiliary = source.work.auxiliary_dimensions(height);
            let other_originals = (cells - height * dimension.width) * size_of::<F>();
            prover_core::engine::working_set::native_memory(
                config.pcs(),
                &[],
                &[dimension],
                &source.preprocessing,
                auxiliary.as_slice(),
                &[],
                source.row_scratch,
                None,
            )
            .is_ok_and(|need| need.packet_peak + other_originals <= self.maximum_work)
        }) && self.sources(words_only).all(|source| {
            let rows = heights[source.kind];
            rows == 0 || admit(source, rows.ilog2() as usize)
        })
    }
    fn plan_traces(&self, packet: &mut Packet, words_only: bool) {
        // Reserve the original row count even if deduplication lowers the final height.
        for source in self.sources(words_only) {
            let rows = source.rows(&self.counts);
            if rows != 0 {
                packet.trace_bytes += rows * source.width * size_of::<F>();
                packet.shapes.push((source.profile, source.name.clone(), rows.ilog2() as usize));
            }
        }
    }

    fn bind_private_budget(&mut self, packet: &mut Packet) -> Result<(), &'static str> {
        for &(profile, _, height) in &packet.shapes {
            let index = profile.input().unwrap();
            packet.private_starts[index] = self.private_end;
            let slots = (self.sources[index].private_lookups as u64) << height;
            let end = u64::from(self.private_end) + slots;
            if end > prover_core::schema::range::MAX_BYTE_DEMAND {
                return Err("Input private group lookup capacity");
            }
            self.private_end = end as u32;
        }
        packet.private_end = self.private_end;
        Ok(())
    }
    fn flush(
        &mut self,
        registry: &super::packet::Registry,
        sink: &mut impl super::packet::NativeSink,
    ) -> Result<(), String> {
        self.flush_words(registry, sink)?;
        if self.packet.is_empty() {
            return Ok(());
        }
        let next = self.packet.ordinal.checked_add(1).ok_or("Input packet ordinal overflow")?;
        let replacement = Packet::empty(next, self.packet.after.clone());
        let mut packet = std::mem::replace(&mut self.packet, replacement);
        self.plan_traces(&mut packet, false);
        if self.counts[4] > 2 {
            // Deduplication can lower the compression height. Reuse the rows that establish the
            // original's exact shape when the logical members are assigned to Byte scopes.
            let rows = packet.build_rows(CommitPass::Manifest, self.budget.as_ref())?;
            for (_, name, height) in &mut packet.shapes {
                *height = rows.traces.get(name).ok_or("Input source shape")?.total_height.ilog2()
                    as usize;
            }
            *packet.cached.get_mut().unwrap() = Some(rows);
        }
        self.bind_private_budget(&mut packet)?;
        self.private_end = 0;
        self.counts = [0; 5];
        let packet = Arc::new(packet);
        for &(profile, _, _) in &packet.shapes {
            let next = &mut self.ordinals[profile.input().unwrap()];
            let ordinal = *next;
            *next += 1;
            sink.submit(
                registry,
                super::packet::Sealed::Input { packet: Arc::clone(&packet), profile, ordinal },
            )?;
        }
        Ok(())
    }
    fn flush_words(
        &mut self,
        registry: &super::packet::Registry,
        sink: &mut impl super::packet::NativeSink,
    ) -> Result<(), String> {
        if self.packet.words.is_empty() {
            return Ok(());
        }
        let profile = Profile::InputWords;
        // The manifest ordinal advances independently. The public group still
        // names the corresponding chronological Input group.
        let mut packet = Packet::empty(self.packet.ordinal, self.packet.before.clone());
        packet.words = std::mem::take(&mut self.packet.words);
        *packet.payload.get_mut().unwrap() = std::mem::replace(
            &mut self.words_payload,
            prover_core::engine::working_set::Payload::new(self.budget.clone()),
        );
        self.plan_traces(&mut packet, true);
        self.bind_private_budget(&mut packet)?;
        self.counts[3] = 0;
        let next = &mut self.ordinals[profile.input().unwrap()];
        let ordinal = *next;
        *next += 1;
        sink.submit(
            registry,
            super::packet::Sealed::Input { packet: Arc::new(packet), profile, ordinal },
        )
    }
    fn add(
        &mut self,
        item: Item,
        after: Option<CallState>,
        registry: &super::packet::Registry,
        sink: &mut impl super::packet::NativeSink,
    ) -> Result<(), String> {
        let mut counts = self.counts;
        let words_only = matches!(item, Item::Words(_));
        counts[item.kind()] += 1;
        counts[4] += item.hashes();
        let fits = |this: &Self, counts: &[usize; 5], sink: &_| {
            this.fits(counts, words_only, |source, log| {
                NativeSink::admits_reader(sink, source.profile, &[&[(source.name.clone(), log)]])
            })
        };
        if !fits(self, &counts, sink) {
            if words_only {
                self.flush_words(registry, sink)?;
            } else {
                self.flush(registry, sink)?;
            }
            counts = self.counts;
            counts[item.kind()] += 1;
            counts[4] += item.hashes();
            if !fits(self, &counts, sink) {
                return Err("atomic Input fact exceeds packet capacity".into());
            }
        }
        self.counts = counts;
        if let Item::Words(words) = item {
            let len = self.packet.words.len() + words.iter().flatten().count();
            self.words_payload.ensure(size_of::<InputWord>() * len.max(4).next_power_of_two())?;
            self.packet.words.extend(words.into_iter().flatten());
            return Ok(());
        }
        if self.packet.calls.is_empty()
            && self.packet.prefixes.is_empty()
            && self.packet.frames.is_empty()
        {
            *self.packet.payload.get_mut().unwrap() =
                prover_core::engine::working_set::Payload::new(self.budget.clone());
        }
        let sizes = [
            std::mem::size_of::<Call>(),
            std::mem::size_of::<Prefix>(),
            std::mem::size_of::<Frame>(),
        ];
        self.packet.payload.get_mut().unwrap().ensure(
            sizes
                .into_iter()
                .zip([counts[0], counts[1], counts[2]])
                .map(|(size, count)| size * count.max(4).next_power_of_two())
                .sum(),
        )?;
        match item {
            Item::Call(c) => self.packet.calls.push(c),
            Item::Prefix(p) => self.packet.prefixes.push(p),
            Item::Frame(f) => self.packet.frames.push(f),
            Item::Words(_) => unreachable!(),
        }
        if let Some(after) = after {
            self.packet.after = after;
        }
        Ok(())
    }

    /// Match each call to its side data in window order. Replay has already
    /// placed the imported cells in the RAM buckets.
    pub(super) fn push_window(
        &mut self,
        calls: &Calls,
        registry: &super::packet::Registry,
        sink: &mut impl super::packet::NativeSink,
    ) -> Result<(), String> {
        let mut hint_lengths = calls.hint_lengths.iter();
        let mut imports = calls.imports.iter();
        let mut oracle_ends = calls.oracle_ends.iter();
        let mut push_start = 0;
        for call in &calls.headers {
            let code = Code::try_from_u32(call.selector).ok_or("unknown Input syscall")?;
            if call.selector & 0xff00 != 0 {
                self.queue.has_sponge |=
                    matches!(code, Code::KECCAK256_SHORT | Code::KECCAK256_INIT);
                continue;
            }
            let returned = if code == Code::HINT_LEN {
                *hint_lengths.next().ok_or("Input length missing")?
            } else {
                u64::from(call.selector)
            };
            let push_end = if code == Code::HINT_ORACLE {
                *oracle_ends.next().ok_or("Input oracle boundary missing")?
            } else {
                push_start
            };
            let pushes =
                calls.pushed_lengths.get(push_start..push_end).ok_or("Input oracle range")?;
            self.push_call(call, code, returned, pushes.iter().copied(), registry, sink)?;
            push_start = push_end;
            if code == Code::HINT_READ {
                let bytes = imports.next().ok_or("Input frame missing")?;
                if bytes.len() as u64 != call.args[1] {
                    return Err("Input frame length mismatch".into());
                }
                self.push_import(bytes, call.args[0], call.step, registry, sink)?;
            }
        }
        if hint_lengths.len() + imports.len() + oracle_ends.len() != 0
            || push_start != calls.pushed_lengths.len()
        {
            return Err("unused Input side data".into());
        }
        Ok(())
    }

    fn push_call(
        &mut self,
        call: &Header,
        code: Code,
        returned: u64,
        pushes: impl ExactSizeIterator<Item = u64>,
        registry: &super::packet::Registry,
        sink: &mut impl super::packet::NativeSink,
    ) -> Result<(), String> {
        let extra = pushes.len();
        let _prefix_storage = if extra == 0 {
            None
        } else {
            let nodes = &mut self.queue.nodes;
            let needed = nodes.len().checked_add(extra).ok_or("Input queue size")?;
            if needed > nodes.capacity() {
                let capacity =
                    needed.max(4).checked_next_power_of_two().ok_or("Input queue size")?;
                self.queue_storage.ensure(
                    capacity.checked_mul(size_of::<QueueNode>()).ok_or("Input queue size")?,
                )?;
                nodes
                    .try_reserve_exact(capacity - nodes.len())
                    .map_err(|_| "Input queue allocation")?;
            }
            self.budget
                .as_ref()
                .map(|b| b.reserve_payload(extra * std::mem::size_of::<Prefix>()))
                .transpose()?
        };
        if let Some((call, prefixes)) = self.queue.observe(call, code, returned, pushes)? {
            self.add(Item::Call(call), Some(self.queue.state().clone()), registry, sink)?;
            for prefix in prefixes {
                self.add(Item::Prefix(prefix), None, registry, sink)?;
            }
        }
        Ok(())
    }

    /// Each InputWords row covers one segment within a 64 KiB page.
    /// Zero-pad the final cell if the frame ends between cell boundaries.
    fn push_import(
        &mut self,
        bytes: &[u8],
        pointer: u64,
        step: u32,
        registry: &super::packet::Registry,
        sink: &mut impl super::packet::NativeSink,
    ) -> Result<(), String> {
        const CELL_BYTES: usize = size_of::<u64>();

        let length = u32::try_from(bytes.len()).map_err(|_| "Input frame length")?;
        let frame = Frame { guest_step: step, pointer, length };
        frame.validate()?;
        self.add(Item::Frame(frame), None, registry, sink)?;

        let total_cells = bytes.len().div_ceil(CELL_BYTES);
        let mut cell_offset = 0;
        while cell_offset < total_cells {
            // Frame::validate checked the rounded span against the 48-bit limit.
            let address = pointer + cell_offset as u64 * CELL_BYTES as u64;
            let count = schema::word_segment_len(address, total_cells - cell_offset);
            let byte_end = ((cell_offset + count) * CELL_BYTES).min(bytes.len());
            let mut words = [None; schema::WORDS_PER_SEGMENT];
            for (i, chunk) in
                bytes[cell_offset * CELL_BYTES..byte_end].chunks(CELL_BYTES).enumerate()
            {
                let mut value = [0u8; CELL_BYTES];
                value[..chunk.len()].copy_from_slice(chunk);
                words[i] = Some(InputWord {
                    frame,
                    offset: (cell_offset + i) as u32,
                    address: address + CELL_BYTES as u64 * i as u64,
                    value: u64::from_le_bytes(value),
                });
            }
            self.add(Item::Words(words), None, registry, sink)?;
            cell_offset += count;
        }
        Ok(())
    }

    pub fn finish(
        mut self,
        registry: &super::packet::Registry,
        sink: &mut impl super::packet::NativeSink,
    ) -> Result<CallState, String> {
        self.flush(registry, sink)?;
        Ok(self.queue.state)
    }
}

impl InputKeys<()> {
    pub fn from_verifying(verifying: VerifyingKey<S>, profile: Profile) -> Self {
        let air = InputAir::for_profile(profile);
        let machine = AirSet::new(S::default(), vec![Chip::new_terminal(air)], air.public_width());
        Self { machine, proving: (), verifying }
    }
}

#[test]
fn queue_admission_precedes_hashing() {
    use prover_core::engine::working_set::{Payload, WorkingSet};
    let mut storage = Payload::new(Some(WorkingSet::new(1)));
    let frames = [1, 2].into_iter().inspect(|_| panic!("read before admission"));
    assert_eq!(Queue::new(&mut storage, frames).err(), Some("Input queue storage"));
    assert!(Queue::new(&mut storage, std::iter::empty()).unwrap().nodes.is_empty());
}

#[test]
fn replay_preserves_input_rows_without_counting_bytes() {
    let mut queue = Queue::new(&mut Default::default(), std::iter::empty()).unwrap();
    let mut packet = Packet::empty(0, queue.state().clone());
    // Cross the parallel compression threshold and leave a nonempty padding suffix.
    let push = Code::HINT_ORACLE;
    let arg = abi::OracleId::FpInverse.pack_arg0(32);
    let header = Header { step: 1, selector: push as u32, args: [u64::from(arg), 0], end: 0 };
    let (call, prefixes) = queue
        .observe(&header, push, u64::from(push.syscall_id()), (0..257u32).map(u64::from))
        .unwrap()
        .unwrap();
    packet.calls.push(call);
    packet.prefixes = prefixes;
    let read = Code::HINT_READ;
    let header = Header { step: 2, selector: read as u32, args: [0x10000, 256], end: 0 };
    let (call, _) = queue
        .observe(&header, read, u64::from(read.syscall_id()), std::iter::empty())
        .unwrap()
        .unwrap();
    packet.calls.push(call);
    packet.frames.push(Frame { guest_step: header.step, pointer: header.args[0], length: 256 });

    let manifest = packet.build_rows(CommitPass::Manifest, None).unwrap();
    let replay = packet.build_rows(CommitPass::Proof, None).unwrap();
    assert_eq!(
        manifest.byte_counts.each_ref().map(Option::is_some),
        [true, true, true, false, true]
    );
    assert!(replay.byte_counts.iter().all(Option::is_none));
    assert_eq!(manifest.public, replay.public);
    assert_eq!(manifest.traces.len(), 4);
    assert_eq!(manifest.traces.len(), replay.traces.len());
    for (name, trace) in manifest.traces {
        let rows = &replay.traces[&name];
        assert_eq!(trace.dimensions(), rows.dimensions());
        for row in 0..trace.height() {
            assert_eq!(trace.get_row(row), rows.get_row(row), "{name} row {row}");
        }
    }
}
