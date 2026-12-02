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
use rv32_air::input::{self as schema, Call, Frame, InputWord, Prefix};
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

/// The request's real queue. Capture windows and proof packets do not reset it.
pub struct Queue {
    nodes: Vec<QueueNode>,
    state: CallState,
}
type QueueNode = (u64, prover_core::schema::manifest::tree::Digest);
impl Queue {
    pub fn new(lengths: impl IntoIterator<Item = u64>) -> Result<Self, &'static str> {
        use prover_core::schema::{
            input::{queue_empty, queue_node},
            manifest::tree::{integer, NativeHasher},
        };
        let mut root = queue_empty(&mut NativeHasher)?;
        let lengths = lengths.into_iter().collect::<Vec<_>>();
        let mut nodes = Vec::with_capacity(lengths.len());
        for length in lengths.into_iter().rev() {
            let tail = root;
            root = queue_node(
                &mut NativeHasher,
                &integer::<prover_core::protocol::Val>(length),
                &tail,
            )?;
            nodes.push((length, tail));
        }
        Ok(Self { nodes, state: CallState::initial(root) })
    }
    pub fn state(&self) -> &CallState {
        &self.state
    }
    pub fn observe(
        &mut self,
        call: rv32_vm::CallHeader,
        pushes: impl ExactSizeIterator<Item = u64>,
    ) -> Result<Option<(Call, Vec<Prefix>)>, &'static str> {
        use prover_core::{
            protocol::Val as F,
            schema::{
                input::queue_node,
                manifest::tree::{integer, NativeHasher},
            },
        };
        use rv32_vm::syscalls::SyscallCode as Code;
        if (call.code as u32 >> 8) & 255 != 0 {
            return if pushes.len() == 0 {
                Ok(None)
            } else {
                Err("hint insertion by numerical precompile")
            };
        }
        if self.state.halted || call.guest_step <= self.state.previous_step {
            return Err("Input capture call chronology");
        }
        let mut fact = Call {
            guest_step: call.guest_step,
            opcode: call.code.syscall_id(),
            arguments: [call.arg0, call.arg1],
            result: call.returned,
            head_empty: false,
            head_length: 0,
            tail: [F::zero(); 16],
            pushes: 0,
            after_queue: self.state.queue,
        };
        let mut prefix = Vec::new();
        match call.code {
            Code::HINT_LEN | Code::HINT_READ => {
                if pushes.len() != 0 {
                    return Err("hint insertion during a hint read");
                }
                if let Some(&(length, tail)) = self.nodes.last() {
                    fact.head_length = length;
                    fact.tail = tail;
                    if call.code == Code::HINT_READ {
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
                *self.state.digest.get_mut(call.arg0 as usize).ok_or("COMMIT word index")? =
                    call.arg1;
            }
            Code::HALT => {
                if pushes.len() != 0 {
                    return Err("hint insertion during HALT");
                }
                self.state.halted = true;
                self.state.exit_code = call.arg0;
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

pub struct Packet {
    pub(super) payload: Mutex<prover_core::engine::working_set::Payload>,
    pub(super) shapes: Vec<(Profile, String, usize)>,
    cached: Mutex<Option<Materialized>>,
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
    byte_counts: [Option<rv32::byte::ByteCounts>; Profile::INPUT.len()],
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
    fn build_rows(
        &self,
        pass: CommitPass,
        budget: Option<&Arc<prover_core::engine::working_set::WorkingSet>>,
    ) -> Result<Materialized, &'static str> {
        let lease = budget
            .map(|b| b.reserve_payload(self.trace_bytes))
            .transpose()
            .map_err(|_| "Input trace group budget")?;
        let (record, _) = InputRecord::new(
            &self.calls,
            &self.prefixes,
            &self.frames,
            &self.words,
            self.before.clone(),
        )?;
        let public = record.public.clone();
        let (traces, byte_counts) = record.into_traces();
        Ok(Materialized {
            pass,
            public,
            traces: traces.into_iter().collect(),
            byte_counts: byte_counts.map(|counts| pass.collects_bytes().then_some(counts)),
            _lease: lease,
        })
    }

    fn materialized(
        &self,
        profile: Profile,
        name: &str,
        width: usize,
        pass: CommitPass,
        budget: Option<&Arc<prover_core::engine::working_set::WorkingSet>>,
    ) -> Result<
        (prover_core::engine::trace::CompressedMatrix<F>, Vec<F>, Option<rv32::byte::ByteCounts>),
        &'static str,
    > {
        if profile == Profile::InputWords {
            let _lease = budget
                .map(|b| b.reserve_payload(self.trace_bytes))
                .transpose()
                .map_err(|_| "InputWords trace budget")?;
            let mut counts = rv32::byte::ByteCounts::default();
            let trace = schema::WordsAir.trace(&self.words, &mut counts)?;
            let public = group_public(
                Vec::new(),
                width,
                self.ordinal,
                self.private_starts[profile.input().unwrap()],
                0,
            )?;
            return Ok((trace, public, pass.collects_bytes().then_some(counts)));
        }
        let mut cached = self.cached.lock().unwrap();
        if cached.is_none() {
            *cached = Some(self.build_rows(pass, budget)?);
        }
        let group = cached.as_mut().unwrap();
        if group.pass.collects_bytes() != pass.collects_bytes() {
            return Err("Input replay crossed incomplete group");
        }
        let trace = group.traces.remove(name).ok_or("Input original missing")?;
        let end = if profile == Profile::Input { self.private_end } else { 0 };
        let public = group_public(
            group.public.clone(),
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
                n.max(if self.kind == 4 { 2 } else { 1 }).next_power_of_two()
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
        lengths: impl IntoIterator<Item = u64>,
    ) -> Result<Builder, &'static str> {
        let queue = Queue::new(lengths)?;
        let budget = keys[0].machine.working_set.clone();
        let mut queue_storage = prover_core::engine::working_set::Payload::new(budget.clone());
        queue_storage
            .ensure(queue.nodes.capacity() * std::mem::size_of::<QueueNode>())
            .map_err(|_| "Input queue storage")?;
        let packet = Packet::empty(0, queue.state().clone());
        let sources = keys
            .iter()
            .zip(Profile::INPUT)
            .map(|(key, source)| {
                let chip = &key.machine.chips[0];
                let profile = chip.air.source_profile();
                let kind = match chip.air {
                    InputAir::Calls(_) => 0,
                    InputAir::Prefix(_) => 1,
                    InputAir::Frame(_) => 2,
                    InputAir::Words(_) => 3,
                    _ => 4,
                };
                let fixed = profile.exact_height.map(|h| 1 << h);
                let program = chip.terminal_program();
                // Even an empty BLAKE source has its real two-row padding.
                let mandatory = chip.air.required_in_group();
                SourceGeometry {
                    profile: source,
                    name: chip.name(),
                    kind,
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
        if !builder.fits(&builder.counts, false) {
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
    fn fits(&self, counts: &[usize; 5], words_only: bool) -> bool {
        use p3_field::PrimeField32;
        use prover_core::{protocol::Val as F, ProofProtocol};
        let mut cells = 0usize;
        for source in self.sources(words_only) {
            let rows = source.rows(counts);
            if rows > (1usize << source.maximum_height)
                || rows * source.lookups >= F::ORDER_U32 as usize
            {
                return false;
            }
            cells += rows * source.width;
        }
        if !self.packet.is_empty()
            && self.sources(words_only).all(|s| s.rows(counts) == s.rows(&self.counts))
        {
            return true;
        }
        let config = S::default();
        // The shared cache owns all materialized originals. Each physical
        // packet has its own Prep, Main, auxiliary and row workspace.
        self.sources(words_only).all(|source| {
            let height = source.rows(counts);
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
        })
    }
    fn shapes(&self, counts: &[usize; 5], words_only: bool) -> Vec<(Profile, String, usize)> {
        self.sources(words_only)
            .filter_map(|source| {
                let rows = source.rows(counts);
                (rows != 0).then(|| (source.profile, source.name.clone(), rows.ilog2() as usize))
            })
            .collect()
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
        packet.shapes = self.shapes(&self.counts, false);
        packet.trace_bytes = self
            .sources(false)
            .map(|source| source.rows(&self.counts) * source.width * std::mem::size_of::<F>())
            .sum();
        packet.trace_bytes += Profile::INPUT.len() * rv32::byte::ByteCounts::STORAGE_BYTES;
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
        packet.shapes = self.shapes(&self.counts, true);
        packet.trace_bytes = self
            .sources(true)
            .map(|source| source.rows(&self.counts) * source.width * std::mem::size_of::<F>())
            .sum();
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
            this.fits(counts, words_only)
                && (!this.packet.is_empty()
                    && this.sources(words_only).all(|s| s.rows(counts) == s.rows(&this.counts))
                    || this.shapes(counts, words_only).into_iter().all(
                        |(profile, name, height)| {
                            NativeSink::admits_reader(sink, profile, &[&[(name, height)]])
                        },
                    ))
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
    pub fn push_call(
        &mut self,
        call: rv32_vm::CallHeader,
        pushes: impl ExactSizeIterator<Item = u64>,
        registry: &super::packet::Registry,
        sink: &mut impl super::packet::NativeSink,
    ) -> Result<(), String> {
        let extra = pushes.len();
        let _prefix_storage = if extra == 0 {
            None
        } else {
            let nodes = &mut self.queue.nodes;
            let needed = nodes.len() + extra;
            if needed > nodes.capacity() {
                let capacity = needed.max(4).next_power_of_two();
                self.queue_storage.ensure(capacity * std::mem::size_of::<QueueNode>())?;
                nodes.reserve_exact(capacity - nodes.len());
            }
            self.budget
                .as_ref()
                .map(|b| b.reserve_payload(extra * std::mem::size_of::<Prefix>()))
                .transpose()?
        };
        if let Some((call, prefixes)) = self.queue.observe(call, pushes)? {
            self.add(Item::Call(call), Some(self.queue.state().clone()), registry, sink)?;
            for prefix in prefixes {
                self.add(Item::Prefix(prefix), None, registry, sink)?;
            }
        }
        Ok(())
    }
    /// One logical frame header and bounded runs of consecutive word facts.
    /// Each actual import still reaches the memory producer.
    pub fn push_import(
        &mut self,
        import: &rv32_vm::HintImportObservation,
        step: u32,
        mut import_word: impl FnMut(&InputWord) -> Result<(), String>,
        registry: &super::packet::Registry,
        sink: &mut impl super::packet::NativeSink,
    ) -> Result<(), String> {
        let length = u32::try_from(import.bytes.len()).map_err(|_| "Input frame length")?;
        let frame = Frame { guest_step: step, pointer: import.pointer, length };
        self.add(Item::Frame(frame), None, registry, sink)?;
        if length == 0 {
            return Ok(());
        }
        let mut offset = 0;
        let total = length.div_ceil(4);
        while offset < total {
            let address =
                import.pointer.checked_add(offset * 4).ok_or("Input frame address overflow")?;
            let count = schema::word_segment_len(address, (total - offset) as usize);
            let start = offset as usize * 4;
            let end = (start + count * 4).min(import.bytes.len());
            let mut words = [None; schema::WORDS_PER_SEGMENT];
            for (i, chunk) in import.bytes[start..end].chunks(4).enumerate() {
                let mut value = [0u8; 4];
                value[..chunk.len()].copy_from_slice(chunk);
                let word = InputWord {
                    frame,
                    offset: offset + i as u32,
                    address: address + 4 * i as u32,
                    value: u32::from_le_bytes(value),
                };
                import_word(&word)?;
                words[i] = Some(word);
            }
            self.add(Item::Words(words), None, registry, sink)?;
            offset += count as u32;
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
