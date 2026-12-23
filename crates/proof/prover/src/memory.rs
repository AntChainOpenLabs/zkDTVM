//! Address-ordered RAM shards for `Profile::RamOrigin` and `Profile::SortedRam`.
use super::{
    dictionary::image_rows,
    packet::{CommitPass, NativeSink, Registry, Sealed},
    static_keys::Demand,
    unit::Pending,
};
use crate::backend::{CoreBackend, RamEffects, RamInput, WitnessPayload};
use prover_core::{
    engine::{
        proof::{ProvingKey, VerifyingKey},
        working_set::{Ingress, Payload, WorkingSet},
    },
    ir::air::AirSchema,
    protocol::HartSuite as S,
    schema::manifest::{profile::Profile, MemberDescription, MemberKind, SourceDescription},
    AirSet, Chip,
};
use rayon::prelude::*;
use rv64::{
    native_record::{WriteKind, RAM_BUCKETS},
    witness::{DeviceWitness, RamCut, RamRecord},
};
use rv64_air::{
    ram::{
        self, AccessFact, CellEffect, CutState, ImageEntry, OriginFact, RowFact, LOG_CAPACITY,
        PUBLIC_WIDTH,
    },
    SourceProfile,
};
use std::sync::{Arc, Mutex};

pub struct SortedRamKeys<P = ProvingKey<S>> {
    pub machine: AirSet<S, ram::Air>,
    pub proving: P,
    pub verifying: VerifyingKey<S>,
    pub log_capacity: usize,
}

impl SortedRamKeys {
    pub fn setup_with_budget(
        log_capacity: usize,
        origin: bool,
        budget: Option<Arc<WorkingSet>>,
    ) -> Result<Self, String> {
        let mut machine = AirSet::new(
            S::default(),
            vec![Chip::new_terminal(ram::Air { log_capacity, origin })],
            if origin { PUBLIC_WIDTH } else { ram::access::PUBLIC_WIDTH },
        );
        machine.set_working_set(budget)?;
        let (proving, verifying) = machine.setup(Default::default(), vec![])?;
        Ok(Self { machine, proving, verifying, log_capacity })
    }

    pub(super) fn commit_packet<B: CoreBackend>(
        &self,
        packet: &SortedRamPacket<B::Witness>,
        backend: &B,
        pass: CommitPass,
        device_bytes: Option<&<B::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<Pending<B>, &'static str> {
        self.main_rows(packet, backend, device_bytes)?.commit(self.machine.config(), backend, pass)
    }

    pub(super) fn main_rows<B: CoreBackend>(
        &self,
        packet: &SortedRamPacket<B::Witness>,
        backend: &B,
        device_bytes: Option<&<B::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<super::unit::MainRows<B>, &'static str> {
        let origin = self.machine.chips[0].air.origin;
        let shapes = [self.packet_shape(packet)];
        super::unit::MainRows::materialize(
            packet.profile(),
            packet.ordinal,
            &self.machine,
            &self.proving,
            &shapes,
            &[],
            backend.uses_packed_originals(),
            |_| {
                let record = match &packet.rows {
                    RamRows::Access(facts) => ram::Record::access(facts, packet.start)?,
                    RamRows::Origin(facts) => ram::Record::origin(facts, packet.start)?,
                    RamRows::Device { source, first, count, start, end } => {
                        let final_cut = CutState::from(end.end);
                        let (widths, padding, public) = if origin {
                            (
                                ram::storage_widths(),
                                ram::padding_cut(final_cut),
                                ram::public_cuts(packet.start, final_cut),
                            )
                        } else {
                            use ram::access;
                            (
                                access::storage_widths(),
                                access::padding_cut(final_cut),
                                access::public_cuts(packet.start, final_cut),
                            )
                        };
                        let trace = backend.ram_witness(
                            source,
                            origin,
                            *first,
                            *count,
                            *start,
                            *end,
                            widths,
                            padding,
                            device_bytes,
                        )?;
                        return Ok((vec![(shapes[0].0.clone(), trace)], public, None));
                    }
                };
                Ok((
                    vec![(shapes[0].0.clone(), record.main.into())],
                    record.public,
                    Some(record.bytes),
                ))
            },
        )
    }

    pub(super) fn packet_shape<W: DeviceWitness>(
        &self,
        packet: &SortedRamPacket<W>,
    ) -> (String, usize) {
        (self.machine.chips[0].name(), packet.height())
    }
}

impl SortedRamKeys<()> {
    pub fn from_verifying(verifying: VerifyingKey<S>, log_capacity: usize, origin: bool) -> Self {
        let machine = AirSet::new(
            S::default(),
            vec![Chip::new_terminal(ram::Air { log_capacity, origin })],
            if origin { PUBLIC_WIDTH } else { ram::access::PUBLIC_WIDTH },
        );
        Self { machine, proving: (), verifying, log_capacity }
    }
}

impl<P> SortedRamKeys<P> {
    pub fn source_profile(&self) -> SourceProfile {
        SourceProfile { mandatory: true, maximum_height: self.log_capacity, exact_height: None }
    }

    pub fn description(&self, height: usize) -> MemberDescription {
        let chip = &self.machine.chips[0];
        let source = SourceDescription {
            identity: chip.identity(),
            log_height: height,
            width: chip.terminal_program().main_width,
        };
        MemberDescription {
            kind: MemberKind::Memory,
            sources: Vec::new(),
            source_indices: Vec::new(),
            root_sources: vec![source],
        }
    }
}

pub struct SortedRamPacket<W: DeviceWitness> {
    pub ordinal: u64,
    pub start: CutState,
    rows: RamRows<W>,
    origin: bool,
    payload: Mutex<Payload>,
}

enum RamRows<W: DeviceWitness> {
    Access(Vec<AccessFact>),
    Origin(Vec<OriginFact>),
    Device { source: W::RamSource, first: usize, count: usize, start: Option<RamCut>, end: RamCut },
}

impl<W: DeviceWitness> RamRows<W> {
    fn events(&self) -> usize {
        match self {
            Self::Access(facts) => facts.len(),
            Self::Origin(facts) => facts.len(),
            Self::Device { count, .. } => *count,
        }
    }
}

impl<W: DeviceWitness> SortedRamPacket<W> {
    pub(super) fn access_cut(&self) -> Option<(&W::RamSource, RamCut)> {
        match &self.rows {
            RamRows::Device { source, start: Some(start), .. } if !self.origin => {
                Some((source, *start))
            }
            _ => None,
        }
    }

    pub(super) fn set_access_source(&mut self, replica: &W::RamSource) {
        let RamRows::Device { source, .. } = &mut self.rows else {
            unreachable!("device RAM access")
        };
        *source = replica.clone();
    }

    pub(super) fn owner_rank(&self, backend: &impl CoreBackend<Witness = W>) -> Option<usize> {
        match &self.rows {
            RamRows::Device { source, .. } => Some(backend.ram_owner(source)),
            _ => None,
        }
    }

    pub(super) fn height(&self) -> usize {
        let rows = if self.origin {
            self.rows.events()
        } else {
            self.rows.events().div_ceil(ram::access::EVENTS_PER_ROW)
        };
        rows.next_power_of_two().ilog2() as usize
    }

    pub(super) fn profile(&self) -> Profile {
        if self.origin {
            Profile::RamOrigin
        } else {
            Profile::SortedRam
        }
    }

    pub(super) fn transfer(&self, ingress: &Arc<Ingress>) -> Result<(), String> {
        self.payload.lock().unwrap().transfer(ingress)
    }

    pub(super) fn retire_ingress(&self) -> Result<(), String> {
        self.payload.lock().unwrap().retire_ingress()
    }
}

struct RamBuffer<T, W: DeviceWitness> {
    start: CutState,
    current: CutState,
    ordinal: u64,
    capacity: usize,
    facts: Vec<T>,
    payload: Payload,
    budget: Option<Arc<WorkingSet>>,
    end: fn(CutState, T) -> Result<CutState, &'static str>,
    rows: fn(Vec<T>) -> RamRows<W>,
    origin: bool,
}

impl<T: Copy, W: DeviceWitness> RamBuffer<T, W> {
    fn new(
        capacity: usize,
        budget: Option<Arc<WorkingSet>>,
        origin: bool,
        end: fn(CutState, T) -> Result<CutState, &'static str>,
        rows: fn(Vec<T>) -> RamRows<W>,
    ) -> Self {
        let start = if origin { CutState::default() } else { ram::access::INITIAL_CUT };
        Self {
            start,
            current: start,
            ordinal: 0,
            capacity,
            facts: Vec::new(),
            payload: Payload::new(budget.clone()),
            budget,
            end,
            rows,
            origin,
        }
    }

    fn push(
        &mut self,
        fact: T,
        registry: &Registry,
        emit: &mut impl NativeSink<Witness = W>,
    ) -> Result<(), String> {
        self.current = (self.end)(self.current, fact)?;
        if self.facts.len() == self.facts.capacity() {
            let next = (self.facts.len() + 1).max(4096).next_power_of_two().min(self.capacity);
            self.payload.ensure(next * size_of::<T>())?;
            self.facts.reserve_exact(next - self.facts.len());
        }
        self.facts.push(fact);
        if self.facts.len() == self.capacity {
            self.flush(registry, emit)?;
        }
        Ok(())
    }

    fn flush(
        &mut self,
        registry: &Registry,
        emit: &mut impl NativeSink<Witness = W>,
    ) -> Result<(), String> {
        if self.facts.is_empty() {
            return Ok(());
        }
        let packet = SortedRamPacket {
            ordinal: self.ordinal,
            start: std::mem::replace(&mut self.start, self.current),
            rows: (self.rows)(std::mem::take(&mut self.facts)),
            origin: self.origin,
            payload: Mutex::new(std::mem::replace(
                &mut self.payload,
                Payload::new(self.budget.clone()),
            )),
        };
        self.ordinal = self.ordinal.checked_add(1).ok_or("RAM shard ordinal overflow")?;
        emit.submit(registry, Sealed::SortedRam(packet))
    }
}

/// Collect CPU accesses, precompile accesses, and `HINT_READ` imports in the
/// same RAM buckets across all replay windows.
pub struct SortedRamBuilder<W: DeviceWitness> {
    // Append in execution order, with precompile sites emitted by site index.
    // Fixed windows fill disjoint spans laid out in the same order.
    effects: Vec<RamEffects>,
    staged: Option<W::RamBatches>,
    effect_capacity: usize,
    budget: Option<Arc<WorkingSet>>,
}

impl<W: DeviceWitness> SortedRamBuilder<W> {
    pub fn with_budget(budget: Option<Arc<WorkingSet>>) -> Self {
        Self {
            effects: vec![RamEffects {
                buckets: std::array::from_fn(|_| Vec::new()),
                payload: WitnessPayload::new(Payload::new(budget.clone())),
            }],
            effect_capacity: 0,
            staged: None,
            budget,
        }
    }

    pub(super) fn install_window_effects(&mut self, input: RamInput<W>) {
        assert_eq!(self.effect_capacity, 0);
        match input {
            RamInput::<W>::Host(effects) => {
                self.effect_capacity =
                    effects.iter().flat_map(|e| &e.buckets).map(Vec::capacity).sum();
                self.effects = effects;
            }
            RamInput::<W>::Device { batches, events } => {
                self.effect_capacity = events;
                self.staged = Some(batches);
            }
        }
    }

    pub fn finish<S: NativeSink<Witness = W>, R>(
        mut self,
        registry: &Registry,
        image: Option<&W::RamImage>,
        demand: &mut Demand<W>,
        emit: &mut S,
        publish: impl FnOnce(&mut S) -> Result<R, String>,
    ) -> Result<(R, Vec<SortedRamPacket<W>>), String> {
        let publish_tails = |sink: &mut S| {
            let result = publish(sink)?;
            sink.finish_tails()?;
            Ok(result)
        };
        if self.effect_capacity == 0 {
            return Ok((publish_tails(emit)?, Vec::new()));
        }

        let origin_capacity = 1usize << registry.sorted_ram.log_capacity;
        let capacity = ram::access::EVENTS_PER_ROW * origin_capacity;
        if let Some(image) = image {
            let effects = self.staged.take().map_or_else(
                || RamInput::<W>::Host(std::mem::take(&mut self.effects)),
                |batches| RamInput::<W>::Device { batches, events: self.effect_capacity },
            );
            let (plan, result) = emit.prepare_ram_while(image, effects, capacity, publish_tails)?;
            drop(self);
            demand.device_image = Some(plan.image_used);
            if prover_core::diag_enabled() {
                tracing::debug!(target: "zkdtvm::diagnostics",
                    "ZKDTVM_HART_RAM_STREAMS origins={} access_events={}",
                    plan.origin.events(), plan.access.events()
                );
            }
            let mut accesses = Vec::with_capacity(plan.access.cuts.len());
            for (origin, stream) in [(true, plan.origin), (false, plan.access)] {
                let mut start = None::<RamCut>;
                let mut first = 0;
                for (ordinal, (end_offset, end)) in stream.cuts.into_iter().enumerate() {
                    let packet = SortedRamPacket {
                        ordinal: ordinal as u64,
                        start: start.map_or_else(
                            || if origin { CutState::default() } else { ram::access::INITIAL_CUT },
                            |cut| cut.end.into(),
                        ),
                        rows: RamRows::Device {
                            source: plan.source.clone(),
                            first,
                            count: end_offset - first,
                            start,
                            end,
                        },
                        origin,
                        payload: Mutex::new(Payload::default()),
                    };
                    if origin {
                        emit.submit(registry, Sealed::SortedRam(packet))?;
                    } else {
                        accesses.push(packet);
                    }
                    start = Some(end);
                    first = end_offset;
                }
            }
            return Ok((result, accesses));
        }
        let result = publish_tails(emit)?;
        let mut effects = if self.effects.len() == 1 {
            self.effects.pop().unwrap()
        } else {
            let sizes: [usize; RAM_BUCKETS] =
                std::array::from_fn(|i| self.effects.iter().map(|e| e.buckets[i].len()).sum());
            let mut payload = Payload::new(self.budget.clone());
            payload.ensure(sizes.iter().sum::<usize>() * size_of::<RamRecord>())?;
            let mut buckets = sizes.map(Vec::with_capacity);
            buckets.par_iter_mut().enumerate().for_each(|(i, rows)| {
                for group in &self.effects {
                    rows.extend_from_slice(&group.buckets[i]);
                }
            });
            self.effects.clear();
            RamEffects { buckets, payload: WitnessPayload::new(payload) }
        };
        effects.buckets.par_iter_mut().for_each(|bucket| {
            bucket.par_sort_unstable_by_key(|record| (record.address(), record.step, record.site))
        });
        let mut images = image_rows(&registry.facts.program.ordered_memory).enumerate().peekable();
        let mut prev_image_idx: Option<usize> = None;

        let mut records = effects.buckets.iter().flatten().copied().peekable();
        let access = |record: RamRecord, previous: u64| -> Result<CellEffect, &'static str> {
            let write_kind = match record.kind() {
                0 => WriteKind::Read,
                1 => WriteKind::SubWrite,
                2 => WriteKind::FullOverwrite,
                _ => return Err("unexpected RAM write kind or non-initial hint"),
            };
            Ok(CellEffect {
                address: record.address(),
                step: record.step,
                site: record.site,
                write_kind,
                before: record.before(previous),
                after: record.after(),
            })
        };

        let mut origins = RamBuffer::new(
            origin_capacity,
            self.budget.clone(),
            true,
            ram::Record::origin_end,
            RamRows::Origin,
        );
        let mut accesses = RamBuffer::new(
            capacity,
            self.budget.clone(),
            false,
            ram::Record::access_end,
            RamRows::Access,
        );

        // MemoryEffect::hint marks imports with a distinct kind and site.
        // Only the first record of a fresh cell can be an import.
        use rv64::witness::{HINT_KIND, HINT_SITE};
        while let Some(first) = records.next() {
            let addr = first.address();
            // Advance Image cursor to the entry covering `addr`.
            let (idx, img) = loop {
                let Some(&(idx, row)) = images.peek() else {
                    return Err(format!("RAM address {addr:#x} outside trusted Image catalog"));
                };
                if row.contains(addr) {
                    break (idx, row);
                }
                if (row.gap && addr <= row.lower) || (!row.gap && addr < row.upper) {
                    return Err(format!(
                        "RAM address {addr:#x} out of order against Image catalog"
                    ));
                }
                images.next();
            };

            let image_reuse = prev_image_idx == Some(idx) && img.gap;
            if !image_reuse {
                if origins.current.in_gap {
                    origins.push(OriginFact::GapExit, registry, emit)?;
                }
                demand.image(idx);
            }
            prev_image_idx = Some(idx);

            let entry = ImageEntry {
                is_gap: img.gap,
                lower: img.lower,
                upper: img.upper,
                value: img.value,
            };
            let init = RowFact::Init { address: addr, entry, image_reuse };
            let effect = if first.kind() == HINT_KIND {
                if !img.gap || first.site != HINT_SITE {
                    return Err("RAM hint origin requires fresh memory".into());
                }
                RowFact::Import { address: addr, step: first.step, value: first.after() }
            } else {
                RowFact::Access(access(first, img.value)?)
            };
            origins.push(OriginFact::First { init, effect }, registry, emit)?;
            accesses.push(AccessFact::First(origins.current), registry, emit)?;
            let mut previous_value = first.after();
            while let Some(record) = records.next_if(|record| record.address() == addr) {
                accesses.push(
                    AccessFact::Later(access(record, previous_value)?),
                    registry,
                    emit,
                )?;
                previous_value = record.after();
            }
        }

        if origins.current.in_gap {
            origins.push(OriginFact::GapExit, registry, emit)?;
        }
        origins.flush(registry, emit)?;
        accesses.flush(registry, emit)?;
        Ok((result, Vec::new()))
    }
}

pub const MAX_MEMORY_LOG_CAPACITY: usize = LOG_CAPACITY;
