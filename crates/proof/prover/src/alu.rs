//! Standalone whole-request ALU shard owners (`Bitwise`, `Shift`, `Mul`, `DivRem`).
use super::{
    packet::{CommitPass, NativeSink, Registry, Sealed},
    unit::{MainRows, Pending},
};
use crate::backend::{AluSpan, CoreBackend, WitnessPayload};
use aot::window::{ShiftTails, SHIFT_LANES};

const _: () = assert!(shift::LANES == SHIFT_LANES);
use prover_core::{
    engine::{
        proof::{ProvingKey, VerifyingKey},
        working_set::{Payload, WorkingSet},
    },
    ir::{
        air::{AirSchema, NativeAir},
        symbolic::SymbolicAirBuilder,
    },
    protocol::{HartSuite as S, Val as F},
    schema::manifest::{profile::Profile, MemberDescription, MemberKind, SourceDescription},
    AirSet, Chip,
};
use rv32::{
    native_record::AluRecord,
    witness::{AluRecords, AluWitness},
};
use rv32_air::{
    alu::{bitwise, divrem, mul, shift},
    SourceProfile,
};
use std::sync::Arc;

pub struct AluLeafKeys<A: AirSchema<F>, P = ProvingKey<S>> {
    pub machine: AirSet<S, A>,
    pub proving: P,
    pub verifying: VerifyingKey<S>,
    pub log_capacity: usize,
}

impl<A: AirSchema<F> + NativeAir<SymbolicAirBuilder<F>>> AluLeafKeys<A> {
    fn setup(air: A, log_capacity: usize, budget: Option<Arc<WorkingSet>>) -> Result<Self, String> {
        let mut machine = AirSet::new(S::default(), vec![Chip::new_terminal(air)], 0);
        machine.set_working_set(budget)?;
        let (proving, verifying) = machine.setup(Default::default(), vec![])?;
        Ok(Self { machine, proving, verifying, log_capacity })
    }
}

impl<A: AirSchema<F> + NativeAir<SymbolicAirBuilder<F>>> AluLeafKeys<A, ()> {
    fn from_verifying(air: A, verifying: VerifyingKey<S>, log_capacity: usize) -> Self {
        let machine = AirSet::new(S::default(), vec![Chip::new_terminal(air)], 0);
        Self { machine, proving: (), verifying, log_capacity }
    }
}

impl<A: AirSchema<F>, P> AluLeafKeys<A, P> {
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
            kind: MemberKind::Function,
            sources: Vec::new(),
            source_indices: Vec::new(),
            root_sources: vec![source],
        }
    }
}

pub struct AluKeys<P = ProvingKey<S>> {
    pub bitwise: AluLeafKeys<bitwise::Air, P>,
    pub shift: AluLeafKeys<shift::Air, P>,
    pub mul: AluLeafKeys<mul::Air, P>,
    pub divrem: AluLeafKeys<divrem::Air, P>,
}

impl AluKeys {
    pub fn setup_with_budget(budget: Option<Arc<WorkingSet>>) -> Result<Self, String> {
        Ok(Self {
            bitwise: AluLeafKeys::setup(
                bitwise::Air { log_capacity: bitwise::LOG_CAPACITY },
                bitwise::LOG_CAPACITY,
                budget.clone(),
            )?,
            shift: AluLeafKeys::setup(
                shift::Air { log_capacity: shift::LOG_CAPACITY },
                shift::LOG_CAPACITY,
                budget.clone(),
            )?,
            mul: AluLeafKeys::setup(
                mul::Air { log_capacity: mul::LOG_CAPACITY },
                mul::LOG_CAPACITY,
                budget.clone(),
            )?,
            divrem: AluLeafKeys::setup(
                divrem::Air { log_capacity: divrem::LOG_CAPACITY },
                divrem::LOG_CAPACITY,
                budget,
            )?,
        })
    }

    pub(super) fn commit_packet<B: CoreBackend>(
        &self,
        packet: &AluPacket,
        backend: &B,
        pass: CommitPass,
        device_bytes: Option<&<B::Witness as rv32::witness::Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<Pending<B>, &'static str> {
        self.main_rows(packet, backend, device_bytes)?.commit(
            self.bitwise.machine.config(),
            backend,
            pass,
        )
    }

    pub(super) fn main_rows<B: CoreBackend>(
        &self,
        packet: &AluPacket,
        backend: &B,
        device_bytes: Option<&<B::Witness as rv32::witness::Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<MainRows<B>, &'static str> {
        let shapes = [packet.shape()];
        let family = match packet.profile {
            Profile::Bitwise => Some(AluWitness::Bitwise),
            Profile::Shift => Some(AluWitness::Shift),
            Profile::Mul => Some(AluWitness::Mul),
            Profile::DivRem => None,
            _ => return Err("non-ALU profile"),
        };
        macro_rules! materialize {
            ($chip:ident) => {
                MainRows::materialize(
                    packet.profile,
                    packet.ordinal,
                    &self.$chip.machine,
                    &self.$chip.proving,
                    &shapes,
                    &[],
                    backend.uses_packed_originals(),
                    |_| {
                        let (trace, counts) = match family
                            .map(|family| {
                                backend.alu_witness(
                                    family,
                                    &packet.facts,
                                    $chip::storage_widths(),
                                    device_bytes,
                                )
                            })
                            .transpose()?
                            .flatten()
                        {
                            Some(trace) => (trace, None),
                            None => {
                                let facts = packet
                                    .facts
                                    .iter()
                                    .map(|span| span.records())
                                    .collect::<Vec<_>>();
                                let rec = $chip::Record::trace(&facts)?;
                                (rec.main.into(), Some(rec.bytes))
                            }
                        };
                        Ok((vec![($chip::NAME.to_string(), trace)], Vec::new(), counts))
                    },
                )
            };
        }
        match packet.profile {
            Profile::Bitwise => materialize!(bitwise),
            Profile::Shift => materialize!(shift),
            Profile::Mul => materialize!(mul),
            Profile::DivRem => materialize!(divrem),
            _ => unreachable!("validated ALU profile"),
        }
    }
}

impl AluKeys<()> {
    pub fn from_verifying(
        bitwise_vk: VerifyingKey<S>,
        shift_vk: VerifyingKey<S>,
        mul_vk: VerifyingKey<S>,
        divrem_vk: VerifyingKey<S>,
    ) -> Self {
        Self {
            bitwise: AluLeafKeys::from_verifying(
                bitwise::Air { log_capacity: bitwise::LOG_CAPACITY },
                bitwise_vk,
                bitwise::LOG_CAPACITY,
            ),
            shift: AluLeafKeys::from_verifying(
                shift::Air { log_capacity: shift::LOG_CAPACITY },
                shift_vk,
                shift::LOG_CAPACITY,
            ),
            mul: AluLeafKeys::from_verifying(
                mul::Air { log_capacity: mul::LOG_CAPACITY },
                mul_vk,
                mul::LOG_CAPACITY,
            ),
            divrem: AluLeafKeys::from_verifying(
                divrem::Air { log_capacity: divrem::LOG_CAPACITY },
                divrem_vk,
                divrem::LOG_CAPACITY,
            ),
        }
    }
}

impl<P> AluKeys<P> {
    pub fn verifying(&self, profile: Profile) -> &VerifyingKey<S> {
        match profile {
            Profile::Bitwise => &self.bitwise.verifying,
            Profile::Shift => &self.shift.verifying,
            Profile::Mul => &self.mul.verifying,
            Profile::DivRem => &self.divrem.verifying,
            _ => unreachable!("non-ALU profile"),
        }
    }

    pub fn description(&self, profile: Profile, height: usize) -> MemberDescription {
        match profile {
            Profile::Bitwise => self.bitwise.description(height),
            Profile::Shift => self.shift.description(height),
            Profile::Mul => self.mul.description(height),
            Profile::DivRem => self.divrem.description(height),
            _ => unreachable!("non-ALU profile"),
        }
    }
}

pub struct AluPacket {
    pub profile: Profile,
    pub ordinal: u64,
    facts: Arc<[AluSpan]>,
    len: usize,
}

impl AluPacket {
    pub(super) fn shape(&self) -> (String, usize) {
        let name = match self.profile {
            Profile::Bitwise => bitwise::NAME,
            Profile::Shift => shift::NAME,
            Profile::Mul => mul::NAME,
            Profile::DivRem => divrem::NAME,
            _ => unreachable!("non-ALU profile"),
        };
        (
            name.to_string(),
            self.len.div_ceil(self.profile.lanes()).next_power_of_two().ilog2() as usize,
        )
    }
}

struct FamilyPool {
    profile: Profile,
    capacity: usize,
    ordinal: u64,
    windows: Vec<AluSpan>,
    window_len: usize,
}

impl FamilyPool {
    fn new(profile: Profile, log_capacity: usize) -> Self {
        Self {
            profile,
            capacity: profile.lanes() << log_capacity,
            ordinal: 0,
            windows: Vec::new(),
            window_len: 0,
        }
    }

    fn submit_spans(
        &mut self,
        spans: Vec<AluSpan>,
        len: usize,
        registry: &Registry,
        emit: &mut impl NativeSink,
    ) -> Result<(), String> {
        let ordinal = self.ordinal;
        self.ordinal = ordinal.checked_add(1).ok_or("ALU shard ordinal overflow")?;
        emit.submit(
            registry,
            Sealed::Alu(AluPacket { profile: self.profile, ordinal, facts: spans.into(), len }),
        )
    }

    fn append_span(
        &mut self,
        records: Vec<AluRecord>,
        payload: Payload,
        registry: &Registry,
        emit: &mut impl NativeSink,
    ) -> Result<(), String> {
        if records.is_empty() {
            return Ok(());
        }
        let source =
            Arc::new(AluRecords { records, payload: Some(Arc::new(WitnessPayload::new(payload))) });
        let mut start = 0;
        while start < source.records.len() {
            let count = (self.capacity - self.window_len).min(source.records.len() - start);
            self.windows.push(AluSpan { source: Arc::clone(&source), range: start..start + count });
            start += count;
            self.window_len += count;
            if self.window_len == self.capacity {
                let spans = std::mem::take(&mut self.windows);
                let len = std::mem::take(&mut self.window_len);
                self.submit_spans(spans, len, registry, emit)?;
            }
        }
        Ok(())
    }

    fn flush(&mut self, registry: &Registry, emit: &mut impl NativeSink) -> Result<(), String> {
        if self.window_len != 0 {
            let len = std::mem::take(&mut self.window_len);
            let spans = std::mem::take(&mut self.windows);
            let lanes = self.profile.lanes();
            let rows = len.div_ceil(lanes);
            let padded = rows.next_power_of_two();
            let split_head = matches!(self.profile, Profile::Bitwise | Profile::Shift)
                && padded >= (1 << 22)
                && !rows.is_power_of_two();
            let head_rows = 1usize << rows.ilog2();
            if split_head
                && head_rows + (rows - head_rows).next_power_of_two() <= padded - padded / 4
            {
                let head = head_rows * lanes;
                let tail = len - head;
                let mut head_spans = Vec::new();
                let mut tail_spans = Vec::new();
                let mut remaining = head;
                for span in spans {
                    let count = span.range.len();
                    if remaining == 0 {
                        tail_spans.push(span);
                    } else if count <= remaining {
                        remaining -= count;
                        head_spans.push(span);
                    } else {
                        let mid = span.range.start + remaining;
                        head_spans.push(AluSpan {
                            source: Arc::clone(&span.source),
                            range: span.range.start..mid,
                        });
                        tail_spans
                            .push(AluSpan { source: span.source, range: mid..span.range.end });
                        remaining = 0;
                    }
                }
                self.submit_spans(head_spans, head, registry, emit)?;
                self.submit_spans(tail_spans, tail, registry, emit)?;
            } else {
                self.submit_spans(spans, len, registry, emit)?;
            }
        }
        Ok(())
    }
}

/// Whole-request pools for the standalone ALU families.
pub struct AluPools {
    bitwise: FamilyPool,
    shift: FamilyPool,
    mul: FamilyPool,
    divrem: FamilyPool,
    shift_tails: ShiftTails,
    budget: Option<Arc<WorkingSet>>,
}

impl AluPools {
    pub fn new(budget: Option<Arc<WorkingSet>>) -> Self {
        Self {
            bitwise: FamilyPool::new(Profile::Bitwise, bitwise::LOG_CAPACITY),
            shift: FamilyPool::new(Profile::Shift, shift::LOG_CAPACITY),
            mul: FamilyPool::new(Profile::Mul, mul::LOG_CAPACITY),
            divrem: FamilyPool::new(Profile::DivRem, divrem::LOG_CAPACITY),
            shift_tails: ShiftTails::default(),
            budget,
        }
    }

    pub(super) fn append_window(
        &mut self,
        rows: [Vec<AluRecord>; 4],
        payloads: [Payload; 4],
        tails: ShiftTails,
        registry: &Registry,
        emit: &mut impl NativeSink,
    ) -> Result<(), String> {
        let [bitwise, shift, mul, divrem] = rows;
        let [bitwise_payload, shift_payload, mul_payload, divrem_payload] = payloads;
        self.bitwise.append_span(bitwise, bitwise_payload, registry, emit)?;
        self.shift.append_span(shift, shift_payload, registry, emit)?;
        let capacity = tails.padded_len();
        let mut payload = Payload::new(self.budget.clone());
        payload.ensure(capacity * size_of::<AluRecord>())?;
        let mut complete = Vec::with_capacity(capacity);
        for record in tails.records() {
            if let Some(row) = self.shift_tails.push(record) {
                complete.extend(row);
            }
        }
        self.shift.append_span(complete, payload, registry, emit)?;
        self.mul.append_span(mul, mul_payload, registry, emit)?;
        self.divrem.append_span(divrem, divrem_payload, registry, emit)
    }

    pub fn finish(
        &mut self,
        registry: &Registry,
        emit: &mut impl NativeSink,
    ) -> Result<(), String> {
        self.bitwise.flush(registry, emit)?;
        let count = self.shift_tails.padded_len();
        let mut payload = Payload::new(self.budget.clone());
        payload.ensure(count * size_of::<AluRecord>())?;
        let mut tail = Vec::with_capacity(count);
        tail.extend(self.shift_tails.drain_rows().flatten());
        self.shift.append_span(tail, payload, registry, emit)?;
        self.shift.flush(registry, emit)?;
        self.mul.flush(registry, emit)?;
        self.divrem.flush(registry, emit)?;
        Ok(())
    }
}
