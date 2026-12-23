//! Whole-request ALU shards for `Bitwise`, `Shift`, `Mul` and `DivRem`.
//! `WideHigh` checks the upper result limbs of `CpuFull` additions and subtractions.
//! `ByteMem` handles LB and SB for both CPU layouts.

use super::{
    packet::{CommitPass, NativeSink, Registry, Sealed},
    unit::{MainRows, Pending},
};
use crate::backend::{AluSpan, CoreBackend, WitnessPayload};
use aot::window::{rv64::ShiftTails, SHIFT_LANES};
use p3_field::AbstractField;
use p3_matrix::dense::RowMajorMatrix;
use prover_core::{
    engine::{
        proof::{ProvingKey, VerifyingKey},
        trace::{CompressedMatrix, PaddingRow},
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
use rv64::{
    byte::ByteCounts,
    witness::{AluFamily, AluRecord, AluRecords},
};
use rv64_air::{
    alu::{bitwise, byte_mem, divrem, mul, shift, wide_high},
    SourceProfile,
};
use std::sync::Arc;

const _: () = {
    assert!(wide_high::LANES == Profile::WideHigh.lanes());
    assert!(byte_mem::LANES == Profile::ByteMem.lanes());
    assert!(shift::LANES == SHIFT_LANES);
    // Native materialization reserves two raw matrices. The temporary facts
    // for each row must fit in the second matrix until the trace is built.
    assert!(
        size_of::<bitwise::Fact>() * Profile::Bitwise.lanes() <= bitwise::WIDTH * size_of::<F>()
    );
    assert!(size_of::<mul::Fact>() * Profile::Mul.lanes() <= mul::WIDTH * size_of::<F>());
    assert!(size_of::<divrem::Fact>() <= divrem::WIDTH * size_of::<F>());
    assert!(size_of::<shift::RowFacts>() <= shift::WIDTH * size_of::<F>());
};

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
    pub wide_high: AluLeafKeys<wide_high::Air, P>,
    pub byte_mem: AluLeafKeys<byte_mem::Air, P>,
    pub bitwise: AluLeafKeys<bitwise::Air, P>,
    pub shift: AluLeafKeys<shift::Air, P>,
    pub mul: AluLeafKeys<mul::Air, P>,
    pub divrem: AluLeafKeys<divrem::Air, P>,
}

impl AluKeys {
    pub fn setup_with_budget(budget: Option<Arc<WorkingSet>>) -> Result<Self, String> {
        Ok(Self {
            wide_high: AluLeafKeys::setup(wide_high::Air, wide_high::LOG_CAPACITY, budget.clone())?,
            byte_mem: AluLeafKeys::setup(byte_mem::Air, byte_mem::LOG_CAPACITY, budget.clone())?,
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
        device_bytes: Option<&<B::Witness as rv64::witness::DeviceWitness>::ByteCounts>,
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
        device_bytes: Option<&<B::Witness as rv64::witness::DeviceWitness>::ByteCounts>,
    ) -> Result<MainRows<B>, &'static str> {
        let shapes = [packet.owned_shape()];
        let packed = backend.uses_packed_originals();
        macro_rules! materialize {
            ($chip:ident, $device:expr) => {
                MainRows::materialize(
                    packet.profile,
                    packet.ordinal,
                    &self.$chip.machine,
                    &self.$chip.proving,
                    &shapes,
                    &[],
                    packed,
                    |_| {
                        let (trace, counts) = if packed {
                            ($device?.ok_or("RV64 ALU writer required")?, None)
                        } else {
                            let (main, bytes) = packet.host_trace()?;
                            (main.into(), Some(bytes))
                        };
                        Ok((vec![($chip::NAME.to_string(), trace)], Vec::new(), counts))
                    },
                )
            };
        }
        macro_rules! external {
            ($chip:ident, $family:ident, $spans:expr) => {
                materialize!(
                    $chip,
                    backend.alu_witness(
                        AluFamily::$family,
                        $spans,
                        $chip::storage_widths(),
                        device_bytes,
                    )
                )
            };
        }
        match (packet.profile, &packet.facts) {
            (Profile::WideHigh, Events::WideHigh(spans)) => materialize!(
                wide_high,
                backend.high_witness(spans, wide_high::storage_widths(), device_bytes)
            ),
            (Profile::ByteMem, Events::ByteMem(spans)) => materialize!(
                byte_mem,
                backend.byte_mem_witness(spans, byte_mem::storage_widths(), device_bytes)
            ),
            (Profile::Bitwise, Events::External(spans)) => external!(bitwise, Bitwise, spans),
            (Profile::Shift, Events::External(spans)) => external!(shift, Shift, spans),
            (Profile::Mul, Events::External(spans)) => external!(mul, Mul, spans),
            (Profile::DivRem, Events::External(spans)) => external!(divrem, DivRem, spans),
            _ => Err("unexpected RV64 ALU packet"),
        }
    }
}

impl AluKeys<()> {
    pub fn from_verifying(
        wide_high_vk: VerifyingKey<S>,
        byte_mem_vk: VerifyingKey<S>,
        bitwise_vk: VerifyingKey<S>,
        shift_vk: VerifyingKey<S>,
        mul_vk: VerifyingKey<S>,
        divrem_vk: VerifyingKey<S>,
    ) -> Self {
        Self {
            wide_high: AluLeafKeys::from_verifying(
                wide_high::Air,
                wide_high_vk,
                wide_high::LOG_CAPACITY,
            ),
            byte_mem: AluLeafKeys::from_verifying(
                byte_mem::Air,
                byte_mem_vk,
                byte_mem::LOG_CAPACITY,
            ),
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
            Profile::WideHigh => &self.wide_high.verifying,
            Profile::ByteMem => &self.byte_mem.verifying,
            Profile::Bitwise => &self.bitwise.verifying,
            Profile::Shift => &self.shift.verifying,
            Profile::Mul => &self.mul.verifying,
            Profile::DivRem => &self.divrem.verifying,
            _ => unreachable!("non-ALU profile"),
        }
    }

    pub fn description(&self, profile: Profile, height: usize) -> MemberDescription {
        match profile {
            Profile::WideHigh => self.wide_high.description(height),
            Profile::ByteMem => self.byte_mem.description(height),
            Profile::Bitwise => self.bitwise.description(height),
            Profile::Shift => self.shift.description(height),
            Profile::Mul => self.mul.description(height),
            Profile::DivRem => self.divrem.description(height),
            _ => unreachable!("non-ALU profile"),
        }
    }
}

// Replay packs the step into the low 32 bits and the upper two result limbs
// into the high 32 bits.
type WideHighSpan = rv64::witness::AluSpan<WitnessPayload, u64>;
// ByteMem records carry the header, base register, data register and previous RAM cell.
type ByteMemSpan = rv64::witness::AluSpan<WitnessPayload, [u64; 4]>;

enum Events {
    WideHigh(Arc<[WideHighSpan]>),
    ByteMem(Arc<[ByteMemSpan]>),
    External(Arc<[AluSpan]>),
}

pub struct AluPacket {
    pub profile: Profile,
    pub ordinal: u64,
    facts: Events,
    len: usize,
}

impl AluPacket {
    fn host_trace(&self) -> Result<(CompressedMatrix<F>, ByteCounts), &'static str> {
        let spans = match &self.facts {
            Events::WideHigh(spans) => {
                return lane_trace(
                    self.len,
                    wide_high::LANES,
                    spans.iter().flat_map(|span| span.records()),
                    |&event, bytes| Ok(wide_high::lane(event, bytes)),
                );
            }
            Events::ByteMem(spans) => {
                return lane_trace(
                    self.len,
                    byte_mem::LANES,
                    spans.iter().flat_map(|span| span.records()),
                    |&event, bytes| byte_mem::lane(event, bytes),
                );
            }
            Events::External(spans) => spans,
        };
        let mut events = spans.iter().flat_map(|span| span.records());
        macro_rules! trace {
            ($chip:ident, $family:ident) => {{
                let opcodes = AluFamily::$family.opcodes();
                let mut facts = Vec::with_capacity(self.len);
                for event in events {
                    let opcode = *opcodes.get(event.slot as usize).ok_or("invalid ALU slot")?;
                    facts.push($chip::Fact::new(event.step, opcode, event.left, event.right)?);
                }
                let record = $chip::Record::trace(&[&facts])?;
                Ok((record.main, record.bytes))
            }};
        }
        match self.profile {
            Profile::Bitwise => trace!(bitwise, Bitwise),
            Profile::Mul => trace!(mul, Mul),
            Profile::DivRem => trace!(divrem, DivRem),
            Profile::Shift => {
                // ShiftTails reserves whole rows, including missing lanes. Keep
                // those holes so the next group never inherits the wrong shift.
                let opcodes = AluFamily::Shift.opcodes();
                if !self.len.is_multiple_of(shift::LANES) {
                    return Err("incomplete Shift group");
                }
                let mut rows = vec![[None; shift::LANES]; self.len / shift::LANES];
                for lane in rows.iter_mut().flatten() {
                    let &event = events.next().ok_or("short Shift group")?;
                    if event != AluRecord::PADDING {
                        let opcode =
                            *opcodes.get(event.slot as usize).ok_or("invalid Shift slot")?;
                        *lane =
                            Some(shift::Fact::new(event.step, opcode, event.left, event.right)?);
                    }
                }
                if events.next().is_some() {
                    return Err("long Shift group");
                }
                let record = shift::Record::trace(&rows)?;
                Ok((record.main, record.bytes))
            }
            _ => Err("unexpected RV64 ALU profile"),
        }
    }

    pub(super) fn shape(&self) -> (&'static str, usize) {
        let name = match self.profile {
            Profile::WideHigh => wide_high::NAME,
            Profile::ByteMem => byte_mem::NAME,
            Profile::Bitwise => bitwise::NAME,
            Profile::Shift => shift::NAME,
            Profile::Mul => mul::NAME,
            Profile::DivRem => divrem::NAME,
            _ => unreachable!("non-ALU profile"),
        };
        (name, self.len.div_ceil(self.profile.lanes()).next_power_of_two().ilog2() as usize)
    }

    pub(super) fn owned_shape(&self) -> (String, usize) {
        let (name, height) = self.shape();
        (name.to_owned(), height)
    }
}

/// Pack consecutive spans into the same row. Only active lanes emit byte lookups.
fn lane_trace<T, const N: usize>(
    count: usize,
    lanes: usize,
    events: impl Iterator<Item = T>,
    write: impl Fn(T, &mut ByteCounts) -> Result<[F; N], &'static str>,
) -> Result<(CompressedMatrix<F>, ByteCounts), &'static str> {
    let width = N * lanes;
    let stored = count.div_ceil(lanes);
    let height = stored.next_power_of_two();
    let mut main = Vec::with_capacity(stored * width);
    let mut bytes = ByteCounts::default();
    for event in events {
        main.extend(write(event, &mut bytes)?);
    }
    if count == 0 || main.len() != count * N {
        return Err("invalid RV64 ALU span length");
    }
    main.resize(stored * width, F::zero());
    let padding = if stored == height { PaddingRow::None } else { PaddingRow::Zero { width } };
    Ok((CompressedMatrix::new(RowMajorMatrix::new(main, width), padding, height), bytes))
}

type Span<T> = rv64::witness::AluSpan<WitnessPayload, T>;

pub(super) struct FamilyPool<T = AluRecord> {
    events: fn(Arc<[Span<T>]>) -> Events,
    profile: Profile,
    capacity: usize,
    ordinal: u64,
    windows: Vec<Span<T>>,
    window_len: usize,
}

impl<T> FamilyPool<T> {
    fn new(profile: Profile, log_capacity: usize, events: fn(Arc<[Span<T>]>) -> Events) -> Self {
        Self {
            events,
            profile,
            capacity: profile.lanes() << log_capacity,
            ordinal: 0,
            windows: Vec::new(),
            window_len: 0,
        }
    }

    fn submit_spans(
        &mut self,
        spans: Vec<Span<T>>,
        len: usize,
        registry: &Registry,
        emit: &mut impl NativeSink,
    ) -> Result<(), String> {
        let ordinal = self.ordinal;
        self.ordinal = ordinal.checked_add(1).ok_or("ALU shard ordinal overflow")?;
        emit.submit(
            registry,
            Sealed::Alu(AluPacket {
                profile: self.profile,
                ordinal,
                facts: (self.events)(spans.into()),
                len,
            }),
        )
    }

    pub(super) fn append_span(
        &mut self,
        records: Vec<T>,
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
            self.windows.push(Span { source: Arc::clone(&source), range: start..start + count });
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
                        head_spans.push(Span {
                            source: Arc::clone(&span.source),
                            range: span.range.start..mid,
                        });
                        tail_spans.push(Span { source: span.source, range: mid..span.range.end });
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
    pub(super) wide_high: FamilyPool<u64>,
    pub(super) byte_mem: FamilyPool<[u64; 4]>,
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
            wide_high: FamilyPool::new(
                Profile::WideHigh,
                wide_high::LOG_CAPACITY,
                Events::WideHigh,
            ),
            byte_mem: FamilyPool::new(Profile::ByteMem, byte_mem::LOG_CAPACITY, Events::ByteMem),
            bitwise: FamilyPool::new(Profile::Bitwise, bitwise::LOG_CAPACITY, Events::External),
            shift: FamilyPool::new(Profile::Shift, shift::LOG_CAPACITY, Events::External),
            mul: FamilyPool::new(Profile::Mul, mul::LOG_CAPACITY, Events::External),
            divrem: FamilyPool::new(Profile::DivRem, divrem::LOG_CAPACITY, Events::External),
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
        self.wide_high.flush(registry, emit)?;
        self.byte_mem.flush(registry, emit)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use p3_matrix::Matrix;
    use rv64::Opcode;

    fn sends(bytes: &ByteCounts) -> usize {
        let mut total = 0;
        bytes.visit_counts(|_, count| total += count);
        total
    }

    #[test]
    fn host_replay_counts_only_active_high_lanes() {
        let records = (1..=17).map(|step| (0xffff_8000 << 32) | step).collect();
        let source = Arc::new(AluRecords { records, payload: None });
        let spans = [0..5, 5..17].map(|range| WideHighSpan { range, source: Arc::clone(&source) });
        let packet = AluPacket {
            profile: Profile::WideHigh,
            ordinal: 0,
            facts: Events::WideHigh(spans.into()),
            len: 17,
        };
        let (main, bytes) = packet.host_trace().unwrap();
        assert_eq!(main.height(), 4);
        // The second span starts in lane 5 of the first row.
        let lane = [1, 6, 0, 0x8000, 0xffff].map(F::from_canonical_u32);
        assert_eq!(&main.row_slice(0).as_ref()[25..30], &lane);
        assert_eq!(main.get(2, 0), F::one());
        assert_eq!(main.get(2, 5), F::zero());
        assert_eq!(main.get(3, 0), F::zero());
        assert_eq!(sends(&bytes), 34);
    }

    #[test]
    fn host_replay_preserves_shift_groups() {
        let first = shift::Fact::new(1, Opcode::SLL, 1, 63).unwrap();
        let second = shift::Fact::new(2, Opcode::SRAW, 0x8000_0000, 33).unwrap();
        let mut records = vec![AluRecord::PADDING; 2 * SHIFT_LANES];
        records[0] = first.device_record();
        records[SHIFT_LANES] = second.device_record();
        let packet = |records: Vec<AluRecord>| {
            let len = records.len();
            let source = Arc::new(AluRecords { records, payload: None });
            let facts = Events::External([AluSpan { source, range: 0..len }].into());
            AluPacket { profile: Profile::Shift, ordinal: 0, facts, len }
        };
        let (main, bytes) = packet(records.clone()).host_trace().unwrap();
        let expected = shift::Record::trace(&[
            [Some(first), None, None, None],
            [Some(second), None, None, None],
        ])
        .unwrap();
        for i in 0..2 {
            assert_eq!(main.row_slice(i).as_ref(), expected.main.row_slice(i).as_ref());
        }
        assert_eq!(sends(&bytes), sends(&expected.bytes));
        records[2] = first.device_record();
        assert!(packet(records).host_trace().is_err());
    }
}
