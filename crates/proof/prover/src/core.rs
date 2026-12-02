//! Instruction-ordered CPU shards and their shared Twist register file.
use super::{
    packet::{CommitPass, NativeSink, Registry, Sealed},
    unit::Pending,
};
use crate::backend::CoreBackend;
use p3_field::{AbstractField, PrimeField32};
use prover_core::{
    engine::{
        proof::{ProvingKey, VerifyingKey},
        twist,
        working_set::{Ingress, Payload, WorkingSet},
    },
    ir::air::AirSchema,
    protocol::{HartSuite as S, Val as F},
    schema::manifest::{profile::Profile, MemberDescription, MemberKind, SourceDescription},
    AirSet, Chip,
};
use rv32::{native_record::CpuStepRecord, witness::Rv32DeviceWitness};
use rv32_air::cpu::{self, NAME, PUBLIC_WIDTH};
use std::sync::{Arc, Mutex};

fn make_cut(step: u32, microstep: bool, regs: &[u32; 32]) -> twist::Cut<F> {
    twist::Cut {
        step: [F::from_canonical_u16(step as u16), F::from_canonical_u16((step >> 16) as u16)],
        microstep: F::from_bool(microstep),
        words: regs
            .map(|w| [F::from_canonical_u16(w as u16), F::from_canonical_u16((w >> 16) as u16)]),
    }
}

pub(super) fn full_clock_range(rows: usize, first: u32, end: u32) -> bool {
    rows.is_power_of_two()
        && end < cpu::FULL_CLOCK_LIMIT
        && first.checked_add(rows as u32) == Some(end)
}

pub struct CpuKeys<P = ProvingKey<S>> {
    pub machine: AirSet<S, cpu::Air>,
    pub proving: P,
    pub verifying: VerifyingKey<S>,
    pub log_capacity: usize,
    pub working_set: Option<Arc<WorkingSet>>,
}

impl CpuKeys {
    pub fn setup_with_budget(
        pc_start: u32,
        log_capacity: usize,
        budget: Option<Arc<WorkingSet>>,
    ) -> Result<Self, String> {
        let mut machine = AirSet::new(S::default(), cpu_chips(log_capacity), PUBLIC_WIDTH);
        machine.set_working_set(budget.clone())?;
        let (proving, verifying) = machine.setup(F::from_canonical_u32(pc_start), vec![])?;
        Ok(Self { machine, proving, verifying, log_capacity, working_set: budget })
    }

    pub fn event_memory_bound(&self, program_len: usize) -> usize {
        let rows = 1usize << self.log_capacity;
        rows * size_of::<CpuStepRecord>() + program_len * size_of::<u32>()
    }

    pub(super) fn commit_packet<B: CoreBackend>(
        &self,
        packet: &CpuPacket<B::Witness>,
        backend: &B,
        pass: CommitPass,
        device_bytes: Option<&<B::Witness as Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<Pending<B>, &'static str> {
        let mut spec = cpu::device_witness_spec(
            packet.pc_base,
            packet.end_pc,
            &packet.initial,
            &packet.final_,
        );
        // Each synthetic row is paid by a nonadvancing head. Exact cuts and
        // a full domain therefore select the clock-free layout without a new scan.
        let (name, height) = packet.shape(&spec);
        let full = name == cpu::FULL_NAME;
        spec.full = u32::from(full);
        let shapes = [(name.to_string(), height)];
        let mut pending = Pending::commit(
            Profile::Cpu,
            packet.ordinal,
            &self.machine,
            &self.proving,
            &shapes,
            backend,
            pass,
            |_| {
                if let Some((rom, program_counts)) = &packet.device {
                    let counts = pass.collects_bytes().then_some(program_counts);
                    let (widths, padding) = if full {
                        (cpu::full_storage_widths(), vec![F::zero(); cpu::FULL_WIDTH])
                    } else {
                        (cpu::storage_widths(), cpu::padding_cut(packet.end_pc, &packet.final_))
                    };
                    let trace = backend.cpu_witness(
                        rom,
                        &packet.records,
                        &spec,
                        widths,
                        padding,
                        counts,
                        device_bytes,
                    )?;
                    let start_pc = packet.pc_base + 4 * packet.records[0].pc_idx;
                    let public =
                        cpu::public_cuts(start_pc, packet.end_pc, &packet.initial, &packet.final_)?;
                    return Ok((vec![(name.to_string(), trace)], public.to_vec(), None));
                }
                let rec = cpu::Record::trace(
                    &packet.records,
                    &packet.rom,
                    packet.pc_base,
                    packet.end_pc,
                    &packet.initial,
                    &packet.final_,
                    full,
                )?;
                Ok((
                    vec![(name.to_string(), rec.main.into())],
                    rec.public.to_vec(),
                    Some(rec.bytes),
                ))
            },
        )?;
        pending.register_cuts = Some([packet.initial.clone(), packet.final_.clone()]);
        Ok(pending)
    }
}

fn cpu_chips(log_capacity: usize) -> Vec<Chip<cpu::Air, F>> {
    [false, true]
        .into_iter()
        .map(|full| Chip::new_terminal(cpu::Air { log_capacity, full }))
        .collect()
}

impl CpuKeys<()> {
    pub fn from_verifying(verifying: VerifyingKey<S>, log_capacity: usize) -> Self {
        let machine = AirSet::new(S::default(), cpu_chips(log_capacity), PUBLIC_WIDTH);
        Self { machine, proving: (), verifying, log_capacity, working_set: None }
    }
}

impl<P> CpuKeys<P> {
    pub(super) fn check_layout(
        &self,
        names: &[String],
        heights: &[usize],
        public: &[F],
    ) -> Result<(), &'static str> {
        let ([name], [height]) = (names, heights) else {
            return Err("Cpu source inventory");
        };
        if name != cpu::FULL_NAME {
            return Ok(());
        }
        let number = |offset| -> Result<u32, &'static str> {
            let limb = |i: usize| {
                u16::try_from(public[i].as_canonical_u32())
                    .map(u32::from)
                    .map_err(|_| "Cpu full clock limb")
            };
            Ok(limb(offset)? | (limb(offset + 1)? << 16))
        };
        let start = number(cpu::START_STEP)?;
        let end = number(cpu::END_STEP)?;
        let rows = 1u32 << height;
        if public[cpu::START_MICRO] != F::zero()
            || public[cpu::END_MICRO] != F::zero()
            || public[cpu::POPULATION].as_canonical_u32() != rows
            || !full_clock_range(rows as usize, start, end)
        {
            return Err("Cpu full clock boundary");
        }
        Ok(())
    }

    pub fn description(
        &self,
        names: &[String],
        heights: &[usize],
    ) -> Result<MemberDescription, &'static str> {
        let ([name], [height]) = (names, heights) else {
            return Err("Cpu source inventory");
        };
        let chip = self
            .machine
            .chips
            .iter()
            .find(|chip| chip.name() == *name)
            .ok_or("Cpu source layout")?;
        let source = SourceDescription {
            identity: chip.identity(),
            log_height: *height,
            width: chip.terminal_program().main_width,
        };
        Ok(MemberDescription {
            kind: MemberKind::Cpu,
            sources: Vec::new(),
            source_indices: Vec::new(),
            root_sources: vec![source],
        })
    }
}

pub struct CpuPacket<W: Rv32DeviceWitness> {
    pub ordinal: u64,
    pub records: Vec<CpuStepRecord>,
    pub initial: twist::Cut<F>,
    pub final_: twist::Cut<F>,
    rom: Arc<[cpu::RomRow]>,
    device: Option<(W::CpuRom, W::ProgramCounts)>,
    pub pc_base: u32,
    pub end_pc: u32,
    payload: Mutex<Payload>,
}

impl<W: Rv32DeviceWitness> CpuPacket<W> {
    fn shape(&self, spec: &rv32::witness::CpuWitnessSpec) -> (&'static str, usize) {
        let count = self.records.len();
        let full = self.initial.microstep == F::zero()
            && self.final_.microstep == F::zero()
            && full_clock_range(count, spec.first_step, spec.end_step);
        (if full { cpu::FULL_NAME } else { NAME }, count.next_power_of_two().ilog2() as usize)
    }

    pub(super) fn main_shape(&self) -> (String, usize) {
        let spec = cpu::device_witness_spec(self.pc_base, self.end_pc, &self.initial, &self.final_);
        let (name, height) = self.shape(&spec);
        (name.to_owned(), height)
    }

    pub(super) fn transfer(&self, ingress: &Arc<Ingress>) -> Result<(), String> {
        self.payload.lock().unwrap().transfer(ingress)
    }

    pub(super) fn retire_ingress(&self) -> Result<(), String> {
        self.payload.lock().unwrap().retire_ingress()
    }
}

/// Whole-request instruction-ordered CPU shard builder.
pub struct CpuBuilder<W: Rv32DeviceWitness> {
    rom: Arc<[cpu::RomRow]>,
    device: Option<(W::CpuRom, W::ProgramCounts)>,
    pc_base: u32,
}

impl<W: Rv32DeviceWitness> CpuBuilder<W> {
    pub fn new(
        rom: Arc<[cpu::RomRow]>,
        pc_base: u32,
        device: Option<(W::CpuRom, W::ProgramCounts)>,
    ) -> Self {
        Self { rom, device, pc_base }
    }

    pub(super) fn device_program_counts(&self) -> Option<&W::ProgramCounts> {
        self.device.as_ref().map(|(_, counts)| counts)
    }

    pub(super) fn submit_window(
        &self,
        ordinal: usize,
        records: Vec<CpuStepRecord>,
        start: aot::window::WindowBoundary,
        end: aot::window::WindowBoundary,
        mut payload: Payload,
        program_counts: &mut [u32],
        registry: &Registry,
        emit: &mut impl NativeSink<Witness = W>,
    ) -> Result<(), String> {
        if self.device.is_none() {
            for record in &records {
                if !record.is_micro() {
                    program_counts[record.pc_idx as usize] += 1;
                }
            }
        }
        payload.ensure(records.capacity() * size_of::<CpuStepRecord>())?;
        emit.submit(
            registry,
            Sealed::Cpu(CpuPacket {
                ordinal: ordinal as u64,
                records,
                initial: make_cut(start.step, false, &start.registers),
                final_: make_cut(end.step, false, &end.registers),
                rom: Arc::clone(&self.rom),
                device: self.device.clone(),
                pc_base: self.pc_base,
                end_pc: end.pc,
                payload: Mutex::new(payload),
            }),
        )
    }
}
