//! Instruction-ordered CPU shards and their shared Twist register file.

use super::{packet::CommitPass, unit::Pending};
use crate::backend::CoreBackend;
use aot::window::WindowBoundary;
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
use rv64::{
    native_record::CpuStepRecord,
    semantics,
    syscalls::SyscallCode,
    witness::{CpuWitnessSpec, DeviceWitness, ReplayBuffer},
    ArchitecturalRegister, Image, Operands,
};
use rv64_air::cpu::{
    self,
    record::Record,
    witness::{Fact, MainFact},
    NAME, PUBLIC_WIDTH,
};
use std::sync::{Arc, Mutex};

fn window_cut(step: u32, registers: &[u64; twist::REGISTERS]) -> twist::Cut<F> {
    twist::Cut {
        step: [F::from_canonical_u16(step as u16), F::from_canonical_u16((step >> 16) as u16)],
        microstep: F::zero(),
        words: registers
            .map(|word| std::array::from_fn(|i| F::from_canonical_u16((word >> (16 * i)) as u16))),
    }
}

pub(super) fn full_clock_range(rows: usize, first_step: u32, end_step: u32) -> bool {
    rows.is_power_of_two()
        && end_step < cpu::FULL_CLOCK_LIMIT
        && first_step.checked_add(rows as u32) == Some(end_step)
}

/// Replay stores the old destination and the input operands. Reconstruct the
/// writeback before the AIR writer checks the instruction and its successor.
fn replay_fact(image: &Image, record: &CpuStepRecord) -> Result<Fact, &'static str> {
    let CpuStepRecord { pc_and_micro, step, lhs, rhs_or_before, old: mut previous_register } =
        *record;
    let pc = pc_and_micro & !1;
    let offset = pc.checked_sub(image.pc_base).ok_or("RV64 CPU below ROM")?;
    if pc & 3 != 0 {
        return Err("unaligned RV64 CPU PC");
    }
    let instruction = *image.instructions.get(offset as usize / 4).ok_or("RV64 CPU outside ROM")?;
    if pc_and_micro & 1 != 0 {
        return Ok(Fact::U256Micro { pc, step, values: [lhs, rhs_or_before] });
    }

    let mut memory_before = None;
    let writeback =
        |destination, value| if destination == ArchitecturalRegister::X0 { 0 } else { value };
    let after = match instruction.operands {
        Operands::Binary { destination, .. } => {
            writeback(destination, semantics::alu(instruction.kind, lhs, rhs_or_before))
        }
        Operands::Load { destination, .. } => {
            memory_before = Some(rhs_or_before);
            let address = semantics::decoded::memory_address(instruction, lhs)
                .ok_or("invalid RV64 load address")?;
            writeback(destination, semantics::load(instruction.kind, address, rhs_or_before))
        }
        Operands::Store { .. } => {
            memory_before = Some(rhs_or_before);
            previous_register
        }
        Operands::Branch { .. } => previous_register,
        Operands::Jump { destination, .. } => writeback(destination, u64::from(pc) + 4),
        Operands::PcRelative { destination, .. } => writeback(destination, lhs),
        Operands::GuestCall => {
            // HINT_LEN packs the signed result above the selector. A missing
            // input frame returns all 64 bits set.
            let length = (previous_register >> 32) as u32;
            previous_register = u64::from(previous_register as u32);
            if previous_register == SyscallCode::HINT_LEN as u64 {
                semantics::sext(length)
            } else {
                previous_register
            }
        }
        _ => return Err("nonexecuting RV64 CPU opcode"),
    };
    Ok(Fact::Main(MainFact {
        instruction,
        pc,
        step,
        reads: [lhs, rhs_or_before, previous_register],
        after,
        memory_before,
    }))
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
        device_bytes: Option<&<B::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<Pending<B>, &'static str> {
        let spec = &packet.spec;
        let (name, height) = packet.main_shape();
        if height > self.log_capacity {
            return Err("CPU capacity exceeded");
        }
        let full = spec.full != 0;
        let shapes = [(name.clone(), height)];
        let mut pending = Pending::commit(
            Profile::Cpu,
            packet.ordinal,
            &self.machine,
            &self.proving,
            &shapes,
            backend,
            pass,
            |_| {
                let public = cpu::public_cuts(
                    packet.records[0].pc_and_micro,
                    spec.end_pc,
                    &packet.initial,
                    &packet.final_,
                )?;
                let Some((rom, program_counts)) = &packet.device else {
                    let facts = packet.records.iter().map(|row| replay_fact(&packet.rom, row));
                    let record = Record::trace_iter(facts, &public)?;
                    return Ok((
                        vec![(name, record.main.into())],
                        public.to_vec(),
                        Some(record.bytes),
                    ));
                };
                let padding = if full || packet.records.len().is_power_of_two() {
                    vec![F::zero(); if full { cpu::FULL_WIDTH } else { cpu::WIDTH }]
                } else {
                    Fact::Padding { pc: spec.end_pc, step: spec.end_step, previous_active: false }
                        .main_row::<F>(false, &mut Vec::new())?
                        .to_vec()
                };
                let trace = backend.cpu_witness(
                    rom,
                    &packet.records,
                    spec,
                    cpu::storage_widths(full),
                    padding,
                    pass.collects_bytes().then_some(program_counts),
                    device_bytes,
                )?;
                Ok((vec![(name, trace)], public.to_vec(), None))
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

pub struct CpuPacket<W: DeviceWitness> {
    pub ordinal: u64,
    pub records: ReplayBuffer<CpuStepRecord>,
    pub initial: twist::Cut<F>,
    pub final_: twist::Cut<F>,
    rom: Arc<Image>,
    device: Option<(W::CpuRom, W::ProgramCounts)>,
    spec: CpuWitnessSpec,
    payload: Mutex<Payload>,
}

pub struct CpuBuilder<W: DeviceWitness> {
    pub rom: Arc<Image>,
    pub device: Option<(W::CpuRom, W::ProgramCounts)>,
}

impl<W: DeviceWitness> CpuBuilder<W> {
    pub fn submit_window(
        &self,
        ordinal: usize,
        records: ReplayBuffer<CpuStepRecord>,
        start: WindowBoundary,
        end: WindowBoundary,
        mut payload: Payload,
    ) -> Result<CpuPacket<W>, String> {
        let rows = records.len();
        let first = records.first().ok_or("empty RV64 CPU packet")?;
        if u64::from(first.pc_and_micro) != start.pc
            || first.step != start.step
            || end.step <= start.step
            || (end.step - start.step) as usize > rows
        {
            return Err("invalid RV64 CPU packet boundary".into());
        }
        payload.ensure(records.capacity() * size_of::<CpuStepRecord>())?;
        let initial = window_cut(start.step, &start.registers);
        let final_ = window_cut(end.step, &end.registers);
        let spec = CpuWitnessSpec {
            pc_base: self.rom.pc_base,
            end_pc: u32::try_from(end.pc).map_err(|_| "RV64 end PC outside ROM")?,
            first_step: start.step,
            end_step: end.step,
            u256_code: SyscallCode::U256XU2048_MUL as u32,
            full: u32::from(full_clock_range(rows, start.step, end.step)),
        };
        Ok(CpuPacket {
            ordinal: ordinal as u64,
            records,
            initial,
            final_,
            rom: self.rom.clone(),
            device: self.device.clone(),
            spec,
            payload: Mutex::new(payload),
        })
    }
}

impl<W: DeviceWitness> CpuPacket<W> {
    pub fn main_shape(&self) -> (String, usize) {
        let name = if self.spec.full != 0 { cpu::FULL_NAME } else { NAME };
        (name.to_owned(), self.records.len().next_power_of_two().ilog2() as usize)
    }

    pub fn transfer(&self, ingress: &Arc<Ingress>) -> Result<(), String> {
        self.payload.lock().unwrap().transfer(ingress)
    }

    pub fn retire_ingress(&self) -> Result<(), String> {
        self.payload.lock().unwrap().retire_ingress()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rv64::{Inst, Opcode};

    const PC: u32 = 0x20_0800;

    #[test]
    fn host_replay_preserves_hint_and_microstep() {
        let call = Inst::new(Opcode::ECALL, 0, 0, 0, false, false);
        let code = SyscallCode::U256XU2048_MUL as u32;
        let select = Inst::new(Opcode::ADD, 5, 0, code, false, true);
        let image = Image::new(vec![call, select, call], PC, PC);
        let hint = CpuStepRecord {
            pc_and_micro: PC,
            step: 65535,
            lhs: 0x1_0000_8004,
            rhs_or_before: 0x2_0000_1004,
            old: SyscallCode::HINT_LEN as u64 | (u64::from(u32::MAX) << 32),
        };
        let Fact::Main(fact) = replay_fact(&image, &hint).unwrap() else { unreachable!() };
        assert_eq!(fact.reads[2], SyscallCode::HINT_LEN as u64);
        assert_eq!(fact.after, u64::MAX);
        let set_selector = CpuStepRecord {
            pc_and_micro: PC + 4,
            step: 65536,
            lhs: 0,
            rhs_or_before: u64::from(code),
            old: fact.after,
        };
        let primary =
            CpuStepRecord { pc_and_micro: PC + 8, step: 65537, old: u64::from(code), ..hint };
        let micro = CpuStepRecord {
            pc_and_micro: primary.pc_and_micro | 1,
            step: primary.step,
            lhs: 0x3_0000_4004,
            rhs_or_before: 0x4_0000_2004,
            old: 0,
        };
        let mut regs = [0; 32];
        regs[5] = fact.reads[2];
        regs[10..14].copy_from_slice(&[
            hint.lhs,
            hint.rhs_or_before,
            micro.lhs,
            micro.rhs_or_before,
        ]);
        let start = window_cut(hint.step, &regs);
        regs[5] = u64::from(code);
        let end = window_cut(primary.step + 1, &regs);
        let public = cpu::public_cuts(PC, PC + 12, &start, &end).unwrap();
        let trace = |rows: &[CpuStepRecord]| {
            Record::trace_iter(rows.iter().map(|r| replay_fact(&image, r)), &public)
        };
        let tail = trace(&[hint, set_selector, primary, micro]).unwrap();
        assert_eq!(tail.main.width(), cpu::WIDTH);
        assert_eq!(tail.main.height(), 4);
        assert!(trace(&[hint, set_selector, primary]).is_err());
        assert!(trace(&[hint, set_selector, micro, primary]).is_err());
    }

    #[test]
    fn host_replay_loads_above_four_gib_and_discards_x0() {
        let image = Image::new(
            vec![
                Inst::new(Opcode::LB, 3, 6, u32::MAX, false, true),
                Inst::new(Opcode::ADD, 0, 3, 1, false, true),
            ],
            PC,
            PC,
        );
        let load = CpuStepRecord {
            pc_and_micro: PC,
            step: 1,
            lhs: 0x1_0000_0008,
            rhs_or_before: 0x8000_0000_0000_0000,
            old: 0,
        };
        let add = CpuStepRecord {
            pc_and_micro: PC + 4,
            step: 2,
            lhs: (-128i64) as u64,
            rhs_or_before: 1,
            old: 0,
        };
        let Fact::Main(fact) = replay_fact(&image, &load).unwrap() else { unreachable!() };
        assert_eq!(fact.after, add.lhs);
        let mut regs = [0; 32];
        regs[6] = load.lhs;
        let start = window_cut(1, &regs);
        regs[3] = add.lhs;
        let end = window_cut(3, &regs);
        let public = cpu::public_cuts(PC, PC + 8, &start, &end).unwrap();
        let full = Record::trace_iter([load, add].iter().map(|r| replay_fact(&image, r)), &public)
            .unwrap();
        assert_eq!(full.main.width(), cpu::FULL_WIDTH);
        for pc_and_micro in [PC - 4, PC + 2, PC + 8] {
            assert!(replay_fact(&image, &CpuStepRecord { pc_and_micro, ..load }).is_err());
        }
    }
}
