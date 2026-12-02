//! The single RV32 fetch/decode/execute skeleton.
//!
//! The dry interpreter and window executor supply access and capture
//! policies. Instruction category dispatch, operand order, state transitions,
//! PC updates, and guest-call placement live only here.

use crate::{
    semantics, syscalls::SyscallCode, ArchitecturalRegister, Inst, Operands, RunError, ValueSource,
};

const fn align(address: u32) -> u32 {
    address - address % 4
}

/// Semantic result of one instruction. This is a short-lived stack value.
pub struct CompletedStep {
    pub instruction: Inst,

    pub destination: Option<ArchitecturalRegister>,
    pub guest_call: Option<GuestCallResult>,
}

/// Values produced by a guest call and consumed by the instruction kernel.
#[derive(Clone, Copy)]
pub struct GuestCallResult {
    pub code: SyscallCode,
    pub returned: u32,
    pub first_argument: u32,
    pub second_argument: u32,
    pub next_pc: u32,
}

/// Static storage/host/capture capability used by the one execution skeleton.
pub trait ExecHook {
    fn pc(&self) -> u32;

    fn begin_step(&mut self, instruction: Inst);
    fn read_register(&mut self, register: ArchitecturalRegister) -> u32;
    fn peek_register(&mut self, register: ArchitecturalRegister) -> u32;
    fn write_register(&mut self, register: ArchitecturalRegister, value: u32);
    fn read_word(&mut self, address: u32) -> u32;
    fn peek_word(&mut self, address: u32) -> u32;
    fn write_word(&mut self, address: u32, value: u32);
    fn execute_guest_call(
        &mut self,
        raw_code: u32,
        code: SyscallCode,
        first_argument: u32,
        second_argument: u32,
        next_pc: u32,
    ) -> Result<GuestCallResult, RunError>;

    fn publish_step(&mut self, step: CompletedStep);
    fn set_pc(&mut self, next_pc: u32);
}

#[inline]
fn read_source<H: ExecHook>(machine: &mut H, source: ValueSource) -> u32 {
    match source {
        ValueSource::Register(register) => machine.read_register(register),
        ValueSource::Immediate(value) => value,
    }
}

/// Run decoded operations with the caller's storage and observation policies.
pub struct Stepper<'a, H: ExecHook> {
    hook: &'a mut H,
}

impl<'a, H: ExecHook> Stepper<'a, H> {
    #[inline]
    pub fn new(hook: &'a mut H) -> Self {
        Self { hook }
    }

    /// Execute one already-decoded operation.
    #[inline]
    pub fn step(&mut self, instruction: Inst) -> Result<(), RunError> {
        let machine = &mut *self.hook;
        machine.begin_step(instruction);
        let pc = machine.pc();

        let mut next_pc = pc.wrapping_add(4);
        let mut destination = None;
        let mut guest_call = None;

        match instruction.operands {
            Operands::Binary { destination: target, left, right } => {
                let right_value = read_source(machine, right);
                let left_value = read_source(machine, left);
                let value = semantics::alu(instruction.kind, left_value, right_value);
                machine.write_register(target, value);
                destination = Some(target);
            }
            Operands::Load { destination: target, base, offset } => {
                let base_value = machine.read_register(base);
                let address = base_value.wrapping_add(offset);
                if !semantics::is_valid_word_address(align(address)) {
                    return Err(RunError::InvalidMemoryAccess(instruction.kind, address));
                }
                let value =
                    semantics::load(instruction.kind, address, machine.read_word(align(address)))?;
                machine.write_register(target, value);
                destination = Some(target);
            }
            Operands::Store { source, base, offset } => {
                // Frozen access order is base (left) before source (destination).
                let base_value = machine.read_register(base);
                let source_value = machine.read_register(source);
                let address = base_value.wrapping_add(offset);
                if !semantics::is_valid_word_address(align(address)) {
                    return Err(RunError::InvalidMemoryAccess(instruction.kind, address));
                }
                let value = semantics::store(
                    instruction.kind,
                    address,
                    source_value,
                    machine.peek_word(align(address)),
                )?;
                machine.write_word(align(address), value);
            }
            Operands::Branch { left: left_register, right: right_register, offset } => {
                // Frozen access order is right (left slot) before left (destination slot).
                let right_value = machine.read_register(right_register);
                let left_value = machine.read_register(left_register);
                if semantics::branch(instruction.kind, left_value, right_value) {
                    next_pc = pc.wrapping_add(offset);
                    if next_pc & 3 != 0 {
                        return Err(RunError::MisalignedInstruction(next_pc));
                    }
                }
            }
            Operands::Jump { destination: target, base, offset } => {
                let base_value = base.map_or(0, |register| machine.read_register(register));
                let (link, target_pc) = semantics::jump(instruction.kind, pc, base_value, offset);
                if target_pc & 3 != 0 {
                    return Err(RunError::MisalignedInstruction(target_pc));
                }
                machine.write_register(target, link);
                destination = Some(target);
                next_pc = target_pc;
            }
            Operands::PcRelative { destination: target, offset } => {
                let value = semantics::pc_relative(pc, offset);
                machine.write_register(target, value);
                destination = Some(target);
            }
            Operands::GuestCall => {
                let syscall_id = machine.peek_register(ArchitecturalRegister::X5);
                let second_argument = machine.read_register(ArchitecturalRegister::X11);
                let first_argument = machine.read_register(ArchitecturalRegister::X10);
                let code = SyscallCode::try_from_u32(syscall_id)
                    .ok_or(RunError::UnsupportedSyscall(syscall_id))?;
                let call = machine.execute_guest_call(
                    syscall_id,
                    code,
                    first_argument,
                    second_argument,
                    next_pc,
                )?;
                machine.write_register(ArchitecturalRegister::X5, call.returned);

                next_pc = call.next_pc;
                destination = Some(ArchitecturalRegister::X5);
                guest_call = Some(call);
            }
            Operands::Breakpoint => return Err(RunError::Breakpoint()),
            Operands::Unimplemented => return Err(RunError::Unimplemented()),
        };

        machine.publish_step(CompletedStep { instruction, destination, guest_call });
        machine.set_pc(next_pc);

        Ok(())
    }
}
