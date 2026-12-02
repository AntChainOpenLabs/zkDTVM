//! Allocation-light plain execution used by simulation and gas estimation.
//!
//! This runtime contains only guest-visible state and host I/O. It has no
//! access stamps, checkpoint meter, replay journal, capture sink, or witness
//! records. Instruction and guest-call value semantics are shared with windowed
//! execution through the same instruction and syscall handlers.

use std::{collections::VecDeque, sync::Arc};

use rv32::{
    execution::{HostServices, RunOutcome, RunRequest, RunStatus},
    CompletedStep, ExecHook, GuestCallResult, Stepper,
};

use crate::{
    memory::PagedMemory,
    syscalls::{execute_guest_call, GuestCallContext, SyscallCode},
    ArchitecturalRegister, ExecutionCommitments, Image, RunError, RunReport,
};

/// Plain-state runtime used only by [`crate::FastInterpreter`].
pub(crate) struct PlainRuntime<H: HostServices> {
    program: Arc<Image>,
    pc: u32,
    cycles: u64,
    registers: [u32; 32],
    memory: PagedMemory<u32>,
    uninitialized: PagedMemory<u32>,
    input: VecDeque<Vec<u8>>,
    public_output: Vec<u8>,
    commitments: ExecutionCommitments,
    max_cycles: Option<u64>,
    host: H,
    output: crate::io::TextOutput,
    report: RunReport,
    guest_next_pc: u32,
    guest_exit_code: u32,
    keccak_sponges: crate::syscalls::sponge::Contexts,
}

impl<H: HostServices> PlainRuntime<H> {
    #[must_use]
    pub fn new(program: Image, request: RunRequest, host: H) -> Self {
        let input = request.input.into();
        Self {
            pc: program.pc_start,
            program: Arc::new(program),
            cycles: 0,
            registers: [0; 32],
            memory: PagedMemory::default(),
            uninitialized: PagedMemory::default(),
            input,
            public_output: Vec::new(),
            commitments: ExecutionCommitments::default(),
            max_cycles: request.policy.max_cycles,
            host,
            output: crate::io::TextOutput::default(),
            report: RunReport::default(),
            guest_next_pc: 0,
            guest_exit_code: 0,
            keccak_sponges: Default::default(),
        }
    }

    pub fn run(&mut self) -> Result<(), RunError> {
        loop {
            if self.step()? {
                break;
            }
        }
        self.report.touched_memory_addresses = (self.program.memory_image.len()
            + self
                .memory
                .keys()
                .filter(|address| !self.program.memory_image.contains_key(address))
                .count()) as u64;
        Ok(())
    }

    pub fn into_outcome(mut self) -> (RunOutcome, RunReport) {
        for (index, tail) in self.output.take_tails().into_iter().enumerate() {
            crate::io::emit_text(&mut self.host, index as u32 + 1, tail.as_bytes());
        }
        let outcome = RunOutcome {
            status: RunStatus { exit_code: 0 },
            cycles: self.cycles,
            public_output: self.public_output,
            committed_digest: self.commitments.committed_digest,
        };
        (outcome, self.report)
    }

    #[inline]
    #[must_use]
    pub fn register(&self, register: ArchitecturalRegister) -> u32 {
        self.registers[register as usize]
    }

    #[must_use]
    #[cfg(test)]
    pub const fn registers(&self) -> [u32; 32] {
        self.registers
    }

    #[must_use]
    #[cfg(test)]
    pub const fn pc(&self) -> u32 {
        self.pc
    }

    #[inline]
    fn write_register(&mut self, register: ArchitecturalRegister, value: u32) {
        if register != ArchitecturalRegister::X0 {
            self.registers[register as usize] = value;
        }
    }

    fn check_hint_destination(&self, address: u32, len: u32) -> Result<(), RunError> {
        if len == 0 {
            return Ok(());
        }
        for offset in (0..len).step_by(4) {
            let word = address + offset;
            if self.memory.get(word).is_some()
                || self.program.memory_image.contains_key(&word)
                || self.uninitialized.get(word).is_some()
            {
                return Err(RunError::InvalidSyscallUsage(u64::from(
                    SyscallCode::HINT_READ.syscall_id(),
                )));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn word(&self, address: u32) -> u32 {
        crate::memory::validate_word_address(address);
        self.memory
            .get(address)
            .or_else(|| self.program.memory_image.get(&address))
            .or_else(|| self.uninitialized.get(address))
            .copied()
            .unwrap_or(0)
    }

    #[inline]
    fn read_word(&mut self, address: u32) -> u32 {
        crate::memory::validate_word_address(address);
        if let Some(&value) =
            self.memory.get(address).or_else(|| self.program.memory_image.get(&address))
        {
            return value;
        }
        let value = self.uninitialized.get(address).copied().unwrap_or_default();
        self.memory.insert(address, value);
        value
    }

    #[inline]
    fn write_word(&mut self, address: u32, value: u32) {
        crate::memory::validate_word_address(address);
        self.memory.insert(address, value);
    }

    fn step(&mut self) -> Result<bool, RunError> {
        let offset = self.pc.checked_sub(self.program.pc_base).ok_or(RunError::Unimplemented())?;
        let instruction = *self
            .program
            .instructions
            .get((offset / 4) as usize)
            .filter(|_| offset % 4 == 0)
            .ok_or(RunError::Unimplemented())?;
        if let Some(limit) = self.max_cycles.filter(|&limit| self.cycles >= limit) {
            return Err(RunError::ExceededCycleLimit(limit));
        }
        self.report.opcode_counts[instruction.kind] += 1;
        Stepper::new(self).step(instruction)?;
        self.cycles += 1;
        if self.cycles >= u64::from(u32::MAX) {
            return Err(RunError::ExecutionTimeExhausted);
        }
        Ok(self.pc == 0 && instruction.kind == crate::Opcode::ECALL)
    }
}

impl<H: HostServices> GuestCallContext for PlainRuntime<H> {
    const WITNESS: bool = false;

    fn sponge_step(&self) -> u32 {
        self.cycles as u32 + 1
    }
    fn sponges(&mut self) -> &mut crate::syscalls::sponge::Contexts {
        &mut self.keccak_sponges
    }

    fn next_pc(&self) -> u32 {
        self.guest_next_pc
    }
    fn mr(&mut self, address: u32) -> u32 {
        self.read_word(address)
    }

    fn mr_slice(&mut self, address: u32, len: usize) -> Vec<u32> {
        (0..len).map(|index| self.read_word(address + index as u32 * 4)).collect()
    }

    fn mw(&mut self, address: u32, value: u32) {
        self.write_word(address, value);
    }

    fn mw_slice(&mut self, address: u32, values: &[u32]) {
        for (index, &value) in values.iter().enumerate() {
            self.write_word(address + index as u32 * 4, value);
        }
    }

    fn read_word_untraced(&mut self, address: u32) -> u32 {
        self.word(address)
    }
    fn read_words_untraced(&mut self, address: u32, len: usize) -> Vec<u32> {
        (0..len).map(|index| self.word(address + index as u32 * 4)).collect()
    }
    fn register(&mut self, register: ArchitecturalRegister) -> u32 {
        PlainRuntime::register(self, register)
    }
    fn byte(&mut self, address: u32) -> u8 {
        let word = self.word(address - address % 4);
        (word >> ((address % 4) * 8)) as u8
    }
    fn set_next_pc(&mut self, next_pc: u32) {
        self.guest_next_pc = next_pc;
    }
    fn set_exit_code(&mut self, exit_code: u32) {
        self.guest_exit_code = exit_code;
    }

    fn commit(&mut self, index: u32, word: u32) {
        self.commitments.committed_digest[index as usize] = word;
    }

    fn hint_len(&self) -> u32 {
        self.input.front().map_or(u32::MAX, |chunk| chunk.len() as u32)
    }

    fn read_hint(&mut self, address: u32, len: u32) -> Result<(), RunError> {
        crate::syscalls::validate_hint(self.input.front().map(|chunk| chunk.len()), address, len)?;
        self.check_hint_destination(address, len)?;
        let chunk = self.input.pop_front().expect("validated hint exists");
        for offset in (0..len).step_by(4) {
            let index = offset as usize;
            let word = u32::from_le_bytes([
                chunk[index],
                chunk.get(index + 1).copied().unwrap_or(0),
                chunk.get(index + 2).copied().unwrap_or(0),
                chunk.get(index + 3).copied().unwrap_or(0),
            ]);
            self.uninitialized.insert(address + offset, word);
        }
        Ok(())
    }

    fn record_syscall(&mut self, code: SyscallCode) {
        self.report.syscall_counts[code] += 1;
    }
    fn prepare_guest_call(&mut self, next_pc: u32) {
        self.guest_next_pc = next_pc;
        self.guest_exit_code = 0;
    }
    fn exit_code(&self) -> u32 {
        self.guest_exit_code
    }

    fn push_input_front(&mut self, value: Vec<u8>) {
        self.input.push_front(value);
    }
    fn append_public_output(&mut self, bytes: &[u8]) {
        self.public_output.extend_from_slice(bytes);
    }

    fn process_text_write(&mut self, descriptor: u32, text: &str) -> String {
        self.output.write(descriptor, text, self.cycles, &mut self.report, |message| {
            tracing::debug!("{message}")
        })
    }

    fn reserve_host_write(&mut self, bytes: usize) -> Result<(), RunError> {
        self.host.reserve_write(bytes).map_err(|_| RunError::HostIoLimitExceeded)
    }
    fn write_host(&mut self, descriptor: u32, bytes: &[u8]) {
        let result = if descriptor == 1 {
            self.host.write_stdout(bytes)
        } else {
            self.host.write_stderr(bytes)
        };
        if result.is_err() {
            tracing::error!("guest output failed for descriptor {descriptor}");
        }
    }
}

impl<H: HostServices> ExecHook for PlainRuntime<H> {
    fn pc(&self) -> u32 {
        self.pc
    }
    fn begin_step(&mut self, _instruction: crate::Inst) {}
    fn read_register(&mut self, register: ArchitecturalRegister) -> u32 {
        self.register(register)
    }
    fn peek_register(&mut self, register: ArchitecturalRegister) -> u32 {
        self.register(register)
    }
    fn write_register(&mut self, register: ArchitecturalRegister, value: u32) {
        PlainRuntime::write_register(self, register, value);
    }
    fn read_word(&mut self, address: u32) -> u32 {
        PlainRuntime::read_word(self, address)
    }
    fn peek_word(&mut self, address: u32) -> u32 {
        self.word(address)
    }
    fn write_word(&mut self, address: u32, value: u32) {
        PlainRuntime::write_word(self, address, value);
    }
    fn execute_guest_call(
        &mut self,
        raw_code: u32,
        code: SyscallCode,
        first_argument: u32,
        second_argument: u32,
        next_pc: u32,
    ) -> Result<GuestCallResult, RunError> {
        execute_guest_call(self, raw_code, code, first_argument, second_argument, next_pc)
    }
    fn publish_step(&mut self, _step: CompletedStep) {}
    fn set_pc(&mut self, next_pc: u32) {
        self.pc = next_pc;
    }
}

#[cfg(test)]
#[path = "fast/tests.rs"]
mod instruction_tests;
