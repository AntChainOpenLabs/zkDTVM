//! Canonical syscall and short-block edges for a fixed-window executor.

use std::{collections::VecDeque, io, sync::Arc};

mod memory;
#[cfg(test)]
pub(crate) mod tests;
pub use memory::PortableRam;

use rv32::{
    execution::{HostServices, RunOutcome, RunRequest, RunStatus},
    field_op::FieldOperation,
    CompletedStep, ExecHook, GuestCallResult, Stepper,
};

use crate::{
    syscalls::{execute_guest_call, GuestCallContext, SyscallCode},
    ArchitecturalRegister, CapturePolicy, ExecutionCommitments, Image, Inst, Opcode, RunError,
    RunReport,
};

/// Memory operations at the canonical execution edge. The caller owns the
/// mapping and its initialized-word protection.
pub trait WindowMemory {
    fn word(&self, address: u32) -> u32;
    fn set_word(&mut self, address: u32, value: u32);
    fn touch(&mut self, address: u32);
    fn with_words<R>(&self, address: u32, len: usize, read: impl FnOnce(&[u32]) -> R) -> R;
    fn set_words(&mut self, address: u32, values: &[u32]);
    fn touch_words(&mut self, address: u32, len: usize);
    fn check_hint_destination(&self, address: u32, len: u32) -> Result<(), RunError>;
    fn import_frame(&mut self, address: u32, frame: &[u8]);
}

/// A successfully consumed hint frame, before any later materialization.
/// The whole destination was checked before the frame left the input queue.
#[derive(Debug, Clone)]
pub struct HintImportObservation {
    pub pointer: u32,
    pub bytes: std::sync::Arc<[u8]>,
}

pub use rv32::precompile_layout::CallHeader;

pub struct WindowCall {
    pub header: CallHeader,
    pub import: Option<HintImportObservation>,
    pub hints: Vec<u64>,
}

pub struct WindowEdge {
    pub opcode: Opcode,
    pub destination_is_zero: bool,
    pub address: Option<u32>,
    pub old_word: Option<u32>,
    pub call: Option<WindowCall>,
}

#[derive(Clone, Copy)]
struct GuestRegisters {
    pc: u32,
    words: [u32; 32],
}

pub struct WindowGuest<M, H, C: CapturePolicy> {
    pub memory: M,
    host: H,
    registers: GuestRegisters,
    steps: u64,
    max_cycles: Option<u64>,
    input: VecDeque<Vec<u8>>,
    public: Vec<u8>,
    commitments: ExecutionCommitments,
    output: crate::io::TextOutput,
    next_pc: u32,
    exit_code: u32,
    halted: bool,
    capture: std::marker::PhantomData<C>,
    old_destination: u32,
    address: Option<u32>,
    old_word: Option<u32>,
    opcode: Opcode,
    sidecar: Option<WindowEdge>,
    import: Option<HintImportObservation>,
    precompile_start: usize,
    precompile_words: Vec<u32>,
    jumpdest_words: Vec<u32>,
    hints: Vec<u64>,
    keccak_sponges: crate::syscalls::sponge::Contexts,
}

impl<M: WindowMemory, H: HostServices<Error = io::Error>, C: CapturePolicy> WindowGuest<M, H, C> {
    pub fn new(memory: M, host: H, pc: u32, request: RunRequest) -> Self {
        Self {
            memory,
            host,
            registers: GuestRegisters { pc, words: [0; 32] },
            steps: 0,
            max_cycles: request.policy.max_cycles,
            input: request.input.into(),
            public: Vec::new(),
            commitments: ExecutionCommitments::default(),
            output: crate::io::TextOutput::default(),
            next_pc: 0,
            exit_code: 0,
            halted: false,
            capture: std::marker::PhantomData,
            old_destination: 0,
            address: None,
            old_word: None,
            opcode: Opcode::UNIMP,
            sidecar: None,
            import: None,
            precompile_start: 0,
            precompile_words: Vec::new(),
            jumpdest_words: Vec::new(),
            hints: Vec::new(),
            keccak_sponges: Default::default(),
        }
    }

    pub fn pc(&self) -> u32 {
        self.registers.pc
    }
    pub fn is_halted(&self) -> bool {
        self.halted
    }
    pub fn registers(&self) -> &[u32; 32] {
        &self.registers.words
    }
    pub fn steps(&self) -> u64 {
        self.steps
    }
    pub fn allowance(&self, limit: u32) -> Result<u32, RunError> {
        let Some(max) = self.max_cycles else { return Ok(limit) };
        if self.steps >= max {
            return Err(RunError::ExceededCycleLimit(max));
        }
        Ok((max - self.steps).min(u64::from(limit)) as u32)
    }

    pub fn apply_fast(
        &mut self,
        pc: u32,
        registers: &[u32; 32],
        count: u32,
    ) -> Result<(), RunError> {
        self.registers.pc = pc;
        self.registers.words.copy_from_slice(registers);
        self.account_steps(u64::from(count))
    }

    fn account_steps(&mut self, count: u64) -> Result<(), RunError> {
        self.steps += count;
        if let Some(max) = self.max_cycles.filter(|&max| self.steps > max) {
            return Err(RunError::ExceededCycleLimit(max));
        }
        if self.steps >= u64::from(u32::MAX) {
            return Err(RunError::ExecutionTimeExhausted);
        }
        Ok(())
    }

    pub fn edge(&mut self, image: &Image) -> Result<Option<WindowEdge>, RunError> {
        self.allowance(1)?;
        let pc = self.pc();
        if pc & 3 != 0 {
            return Err(RunError::MisalignedInstruction(pc));
        }
        let offset = pc.checked_sub(image.pc_base).ok_or(RunError::Unimplemented())?;
        let index = offset as usize / 4;
        let instruction = *image.instructions.get(index).ok_or(RunError::Unimplemented())?;
        Stepper::new(self).step(instruction)?;
        self.account_steps(1)?;
        Ok(self.sidecar.take())
    }

    pub fn take_precompiles(&mut self) -> Vec<u32> {
        self.precompile_start = 0;
        std::mem::replace(
            &mut self.precompile_words,
            Vec::with_capacity(if C::WITNESS { 4096 } else { 0 }),
        )
    }

    fn words<const N: usize>(&self, ptr: u32) -> [u32; N] {
        self.memory.with_words(ptr, N, |words| words.try_into().unwrap())
    }

    pub fn finish(mut self) -> (RunOutcome, M) {
        for (index, tail) in self.output.take_tails().into_iter().enumerate() {
            crate::io::emit_text(&mut self.host, index as u32 + 1, tail.as_bytes());
        }
        let outcome = RunOutcome {
            status: RunStatus { exit_code: self.exit_code },
            cycles: self.steps,
            public_output: self.public,
            committed_digest: self.commitments.committed_digest,
        };
        (outcome, self.memory)
    }

    fn value(&self, register: ArchitecturalRegister) -> u32 {
        self.registers.words[register as usize]
    }
}

impl<M: WindowMemory, H: HostServices<Error = io::Error>, C: CapturePolicy> GuestCallContext
    for WindowGuest<M, H, C>
{
    const WITNESS: bool = C::WITNESS;
    const FIXED_WINDOW: bool = true;

    fn sponge_step(&self) -> u32 {
        self.steps as u32 + 1
    }
    fn sponges(&mut self) -> &mut crate::syscalls::sponge::Contexts {
        &mut self.keccak_sponges
    }

    fn take_jumpdest_words(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.jumpdest_words)
    }

    fn record_jumpdest(&mut self, mut words: Vec<u32>) {
        self.record_words(&[&words]);
        words.clear();
        self.jumpdest_words = words;
    }

    fn try_aligned_256(&mut self, op: abi::syscalls::Aligned256, first: u32, second: u32) -> bool {
        use abi::syscalls::Aligned256;
        let dst = self.words::<8>(first);
        let src = if op == Aligned256::IsZero {
            [0; 8]
        } else {
            let src = self.words::<8>(second);
            self.memory.touch_words(second, 8);
            src
        };
        if op == Aligned256::Swap {
            self.memory.set_words(second, &dst);
        }
        self.memory.touch_words(first, 8);
        self.memory.set_words(first, &op.destination(&dst, &src));
        self.record_words(&[&src, &[0], &dst]);
        true
    }

    fn try_fixed_words(&mut self, code: SyscallCode, first: u32, second: u32) -> bool {
        if let Some(op) = abi::syscalls::Shift256::from_code(code as u32) {
            let shift = if op.scalar() {
                [0; 8]
            } else {
                let words = self.words::<8>(second);
                self.memory.touch_words(second, 8);
                words
            };
            let value = self.words::<8>(first);
            let output = op.destination(&value, op.amount(second, &shift));
            self.memory.touch_words(first, 8);
            self.memory.set_words(first, &output);
            self.record_words(&[&shift, &[0], &value]);
            return true;
        }
        match code {
            SyscallCode::UINT256_DIVREM => {
                let y = self.words::<8>(second);
                if y == [0; 8] {
                    return false;
                }
                let x = self.words::<8>(first);
                let (quotient, remainder) = curves::uint256::div_rem(&x, &y);
                self.memory.touch_words(second, 8);
                self.memory.touch_words(first, 16);
                self.memory.set_words(first, &quotient);
                self.memory.set_words(first + 32, &remainder);
                self.record_words(&[&x, &y, &[0; 8], &quotient, &remainder]);
            }
            SyscallCode::UINT256_ADDMOD => {
                let modulus = self.words::<8>(first);
                if modulus[0] < 2 && modulus[1..] == [0; 7] {
                    return false;
                }
                let y = self.words::<8>(second);
                let x = self.words::<8>(second + 32);
                let (quotient, remainder) = curves::uint256::add_div_rem(&x, &y, &modulus);
                self.memory.touch_words(second, 16);
                self.memory.touch_words(first, 8);
                self.memory.set_words(first, &remainder);
                self.record_words(&[&x, &y, &modulus, &quotient, &remainder]);
            }
            SyscallCode::UINT256_MUL => {
                let x = self.words::<8>(first);
                let ym = self.words::<16>(second);
                let value = curves::uint256::mul_mod(
                    &x,
                    ym[..8].try_into().unwrap(),
                    ym[8..].try_into().unwrap(),
                );
                self.memory.touch_words(second, 16);
                self.memory.touch_words(first, 8);
                self.memory.set_words(first, &value);
                self.record_words(&[&x, &ym, &value]);
            }
            SyscallCode::KECCAK_PERMUTE => {
                let old = self.words::<50>(first);
                let state = crate::syscalls::sponge::permute_state(
                    crate::syscalls::sponge::word_state(&old),
                );
                let new = crate::syscalls::sponge::state_words(&state);
                self.memory.touch_words(first, 50);
                self.memory.set_words(first, &new);
                self.record_words(&[&old, &new]);
            }
            SyscallCode::SHA_EXTEND => {
                let mut w = [0; 64];
                w[..16].copy_from_slice(&self.words::<16>(first));
                for i in 16..64 {
                    w[i] =
                        ::protocol::sha256::schedule_word(w[i - 15], w[i - 2], w[i - 16], w[i - 7]);
                }
                self.memory.touch_words(first, 64);
                self.memory.set_words(first + 64, &w[16..]);
                self.record_words(&[&w]);
            }
            SyscallCode::SHA_COMPRESS => {
                let w = self.words::<64>(first);
                let h = self.words::<8>(second);
                let mut v = h;
                for (&word, k) in w.iter().zip(::protocol::sha256::SHA_COMPRESS_K) {
                    ::protocol::sha256::compression_round(&mut v, word, k);
                }
                let new: [u32; 8] = std::array::from_fn(|i| h[i].wrapping_add(v[i]));
                self.memory.touch_words(first, 64);
                self.memory.touch_words(second, 8);
                self.memory.set_words(second, &new);
                self.record_words(&[&w, &h, &new]);
            }
            _ => return false,
        }
        true
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn try_fp2(
        &mut self,
        field: curves::weierstrass::FieldType,
        x_ptr: u32,
        y_ptr: u32,
        op: FieldOperation,
    ) -> bool {
        use curves::weierstrass::FieldType;
        macro_rules! execute {
            ($n:expr, $op:path) => {{
                let x = self.words::<$n>(x_ptr);
                let y = self.words::<$n>(y_ptr);
                let Some(result) = $op(&x, &y, op) else { return false };
                self.memory.touch_words(y_ptr, $n);
                self.memory.touch_words(x_ptr, $n);
                self.memory.set_words(x_ptr, &result);
                self.record_words(&[&x, &y, &result]);
            }};
        }
        match field {
            FieldType::Bn254 => execute!(16, crate::syscalls::precompiles::fptower::bn_fp2),
            FieldType::Bls12381 => execute!(24, crate::syscalls::precompiles::fp381::fp2),
        }
        true
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn try_affine_256(
        &mut self,
        curve: curves::CurveType,
        p_ptr: u32,
        second: u32,
        add: bool,
    ) -> Result<bool, RunError> {
        use curves::CurveType::{Bn254, Secp256k1};
        if !matches!(curve, Bn254 | Secp256k1) {
            return Ok(false);
        }
        crate::memory::check_word_span(p_ptr, 16)?;
        if add {
            crate::memory::check_word_span(second, 16)?;
        }
        let read = |words: &[u32]| -> [u32; 16] { words.try_into().unwrap() };
        let p = self.memory.with_words(p_ptr, 16, read);
        let q = add.then(|| self.memory.with_words(second, 16, read));
        let Some(result) = crate::syscalls::precompiles::affine_256(curve, &p, q.as_ref()) else {
            return Ok(false);
        };
        if add {
            self.memory.touch_words(second, 16);
        }
        self.memory.touch_words(p_ptr, 16);
        self.memory.set_words(p_ptr, &result);
        self.record_words(&[&p, q.as_ref().map_or(&[], |point| point.as_slice()), &result]);
        Ok(true)
    }

    fn next_pc(&self) -> u32 {
        self.next_pc
    }
    fn record_words(&mut self, parts: &[&[u32]]) {
        if C::WITNESS {
            for words in parts {
                self.precompile_words.extend_from_slice(words);
            }
        }
    }

    fn mr(&mut self, address: u32) -> u32 {
        let value = self.memory.word(address);
        self.memory.touch(address);
        value
    }

    fn mr_slice(&mut self, address: u32, len: usize) -> Vec<u32> {
        let values = self.memory.with_words(address, len, <[u32]>::to_vec);
        self.memory.touch_words(address, len);
        values
    }

    fn mw(&mut self, address: u32, value: u32) {
        self.memory.touch(address);
        self.memory.set_word(address, value);
    }

    fn mw_slice(&mut self, address: u32, values: &[u32]) {
        self.memory.touch_words(address, values.len());
        self.memory.set_words(address, values);
    }

    fn read_word_untraced(&mut self, address: u32) -> u32 {
        self.memory.word(address)
    }
    fn read_words_untraced(&mut self, address: u32, len: usize) -> Vec<u32> {
        (0..len).map(|i| self.memory.word(address + 4 * i as u32)).collect()
    }
    fn register(&mut self, register: ArchitecturalRegister) -> u32 {
        self.value(register)
    }
    fn byte(&mut self, address: u32) -> u8 {
        (self.memory.word(address & !3) >> (8 * (address & 3))) as u8
    }
    fn set_next_pc(&mut self, next_pc: u32) {
        self.next_pc = next_pc;
    }
    fn set_exit_code(&mut self, exit_code: u32) {
        self.exit_code = exit_code;
        self.halted = true;
    }
    fn commit(&mut self, index: u32, word: u32) {
        self.commitments.committed_digest[index as usize] = word;
    }
    fn hint_len(&self) -> u32 {
        self.input.front().map_or(u32::MAX, |frame| frame.len() as u32)
    }
    fn read_hint(&mut self, address: u32, len: u32) -> Result<(), RunError> {
        crate::syscalls::validate_hint(self.input.front().map(Vec::len), address, len)?;
        self.memory.check_hint_destination(address, len)?;
        let frame = self.input.pop_front().expect("validated hint frame");
        self.memory.import_frame(address, &frame);
        self.import = Some(HintImportObservation { pointer: address, bytes: Arc::from(frame) });
        Ok(())
    }
    fn record_syscall(&mut self, _code: SyscallCode) {}
    fn prepare_guest_call(&mut self, next_pc: u32) {
        self.next_pc = next_pc;
        self.exit_code = 0;
    }
    fn exit_code(&self) -> u32 {
        self.exit_code
    }
    fn push_input_front(&mut self, frame: Vec<u8>) {
        self.hints.push(frame.len() as u64);
        self.input.push_front(frame);
    }
    fn append_public_output(&mut self, bytes: &[u8]) {
        self.public.extend_from_slice(bytes);
    }
    fn process_text_write(&mut self, descriptor: u32, text: &str) -> String {
        let mut ignored = RunReport::default();
        self.output.write(descriptor, text, self.steps, &mut ignored, |message| {
            tracing::debug!("{message}")
        })
    }
    fn reserve_host_write(&mut self, len: usize) -> Result<(), RunError> {
        self.host.reserve_write(len).map_err(|_| RunError::HostIoLimitExceeded)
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

impl<M: WindowMemory, H: HostServices<Error = io::Error>, C: CapturePolicy> ExecHook
    for WindowGuest<M, H, C>
{
    fn pc(&self) -> u32 {
        self.pc()
    }
    fn begin_step(&mut self, instruction: Inst) {
        self.old_destination = self.value(ArchitecturalRegister::X5);
        self.address = None;
        self.old_word = None;
        self.opcode = instruction.kind;
    }
    fn read_register(&mut self, reg: ArchitecturalRegister) -> u32 {
        self.value(reg)
    }
    fn peek_register(&mut self, register: ArchitecturalRegister) -> u32 {
        self.value(register)
    }
    fn write_register(&mut self, register: ArchitecturalRegister, value: u32) {
        if register != ArchitecturalRegister::X0 {
            self.registers.words[register as usize] = value;
        }
    }
    fn read_word(&mut self, address: u32) -> u32 {
        let value = self.memory.word(address);
        self.memory.touch(address);
        self.address = Some(address);
        self.old_word = Some(value);
        value
    }
    fn peek_word(&mut self, address: u32) -> u32 {
        if self.opcode == Opcode::SW {
            return 0;
        }
        let value = self.memory.word(address);
        self.old_word = Some(value);
        value
    }
    fn write_word(&mut self, address: u32, value: u32) {
        self.memory.touch(address);
        self.memory.set_word(address, value);
        self.address = Some(address);
    }
    fn execute_guest_call(
        &mut self,
        raw_code: u32,
        code: SyscallCode,
        first: u32,
        second: u32,
        next_pc: u32,
    ) -> Result<GuestCallResult, RunError> {
        execute_guest_call(self, raw_code, code, first, second, next_pc)
    }
    fn publish_step(&mut self, step: CompletedStep) {
        let call = step.guest_call.map(|call| {
            let u256_ptrs = if call.code == SyscallCode::U256XU2048_MUL {
                Some([
                    self.value(ArchitecturalRegister::X12),
                    self.value(ArchitecturalRegister::X13),
                ])
            } else {
                None
            };
            let words_len = u32::try_from(self.precompile_words.len() - self.precompile_start)
                .expect("precompile payload length");
            self.precompile_start = self.precompile_words.len();
            WindowCall {
                header: CallHeader {
                    guest_step: self.steps as u32 + 1,
                    code: call.code,
                    arg0: call.first_argument,
                    arg1: call.second_argument,
                    imm16: call.code.immediate(self.old_destination),
                    next_pc: call.next_pc,
                    returned: call.returned,
                    u256_ptrs,
                    words_len,
                },
                import: self.import.take(),
                hints: std::mem::take(&mut self.hints),
            }
        });
        self.sidecar = Some(WindowEdge {
            opcode: step.instruction.kind,
            destination_is_zero: step
                .destination
                .is_some_and(|register| register == ArchitecturalRegister::X0),
            address: self.address,
            old_word: self.old_word,
            call,
        });
    }
    fn set_pc(&mut self, pc: u32) {
        self.registers.pc = pc;
    }
}
