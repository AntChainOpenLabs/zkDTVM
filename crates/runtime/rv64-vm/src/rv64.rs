//! Full-width guest service boundary for fixed windows.
use std::{
    collections::{BTreeMap, VecDeque},
    io,
};

use crate::{
    syscalls::{sponge, SyscallCode},
    RunError, RunReport,
};
use abi::blake2f::{compress_rounds, MAX_ROUNDS, MSG_WORDS, STATE_WORDS, TOTAL_WORDS};
use curves::weierstrass::secp256k1::recovery::{self, CapturedRecovery};
use rv64::{
    execution::{HostServices, RunOutcome, RunRequest, RunStatus},
    semantics::decoded::{commit_digest_word, halt_exit_code},
};

mod interpreter;
mod standard;
pub use interpreter::{run, run_with_host, PortableRam};
pub mod events;

pub trait Memory {
    fn read(&mut self, address: u64) -> Result<u64, RunError>;
    fn write(&mut self, address: u64, value: u64) -> Result<(), RunError>;
    fn import(&mut self, address: u64, bytes: &[u8]) -> Result<(), RunError>;
    fn read_slot(&mut self, address: u64) -> Result<[u64; 4], RunError> {
        Ok([
            self.read(address)?,
            self.read(address + 8)?,
            self.read(address + 16)?,
            self.read(address + 24)?,
        ])
    }
    fn write_slot(&mut self, address: u64, words: [u64; 4]) -> Result<(), RunError> {
        for (i, word) in words.into_iter().enumerate() {
            self.write(address + i as u64 * 8, word)?;
        }
        Ok(())
    }
}

/// A window owns its admission credit until the last replay reader releases it.
/// Standalone execution has no prover account.
#[derive(Default)]
pub struct CaptureStorage {
    bytes: usize,
    ensure: Option<Box<dyn FnMut(usize) -> Result<(), String> + Send + Sync>>,
}

impl CaptureStorage {
    pub fn new(ensure: impl FnMut(usize) -> Result<(), String> + Send + Sync + 'static) -> Self {
        Self { bytes: 0, ensure: Some(Box::new(ensure)) }
    }

    pub fn charge(&mut self, bytes: usize) -> Result<(), RunError> {
        let next = self.bytes.checked_add(bytes).ok_or(RunError::CaptureLimit)?;
        if let Some(ensure) = &mut self.ensure {
            ensure(next).map_err(|_| RunError::CaptureLimit)?;
        }
        self.bytes = next;
        Ok(())
    }

    fn reserve<T>(&mut self, v: &mut Vec<T>, extra: usize) -> Result<(), RunError> {
        let len = v.len().checked_add(extra).ok_or(RunError::CaptureLimit)?;
        if len > v.capacity() {
            let cap = len.max(4).checked_next_power_of_two().ok_or(RunError::CaptureLimit)?;
            self.charge(
                (cap - v.capacity()).checked_mul(size_of::<T>()).ok_or(RunError::CaptureLimit)?,
            )?;
            v.try_reserve_exact(cap - v.len()).map_err(|_| RunError::CaptureLimit)?;
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct Calls {
    pub storage: CaptureStorage,
    pub headers: Vec<Header>,
    pub cells: Vec<u64>,
    pub imports: Vec<Vec<u8>>,
    pub pushed_lengths: Vec<u64>,
    pub hint_lengths: Vec<u64>,
    pub oracle_ends: Vec<usize>,
    /// Consecutive fixed-width arithmetic results, in the AIR's u32 limb order.
    pub outputs: Vec<u32>,
    pub recoveries: Vec<CapturedRecovery>,
    pub extra: Vec<[u64; 2]>,
}

pub struct Header {
    pub step: u32,
    pub selector: u32,
    pub args: [u64; 2],
    pub end: usize,
}
const _: () = assert!(std::mem::size_of::<Header>() == 32);

/// The public buffer stays charged until the prover hands it to its caller.
#[derive(Debug)]
pub struct CapturedRun {
    pub outcome: RunOutcome,
    pub public_storage: CaptureStorage,
}

impl std::fmt::Debug for CaptureStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CaptureStorage").field("bytes", &self.bytes).finish_non_exhaustive()
    }
}

pub struct Services<H> {
    profile: Option<RunReport>,
    public_storage: CaptureStorage,
    host: H,
    input: VecDeque<Vec<u8>>,
    public: Vec<u8>,
    digest: [u32; 8],
    output: crate::io::TextOutput,
    sponges: BTreeMap<u64, (u32, [u64; 25])>,
    session_storage: CaptureStorage,
    sponge_bytes: usize,
    write_buffer: Vec<u8>,
    oracle_bytes: usize,
    oracle_peak: usize,
    oracle_frames: usize,
}

fn check(address: u64, size: usize) -> Result<(), RunError> {
    if size != 0
        && (address < 32 || address.checked_add(size as u64).is_none_or(|end| end > 1 << 48))
    {
        return Err(RunError::InvalidMemoryAccess64(crate::Opcode::ECALL, address));
    }
    Ok(())
}

// The replay stream carries whole RAM cells, including the bytes outside a partial span.
struct Access<'a, M: ?Sized, const CAPTURE: bool> {
    ram: &'a mut M,
    cells: &'a mut Vec<u64>,
    storage: &'a mut CaptureStorage,
}

impl<M: Memory + ?Sized, const CAPTURE: bool> Access<'_, M, CAPTURE> {
    fn numeric(
        &mut self,
        code: SyscallCode,
        immediate: u16,
        registers: &[u64; 32],
        outputs: &mut Vec<u32>,
        recoveries: &mut Vec<CapturedRecovery>,
    ) -> Result<(), RunError> {
        use abi::syscalls::{Aligned256, DivRemProjection, Shift256};
        use SyscallCode::*;
        let (dst, src) = (registers[10], registers[11]);
        let invalid = || RunError::InvalidSyscallUsage(code as u64);
        if let Some(op) = Aligned256::from_code(code as u32) {
            if dst == src || (op == Aligned256::IsZero && src != 0) {
                return Err(invalid());
            }
            let value = self.slot(dst)?;
            let other = if op == Aligned256::IsZero { [0; 8] } else { self.slot(src)? };
            if op == Aligned256::Swap {
                self.put_slot(src, &value)?;
            }
            return self.put_slot(dst, &op.destination(&value, &other));
        }
        if let Some(op) = Shift256::from_code(code as u32) {
            let value = self.slot(dst)?;
            let amount = if op.scalar() {
                Shift256::scalar_amount(src)
            } else {
                if dst == src {
                    return Err(invalid());
                }
                op.amount(0, &self.slot(src)?)
            };
            return self.put_slot(dst, &op.destination(&value, amount));
        }
        match code {
            REVERSE_COPY32 => {
                if immediate != 0 && dst & 31 != 0 {
                    return Err(invalid());
                }
                let mut bytes = [0; 32];
                self.read(src, &mut bytes[..32 - immediate as usize])?;
                bytes[..32 - immediate as usize].reverse();
                self.write(dst, &bytes)
            }
            STORE_U32_ZEXT256 => {
                let value = u32::try_from(src).map_err(|_| invalid())?;
                self.put_slot(dst, &abi::memory_precompile::zext256(value))
            }
            MEMCPY_STREAM_IMM | MEMSET_ZERO => {
                let mut bytes = [0; abi::memory_precompile::MEMORY_STREAM_BYTES as usize];
                let copy = code == MEMCPY_STREAM_IMM;
                let len = if copy { immediate as usize + 1 } else { src as usize };
                if len == 0 || len > bytes.len() {
                    return Err(invalid());
                }
                if copy {
                    self.read(src, &mut bytes[..len])?;
                }
                if copy {
                    self.write_span::<32>(dst, &bytes[..len])
                } else {
                    self.write(dst, &bytes[..len])
                }
            }
            UINT256_DIVREM => {
                let projection = DivRemProjection::decode(immediate);
                if dst == src
                    || (projection.is_none() && (dst & 63 != 0 || dst.checked_add(32) == Some(src)))
                {
                    return Err(invalid());
                }
                let first = self.slot(dst)?;
                let second = self.slot(src)?;
                let (x, y) = if projection.is_some_and(|p| !p.dst_is_dividend) {
                    (second, first)
                } else {
                    (first, second)
                };
                if y == [0; 8] {
                    return Err(invalid());
                }
                let (q, r) = curves::uint256::div_rem(&x, &y);
                if CAPTURE {
                    self.storage.reserve(outputs, q.len() + r.len())?;
                    outputs.extend(q);
                    outputs.extend(r);
                }
                self.put_slot(dst, if projection.is_some_and(|p| p.remainder) { &r } else { &q })?;
                if projection.is_none() {
                    self.put_slot(dst + 32, &r)?;
                }
                Ok(())
            }
            UINT256_ADDMOD => {
                if dst == src || src.checked_add(32) == Some(dst) {
                    return Err(invalid());
                }
                let modulus = self.slot(dst)?;
                if modulus[0] < 2 && modulus[1..] == [0; 7] {
                    return Err(invalid());
                }
                let y = self.slot(src)?;
                let x = self.slot(src + 32)?;
                let (q, r) = curves::uint256::add_div_rem(&x, &y, &modulus);
                if CAPTURE {
                    self.storage.reserve(outputs, q.len() + r.len())?;
                    outputs.extend(q);
                    outputs.extend(r);
                }
                self.put_slot(dst, &r)
            }
            SECP256K1_RECOVER => {
                use abi::k1_recover::{INPUT_BYTES, OUTPUT_BYTES};
                check(src, INPUT_BYTES)?;
                check(dst, OUTPUT_BYTES)?;
                if (src | dst) & 7 != 0
                    || (dst + OUTPUT_BYTES as u64 > src && src + INPUT_BYTES as u64 > dst)
                {
                    return Err(invalid());
                }
                let mut bytes = [0; INPUT_BYTES];
                // Keep one copy of the signature, together with the parity it was recovered with.
                if immediate > 1 {
                    return Err(invalid());
                }
                for (i, chunk) in bytes.chunks_exact_mut(8).enumerate() {
                    chunk.copy_from_slice(&self.ram.read(src + 8 * i as u64)?.to_le_bytes());
                }
                let odd = immediate != 0;
                let result = recovery::recover(&bytes, odd);
                self.write(dst, &result.output())?;
                if CAPTURE {
                    recoveries.push(CapturedRecovery { input: bytes, odd, result });
                }
                Ok(())
            }
            JUMPDEST_SCAN => {
                let bitmap = self.cell(src)?;
                let length = self.cell(src + 8)?;
                if (dst | bitmap) & 3 != 0
                    || length % 32 != 0
                    || !(1..=65535).contains(&(length / 32))
                {
                    return Err(invalid());
                }
                check(dst, length as usize)?;
                check(bitmap, length as usize / 8)?;
                let start = self.cells.len();
                for at in ((dst & !7)..dst + length).step_by(8) {
                    let value = self.ram.read(at)?;
                    self.save(value)?;
                }
                // The bitmap may overwrite its own code. Only read code from the snapshot.
                let mut skip = 0;
                let mut cell = 0;
                for i in 0..length / 32 {
                    let at = bitmap + 4 * i;
                    // The first subwrite needs the original even when the next
                    // subwrite replaces the other half. Replay derives the second.
                    if i == 0 || at & 7 == 0 {
                        cell = self.cell(at & !7)?;
                    }
                    let first_word = (dst & 4) as usize / 4 + i as usize * 8;
                    let words: [u32; 8] = std::array::from_fn(|j| {
                        let index = first_word + j;
                        (self.cells[start + index / 2] >> (32 * (index % 2))) as u32
                    });
                    let mask = abi::memory_precompile::jumpdest_bitmap(&words, &mut skip);
                    cell = rv64::semantics::store(crate::Opcode::SW, at, mask.into(), cell);
                    if at & 4 != 0 || i + 1 == length / 32 {
                        self.ram.write(at & !7, cell)?;
                    }
                }
                Ok(())
            }
            RLP_BRANCH_SCAN => {
                let wide = immediate == 1;
                if src % (if wide { 4 } else { 2 }) != 0 {
                    return Err(invalid());
                }
                let node = self.cell(dst)?;
                let span = self.cell(dst + 8)?;
                let (begin, end) = (span as u32, (span >> 32) as u32);
                let mut cached = None;
                let mut fault = None;
                let offsets = if wide || end <= u16::MAX as u32 {
                    abi::rlp_branch::scan(begin, end, |offset| {
                        let address = node.saturating_add(u64::from(offset));
                        let base = address & !7;
                        if !matches!(cached, Some((at,_)) if at == base) {
                            match self.cell(base) {
                                Ok(value) => cached = Some((base, value)),
                                Err(e) => {
                                    fault = Some(e);
                                    return 0;
                                }
                            }
                        }
                        (cached.unwrap().1 >> (8 * (address & 7))) as u8
                    })
                } else {
                    None
                };
                if let Some(error) = fault {
                    return Err(error);
                }
                if let Some(offsets) = offsets {
                    let mut bytes = [0; abi::rlp_branch::OFFSETS * 4];
                    let width = if wide { 4 } else { 2 };
                    for (chunk, word) in bytes.chunks_exact_mut(width).zip(offsets) {
                        chunk.copy_from_slice(&word.to_le_bytes()[..width]);
                    }
                    self.write(src, &bytes[..width * offsets.len()])?;
                }
                self.write(dst + 16, &u32::from(offsets.is_some()).to_le_bytes())
            }
            _ => self.standard(code, registers, outputs),
        }
    }

    fn cell(&mut self, address: u64) -> Result<u64, RunError> {
        let cell = self.ram.read(address)?;
        if CAPTURE {
            self.save(cell)?;
        }
        Ok(cell)
    }

    fn save(&mut self, cell: u64) -> Result<(), RunError> {
        self.storage.reserve(self.cells, 1)?;
        self.cells.push(cell);
        Ok(())
    }

    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), RunError> {
        check(address, output.len())?;
        let mut done = 0;
        while done < output.len() {
            let at = address + done as u64;
            let offset = (at & 7) as usize;
            let len = (output.len() - done).min(8 - offset);
            let word = self.cell(at & !7)?.to_le_bytes();
            output[done..done + len].copy_from_slice(&word[offset..offset + len]);
            done += len;
        }
        Ok(())
    }

    fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), RunError> {
        self.write_span::<0>(address, bytes)
    }

    /// A partial write consumes the original cell even if later sites in this
    /// call replace the rest of it. Replay can derive subsequent predecessors.
    fn write_span<const SITE: usize>(
        &mut self,
        address: u64,
        bytes: &[u8],
    ) -> Result<(), RunError> {
        const { assert!(SITE == 0 || SITE.is_power_of_two()) }
        check(address, bytes.len())?;
        let mut done = 0;
        while done < bytes.len() {
            let at = address + done as u64;
            let offset = (at & 7) as usize;
            let len = (bytes.len() - done).min(8 - offset);
            let partial = len < 8 || (SITE != 0 && (done & SITE.wrapping_sub(1)) + len > SITE);
            let mut word = if partial { self.cell(at & !7)?.to_le_bytes() } else { [0; 8] };
            word[offset..offset + len].copy_from_slice(&bytes[done..done + len]);
            self.ram.write(at & !7, u64::from_le_bytes(word))?;
            done += len;
        }
        Ok(())
    }

    fn slot(&mut self, address: u64) -> Result<[u32; 8], RunError> {
        if !address.is_multiple_of(32) {
            return Err(RunError::InvalidMemoryAccess64(crate::Opcode::ECALL, address));
        }
        let cells = self.ram.read_slot(address)?;
        if CAPTURE {
            self.storage.reserve(self.cells, cells.len())?;
            self.cells.extend_from_slice(&cells);
        }
        Ok(std::array::from_fn(|i| (cells[i / 2] >> (32 * (i % 2))) as u32))
    }

    fn put_slot(&mut self, address: u64, words: &[u32; 8]) -> Result<(), RunError> {
        if !address.is_multiple_of(32) {
            return Err(RunError::InvalidMemoryAccess64(crate::Opcode::ECALL, address));
        }
        self.ram.write_slot(
            address,
            std::array::from_fn(|i| u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32)),
        )
    }
}

impl<H: HostServices<Error = io::Error>> Services<H> {
    pub fn new(request: RunRequest, host: H) -> Self {
        Self::with_storage(request, host, CaptureStorage::default(), CaptureStorage::default())
    }

    pub fn with_storage(
        request: RunRequest,
        host: H,
        session_storage: CaptureStorage,
        public_storage: CaptureStorage,
    ) -> Self {
        Self {
            profile: None,
            public_storage,
            session_storage,
            sponge_bytes: 0,
            write_buffer: Vec::new(),
            oracle_bytes: 0,
            oracle_peak: 0,
            oracle_frames: 0,
            host,
            input: request.input.into(),
            public: Vec::new(),
            digest: [0; 8],
            output: Default::default(),
            sponges: Default::default(),
        }
    }

    fn flush_debug(&mut self) {
        crate::io::emit_text(&mut self.host, &self.output.take_tail());
    }

    pub fn finish(mut self, cycles: u64) -> CapturedRun {
        self.flush_debug();
        let outcome = RunOutcome {
            status: RunStatus { exit_code: 0 },
            cycles,
            public_output: self.public,
            committed_digest: self.digest,
        };
        CapturedRun { outcome, public_storage: self.public_storage }
    }

    pub fn execute(
        &mut self,
        step: u32,
        registers: &mut [u64; 32],
        ram: &mut (impl Memory + ?Sized),
        calls: &mut Calls,
    ) -> Result<bool, RunError> {
        self.dispatch::<true>(step, registers, ram, calls)
    }

    fn dispatch<const CAPTURE: bool>(
        &mut self,
        step: u32,
        registers: &mut [u64; 32],
        ram: &mut (impl Memory + ?Sized),
        calls: &mut Calls,
    ) -> Result<bool, RunError> {
        use SyscallCode::*;
        let raw = registers[5];
        let invalid = || RunError::InvalidSyscallUsage(raw);
        let selector = u32::try_from(raw).map_err(|_| invalid())?;
        let (code, immediate) =
            SyscallCode::decode(raw).ok_or(RunError::UnsupportedSyscall(selector))?;
        if let Some(profile) = self.profile.as_mut() {
            profile.syscall_counts[code] += 1;
        }
        let (a, b) = (registers[10], registers[11]);
        let storage = &mut calls.storage;
        if CAPTURE {
            storage.reserve(&mut calls.headers, 1)?;
            match code {
                HINT_LEN => storage.reserve(&mut calls.hint_lengths, 1)?,
                HINT_READ => storage.reserve(&mut calls.imports, 1)?,
                HINT_ORACLE => storage.reserve(&mut calls.oracle_ends, 1)?,
                SECP256K1_RECOVER => storage.reserve(&mut calls.recoveries, 1)?,
                U256XU2048_MUL => storage.reserve(&mut calls.extra, 1)?,
                _ => {}
            }
        }
        let mut mem = Access::<_, CAPTURE> { ram, cells: &mut calls.cells, storage };
        match code {
            HALT => {
                if !self.sponges.is_empty() {
                    return Err(invalid());
                }
                let exit = halt_exit_code(a).ok_or_else(invalid)?;
                if exit != 0 {
                    self.flush_debug();
                    return Err(RunError::HaltWithNonZeroExitCode(exit));
                }
            }
            COMMIT => {
                let (index, word) = commit_digest_word(a, b).ok_or_else(invalid)?;
                self.digest[index] = word;
            }
            HINT_LEN => {
                registers[5] = if let Some(frame) = self.input.front() {
                    if frame.len() as u64 > abi::consts::MAX_HINT_FRAME_BYTES {
                        return Err(invalid());
                    }
                    frame.len() as u64
                } else {
                    u64::MAX
                };
                if CAPTURE {
                    calls.hint_lengths.push(registers[5]);
                }
            }
            HINT_READ => {
                let frame = self.input.front().ok_or_else(invalid)?;
                if frame.len() as u64 != b {
                    return Err(invalid());
                }
                if CAPTURE {
                    mem.storage.charge(frame.capacity())?;
                }
                mem.ram.import(a, frame)?;
                if self.oracle_frames != 0 {
                    self.oracle_frames -= 1;
                    self.oracle_bytes -= frame.capacity() + size_of::<Vec<u8>>();
                }
                let frame = self.input.pop_front().unwrap();
                if CAPTURE {
                    calls.imports.push(frame);
                }
            }
            PUBLIC_WRITE | DEBUG_WRITE | HINT_ORACLE => {
                let oracle = if code == HINT_ORACLE {
                    Some(
                        abi::OracleId::unpack_arg0(a.try_into().map_err(|_| invalid())?)
                            .ok_or_else(invalid)?,
                    )
                } else {
                    None
                };
                let (pointer, len) = if let Some((_, length)) = oracle {
                    (b, usize::from(length))
                } else {
                    (a, usize::try_from(b).map_err(|_| invalid())?)
                };
                check(pointer, len)?;
                self.host.reserve_write(len).map_err(|_| RunError::HostIoLimitExceeded)?;
                let bytes = &mut self.write_buffer;
                bytes.clear();
                self.session_storage.reserve(bytes, len)?;
                bytes.resize(len, 0);
                mem.read(pointer, bytes)?;
                if let Some((id, _)) = oracle {
                    // The largest reply is a status byte and twelve 48-byte limbs.
                    // Reserve the live prefix before evaluating the closed oracle.
                    const REPLY: usize = 1 + 12 * 48 + 3 * size_of::<Vec<u8>>();
                    let peak =
                        self.oracle_bytes.checked_add(REPLY).ok_or(RunError::CaptureLimit)?;
                    self.session_storage.charge(peak.saturating_sub(self.oracle_peak))?;
                    self.oracle_peak = self.oracle_peak.max(peak);
                    let reply = curves::oracle::eval_oracle(id, bytes).map_err(RunError::Oracle)?;
                    for frame in reply.rev() {
                        self.oracle_bytes = self
                            .oracle_bytes
                            .checked_add(frame.capacity() + size_of::<Vec<u8>>())
                            .filter(|n| *n <= peak)
                            .ok_or(RunError::CaptureLimit)?;
                        self.oracle_frames += 1;
                        self.input.try_reserve_exact(1).map_err(|_| RunError::CaptureLimit)?;
                        if CAPTURE {
                            mem.storage.reserve(&mut calls.pushed_lengths, 1)?;
                            calls.pushed_lengths.push(frame.len() as u64);
                        }
                        self.input.push_front(frame);
                    }
                    if CAPTURE {
                        calls.oracle_ends.push(calls.pushed_lengths.len());
                    }
                } else if code == PUBLIC_WRITE {
                    self.public_storage.reserve(&mut self.public, len)?;
                    self.public.extend_from_slice(bytes);
                } else {
                    let text = std::str::from_utf8(bytes).map_err(|_| invalid())?;
                    let line = self.output.debug_write(
                        text,
                        u64::from(step - 1),
                        self.profile.as_mut(),
                        &mut self.session_storage,
                    )?;
                    crate::io::emit_text(&mut self.host, &line);
                }
            }
            KECCAK256_SHORT | KECCAK256_INIT | KECCAK256_MID | KECCAK256_FINAL => {
                let more = sponge::has_more(code);
                let len = if more { sponge::RATE } else { immediate as usize };
                if (!more && len >= sponge::RATE) || a & 3 != 0 {
                    return Err(invalid());
                }
                check(a, 32)?;
                let mut state = match (sponge::needs_previous(code), self.sponges.get(&a)) {
                    (false, None) => [0; 25],
                    (true, Some(&(previous, state))) if previous < step => {
                        let mut tag = [0; 4];
                        mem.read(a, &mut tag)?;
                        if u32::from_le_bytes(tag) != previous {
                            return Err(invalid());
                        }
                        if CAPTURE {
                            mem.storage.reserve(mem.cells, 1 + state.len())?;
                            mem.cells.push(u64::from(previous));
                            mem.cells.extend_from_slice(&state);
                        }
                        state
                    }
                    _ => return Err(invalid()),
                };
                let mut block = [0; sponge::RATE];
                mem.read(b, &mut block[..len])?;
                if !more {
                    block[len] = 1;
                    block[sponge::RATE - 1] |= 0x80;
                }
                for (lane, chunk) in state.iter_mut().zip(block.chunks_exact(8)) {
                    *lane ^= u64::from_le_bytes(chunk.try_into().unwrap());
                }
                let output = sponge::permute_state(state);
                if CAPTURE {
                    mem.storage.reserve(mem.cells, output.len())?;
                    mem.cells.extend_from_slice(&output);
                }
                if more {
                    if code == KECCAK256_INIT {
                        // Charge the peak number of live states, including tree
                        // slack. A later INIT can reuse a retired session's credit.
                        let bytes = (self.sponges.len() + 1)
                            .checked_mul(512)
                            .ok_or(RunError::CaptureLimit)?;
                        self.session_storage.charge(bytes.saturating_sub(self.sponge_bytes))?;
                        self.sponge_bytes = self.sponge_bytes.max(bytes);
                    }
                    self.sponges.insert(a, (step, output));
                    mem.write(a, &step.to_le_bytes())?;
                } else {
                    self.sponges.remove(&a);
                    let mut digest = [0; 32];
                    for (chunk, word) in digest.chunks_exact_mut(8).zip(output) {
                        chunk.copy_from_slice(&word.to_le_bytes());
                    }
                    mem.write_span::<4>(a, &digest)?;
                }
            }
            KECCAK_PERMUTE => {
                if b != 0 || a & 3 != 0 {
                    return Err(invalid());
                }
                let mut bytes = [0; 200];
                mem.read(a, &mut bytes)?;
                let lanes = std::array::from_fn(|i| {
                    u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap())
                });
                let output = sponge::permute_state(lanes);
                if CAPTURE {
                    mem.storage.reserve(mem.cells, output.len())?;
                    mem.cells.extend_from_slice(&output);
                }
                for (chunk, lane) in bytes.chunks_exact_mut(8).zip(output) {
                    chunk.copy_from_slice(&lane.to_le_bytes());
                }
                mem.write(a, &bytes)?;
            }
            BLAKE2B_ROUNDS => {
                let rounds = u32::try_from(b).map_err(|_| invalid())?;
                if a & 7 != 0 || !(1..=MAX_ROUNDS).contains(&rounds) {
                    return Err(invalid());
                }
                check(a, TOTAL_WORDS * size_of::<u64>())?;
                if CAPTURE {
                    mem.storage.reserve(mem.cells, TOTAL_WORDS + STATE_WORDS)?;
                }
                let mut state = [0u64; STATE_WORDS];
                let mut message = [0u64; MSG_WORDS];
                for (index, value) in state.iter_mut().chain(&mut message).enumerate() {
                    *value = mem.ram.read(a + 8 * index as u64)?;
                }
                if CAPTURE {
                    mem.cells.extend_from_slice(&state);
                    mem.cells.extend_from_slice(&message);
                }
                compress_rounds(&mut state, &message, rounds);
                if CAPTURE {
                    mem.cells.extend_from_slice(&state);
                }
                for (index, value) in state.into_iter().enumerate() {
                    mem.ram.write(a + 8 * index as u64, value)?;
                }
            }
            _ => {
                mem.numeric(code, immediate, registers, &mut calls.outputs, &mut calls.recoveries)?
            }
        }
        if CAPTURE {
            if code == U256XU2048_MUL {
                calls.extra.push([registers[12], registers[13]]);
            }
            calls.headers.push(Header { step, selector, args: [a, b], end: calls.cells.len() });
        }
        Ok(code == HALT)
    }
}
