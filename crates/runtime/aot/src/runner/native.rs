//! Native fixed-window capture. Syscall handlers and the short-block edge
//! share the engine's guest semantics, while the generated loop owns hot
//! arithmetic, memory accesses, and window budgeting.

use super::WindowWords;
use crate::{
    runner::rv64::{edge, Captured},
    window::{self, ExecutorWindow, WindowBoundary, WindowCounts, WINDOW_STEPS},
    CompiledProgram, ExecutorExitCode,
};
use memfd::Memfd;
use rv64::{semantics, syscalls::SyscallCode, Image, Opcode, RunError};
use rv64_vm::rv64::CaptureStorage;
use std::{
    collections::BTreeMap,
    ffi::c_void,
    io,
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    thread::{self, JoinHandle},
    time::Instant,
};

const MEMORY_BYTES: usize = 1 << 32;
const PROTECTION_BYTES: usize = 64 << 20;
const DIRTY_BLOCK_BYTES: usize = 8 << 10;
const DIRTY_BYTES: usize = MEMORY_BYTES / DIRTY_BLOCK_BYTES / 8;
const PROTECTION_MAPPING_BYTES: usize = PROTECTION_BYTES + DIRTY_BYTES;
pub(super) const RESIDENT_BYTES: usize =
    MEMORY_BYTES + 2 * PROTECTION_MAPPING_BYTES + PROTECTION_BYTES;

/// Resolve the trusted native cache once, before invoking the compiler.
pub fn cache_dir() -> Result<PathBuf, String> {
    select_cache(|key| std::env::var_os(key).map(PathBuf::from))
}

fn select_cache(get: impl Fn(&str) -> Option<PathBuf>) -> Result<PathBuf, String> {
    let path = get("ZKDTVM_AOT_CACHE_DIR")
        .or_else(|| get("XDG_CACHE_HOME").filter(|p| p.is_absolute()).map(|p| p.join("zkdtvm-aot")))
        .or_else(|| get("HOME").filter(|p| p.is_absolute()).map(|p| p.join(".cache/zkdtvm-aot")))
        .ok_or("set ZKDTVM_AOT_CACHE_DIR to a trusted AOT artifact directory")?;
    if !path.is_absolute() {
        return Err("ZKDTVM_AOT_CACHE_DIR must be an absolute path".into());
    }
    Ok(path)
}

struct MmapRegion {
    ptr: *mut c_void,
    len: usize,
}

impl MmapRegion {
    fn new(mem_fd: &Memfd, len: usize, flags: i32) -> io::Result<Self> {
        // The descriptor backs the whole region. The owner unmaps it on drop.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                flags | libc::MAP_NORESERVE,
                mem_fd.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { ptr, len })
    }

    // Raw addresses are borrowed by the generated executor only for its call.
    fn as_ptr<T>(&self) -> *mut T {
        self.ptr.cast()
    }

    fn bitmap(&self) -> &[u64] {
        assert_eq!(self.len, PROTECTION_MAPPING_BYTES);
        unsafe { std::slice::from_raw_parts(self.as_ptr(), PROTECTION_BYTES / size_of::<u64>()) }
    }

    fn bitmap_mut(&mut self) -> &mut [u64] {
        assert_eq!(self.len, PROTECTION_MAPPING_BYTES);
        unsafe {
            std::slice::from_raw_parts_mut(self.as_ptr(), PROTECTION_BYTES / size_of::<u64>())
        }
    }

    fn dirty_ptr(&self) -> *mut u64 {
        assert_eq!(self.len, PROTECTION_MAPPING_BYTES);
        unsafe { self.as_ptr::<u8>().add(PROTECTION_BYTES).cast() }
    }

    fn dirty(&self) -> &[u64] {
        unsafe { std::slice::from_raw_parts(self.dirty_ptr(), DIRTY_BYTES / size_of::<u64>()) }
    }

    fn mark_dirty_words(&mut self, address: u32, words: usize) {
        let first = address as usize / DIRTY_BLOCK_BYTES;
        let end = (address as usize + words * size_of::<u32>()).div_ceil(DIRTY_BLOCK_BYTES);
        let dirty = unsafe {
            std::slice::from_raw_parts_mut(self.dirty_ptr(), DIRTY_BYTES / size_of::<u64>())
        };
        for block in first..end {
            dirty[block / 64] |= 1 << (block % 64);
        }
    }

    fn zero_words(&mut self, first_word: usize, words: usize) {
        assert!(first_word + words <= self.len / size_of::<u32>());
        unsafe { self.as_ptr::<u32>().add(first_word).write_bytes(0, words) }
    }

    fn advise(&self, advice: i32) -> io::Result<()> {
        if unsafe { libc::madvise(self.ptr, self.len, advice) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    fn fault_in(&mut self, bytes: usize, page: usize) {
        assert!(bytes <= self.len && page.is_multiple_of(size_of::<u32>()));
        for offset in (0..bytes).step_by(page) {
            unsafe {
                let word = self.as_ptr::<u32>().add(offset / size_of::<u32>());
                word.write_volatile(word.read_volatile());
            }
        }
    }

    fn prefault_bitmap(&self, page: usize) {
        assert_eq!(self.len, PROTECTION_MAPPING_BYTES);
        for offset in (0..self.len).step_by(page) {
            unsafe { self.as_ptr::<u8>().add(offset).read_volatile() };
        }
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr, self.len);
        }
    }
}

fn memfd(name: &str, len: usize) -> Result<Memfd, String> {
    let fd = memfd::MemfdOptions::default().create(name).map_err(|e| e.to_string())?;
    fd.as_file().set_len(len as u64).map_err(|e| e.to_string())?;
    Ok(fd)
}

pub struct Ram {
    low: MmapRegion,
    protection: MmapRegion,
    // Presence distinguishes touched zeroes from uninitialized cells.
    high: BTreeMap<u64, u64>,
    // Release capture credit after the mappings and sparse cells.
    storage: CaptureStorage,
}

// Mappings move with their owner and are mutably borrowed during execution.
unsafe impl Send for Ram {}

struct Initial {
    runs: Vec<(usize, Vec<u64>)>,
    high: BTreeMap<u64, u64>,
    bitmap: Memfd,
}

impl Initial {
    fn new(memory: &[(u64, u64)]) -> Result<Self, String> {
        let bitmap = memfd("zkdtvm-window-protection", PROTECTION_MAPPING_BYTES)?;
        let mut mapped = MmapRegion::new(&bitmap, PROTECTION_MAPPING_BYTES, libc::MAP_SHARED)
            .map_err(|e| e.to_string())?;
        let mut runs: Vec<(usize, Vec<u64>)> = Vec::new();
        let mut high = BTreeMap::new();
        let mut previous = 0;
        for &(address, value) in memory {
            if address <= previous || semantics::cell_address(Opcode::LD, address).is_err() {
                return Err("invalid ordered RV64 image".into());
            }
            previous = address;
            if address >= MEMORY_BYTES as u64 {
                high.insert(address, value);
                continue;
            }
            let index = address as usize / 8;
            mapped.bitmap_mut()[index / 64] |= 1 << (index % 64);
            if value == 0 {
                continue;
            }
            if let Some((_, words)) =
                runs.last_mut().filter(|(base, run)| *base + run.len() == index)
            {
                words.push(value);
            } else {
                runs.push((index, vec![value]));
            }
        }
        Ok(Self { runs, high, bitmap })
    }
}

impl Ram {
    fn new(initial: &Initial) -> Result<Self, String> {
        let fd = memfd("zkdtvm-window-ram", MEMORY_BYTES)?;
        let low =
            MmapRegion::new(&fd, MEMORY_BYTES, libc::MAP_SHARED).map_err(|e| e.to_string())?;
        let protection =
            MmapRegion::new(&initial.bitmap, PROTECTION_MAPPING_BYTES, libc::MAP_PRIVATE)
                .map_err(|e| e.to_string())?;
        let mut memory =
            Self { low, protection, storage: CaptureStorage::default(), high: BTreeMap::new() };
        let _ = memory.low.advise(libc::MADV_HUGEPAGE);
        let _ = memory.protection.advise(libc::MADV_HUGEPAGE);
        memory.restore(initial);
        Ok(memory)
    }

    fn restore(&mut self, initial: &Initial) {
        for (start, words) in &initial.runs {
            // Each run was admitted in the low mapping by Initial::new.
            unsafe {
                self.low
                    .as_ptr::<u64>()
                    .add(*start)
                    .copy_from_nonoverlapping(words.as_ptr(), words.len());
            }
        }
        self.high.clone_from(&initial.high);
    }

    fn reset(&mut self, initial: &Initial) -> Result<(), String> {
        const BLOCK_WORDS: usize = DIRTY_BLOCK_BYTES / size_of::<u32>();
        for (index, &dirty) in self.protection.dirty().iter().enumerate() {
            let mut pending = dirty;
            while pending != 0 {
                let block = index * 64 + pending.trailing_zeros() as usize;
                self.low.zero_words(block * BLOCK_WORDS, BLOCK_WORDS);
                pending &= pending - 1;
            }
        }
        self.protection.advise(libc::MADV_DONTNEED).map_err(|e| e.to_string())?;
        self.restore(initial);
        self.storage = CaptureStorage::default();
        Ok(())
    }

    #[inline]
    fn touch(&mut self, address: u64) {
        let index = address as usize / 8;
        self.protection.bitmap_mut()[index / 64] |= 1 << (index % 64);
    }

    #[inline]
    fn high_cell(&mut self, address: u64) -> Result<&mut u64, RunError> {
        use std::collections::btree_map::Entry;
        match self.high.entry(address) {
            Entry::Occupied(cell) => Ok(cell.into_mut()),
            Entry::Vacant(cell) => {
                self.storage.charge(64)?;
                Ok(cell.insert(0))
            }
        }
    }

    #[inline]
    pub fn read(&mut self, address: u64) -> Result<u64, RunError> {
        semantics::cell_address(Opcode::LD, address)?;
        if address >= MEMORY_BYTES as u64 {
            return Ok(*self.high_cell(address)?);
        }
        self.touch(address);
        Ok(unsafe { self.low.as_ptr::<u64>().add(address as usize / 8).read() })
    }

    #[inline]
    pub fn write(&mut self, address: u64, value: u64) -> Result<(), RunError> {
        semantics::cell_address(Opcode::SD, address)?;
        if address >= MEMORY_BYTES as u64 {
            *self.high_cell(address)? = value;
        } else {
            self.touch(address);
            self.protection.mark_dirty_words(address as u32, 2);
            unsafe { self.low.as_ptr::<u64>().add(address as usize / 8).write(value) }
        }
        Ok(())
    }

    pub fn import(&mut self, address: u64, bytes: &[u8]) -> Result<(), RunError> {
        let invalid = || RunError::InvalidSyscallUsage(abi::syscalls::HINT_READ.into());
        if address & 3 != 0 || bytes.len() as u64 > abi::consts::MAX_HINT_FRAME_BYTES {
            return Err(invalid());
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let end =
            address.checked_add(bytes.len().next_multiple_of(8) as u64).ok_or_else(invalid)?;
        if address & 7 != 0 || address < 32 || end > 1 << 48 {
            return Err(invalid());
        }
        let split = end.min(MEMORY_BYTES as u64).max(address);
        let low_bytes = (split - address) as usize;
        let first = address as usize / 8;
        let limit = first + low_bytes / 8;
        let masks = || {
            (first / 64..limit.div_ceil(64)).map(|slot| {
                let lo = first.saturating_sub(slot * 64);
                let hi = (limit - slot * 64).min(64);
                (slot, (u64::MAX << lo) & (u64::MAX >> (64 - hi)))
            })
        };
        if (low_bytes != 0
            && masks().any(|(slot, mask)| self.protection.bitmap()[slot] & mask != 0))
            || self.high.range(split..end).next().is_some()
        {
            return Err(invalid());
        }
        let high_cells = ((end - split) / 8) as usize;
        self.storage.charge(high_cells.checked_mul(64).ok_or(RunError::CaptureLimit)?)?;
        if low_bytes != 0 {
            for (slot, mask) in masks() {
                self.protection.bitmap_mut()[slot] |= mask;
            }
            self.protection.mark_dirty_words(address as u32, low_bytes / 4);
            let count = low_bytes.min(bytes.len());
            unsafe {
                let dst = self.low.as_ptr::<u8>().add(address as usize);
                dst.copy_from_nonoverlapping(bytes.as_ptr(), count);
                dst.add(count).write_bytes(0, low_bytes - count);
            }
        }
        for (i, chunk) in bytes[low_bytes.min(bytes.len())..].chunks(8).enumerate() {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.high.insert(split + 8 * i as u64, u64::from_le_bytes(word));
        }
        Ok(())
    }
}

impl rv64_vm::rv64::Memory for Ram {
    fn read(&mut self, address: u64) -> Result<u64, RunError> {
        self.read(address)
    }

    fn write(&mut self, address: u64, value: u64) -> Result<(), RunError> {
        self.write(address, value)
    }

    fn import(&mut self, address: u64, bytes: &[u8]) -> Result<(), RunError> {
        self.import(address, bytes)
    }

    #[inline]
    fn read_slot(&mut self, address: u64) -> Result<[u64; 4], RunError> {
        if address & 31 != 0 || !(32..1 << 48).contains(&address) {
            return Err(RunError::InvalidMemoryAccess64(Opcode::ECALL, address));
        }
        if address >= MEMORY_BYTES as u64 {
            let mut words = [0; 4];
            for (i, word) in words.iter_mut().enumerate() {
                *word = self.read(address + i as u64 * 8)?;
            }
            return Ok(words);
        }
        let index = address as usize / 8;
        self.protection.bitmap_mut()[index / 64] |= 15 << (index % 64);
        // A 32-byte aligned slot fits in one bitmap word and one mapping.
        Ok(unsafe { self.low.as_ptr::<[u64; 4]>().add(index / 4).read() })
    }

    #[inline]
    fn write_slot(&mut self, address: u64, words: [u64; 4]) -> Result<(), RunError> {
        if address & 31 != 0 || !(32..1 << 48).contains(&address) {
            return Err(RunError::InvalidMemoryAccess64(Opcode::ECALL, address));
        }
        if address >= MEMORY_BYTES as u64 {
            for (i, word) in words.into_iter().enumerate() {
                self.write(address + i as u64 * 8, word)?;
            }
        } else {
            let index = address as usize / 8;
            self.protection.bitmap_mut()[index / 64] |= 15 << (index % 64);
            self.protection.mark_dirty_words(address as u32, 8);
            unsafe { self.low.as_ptr::<[u64; 4]>().add(index / 4).write(words) }
        }
        Ok(())
    }
}

enum Resident {
    Ready(Ram),
    Resetting(JoinHandle<Option<Ram>>),
}

pub struct Program {
    image: Arc<Image>,
    program: CompiledProgram,
    initial: Arc<Initial>,
    resident: Mutex<Option<Resident>>,
    words_pool: Arc<Mutex<Vec<Vec<u64>>>>,
}

impl Drop for Program {
    fn drop(&mut self) {
        let slot = self.resident.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some(Resident::Resetting(task)) = slot.take() {
            // A caller's CaptureStorage can drop the last Program during reset.
            if task.thread().id() != thread::current().id() {
                let _ = task.join();
            }
        }
    }
}

impl Program {
    pub fn image(&self) -> &Image {
        &self.image
    }

    pub fn prepare(
        image: Arc<Image>,
        identity: [u8; 32],
        memory: &[(u64, u64)],
        cache: &Path,
    ) -> Result<Self, String> {
        let path = crate::compile(&image, identity, cache).map_err(|e| e.to_string())?;
        let program = CompiledProgram::open(&path).map_err(|e| e.to_string())?;
        let initial = Arc::new(Initial::new(memory)?);
        let mut ram = Ram::new(&initial)?;
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        // Prefault through the default heap limit. Higher pages fault on demand.
        ram.low.fault_in(abi::consts::GUEST_MEMORY_LIMIT + size_of::<u32>(), page);
        ram.protection.prefault_bitmap(page);
        Ok(Self {
            image,
            program,
            initial,
            resident: Mutex::new(Some(Resident::Ready(ram))),
            words_pool: Arc::new(Mutex::new(vec![Vec::with_capacity(WINDOW_STEPS as usize)])),
        })
    }

    pub fn capture<C>(
        &self,
        max_cycles: Option<u64>,
        mut storage: CaptureStorage,
        mut begin: impl FnMut() -> Result<C, String>,
        mut call: impl FnMut(u32, &mut [u64; 32], &mut Ram, &mut C) -> Result<bool, String>,
        mut publish: impl FnMut(Captured<C>) -> Result<(), String>,
    ) -> Result<(u64, Instant), String> {
        // The prepared lease covers one mapping, including asynchronous reset.
        // Overlapping captures own separate credit and never enter the pool.
        let mut resident = self.resident.try_lock().ok();
        let mut memory = if let Some(slot) = resident.as_deref_mut() {
            let cached = match slot.take() {
                Some(Resident::Ready(memory)) => Some(memory),
                Some(Resident::Resetting(task)) => task.join().ok().flatten(),
                None => None,
            };
            match cached {
                Some(memory) => memory,
                None => Ram::new(&self.initial)?,
            }
        } else {
            let sparse_bytes =
                self.initial.high.len().checked_mul(64).ok_or("RV64 sparse RAM size overflow")?;
            storage.charge(sparse_bytes).map_err(|e| e.to_string())?;
            storage.charge(MEMORY_BYTES + PROTECTION_MAPPING_BYTES).map_err(|e| e.to_string())?;
            Ram::new(&self.initial)?
        };
        memory.storage = storage;
        let mut state = ExecutorWindow {
            pc: u64::from(self.image.pc_start),
            memory_offset: memory.low.as_ptr(),
            protection: memory.protection.as_ptr(),
            ..Default::default()
        };
        let mut step = 1u32;
        let mut halted_at = None;
        while halted_at.is_none() {
            let start = WindowBoundary { pc: state.pc, step, registers: state.registers };
            let mut calls = begin()?;
            let mut words = WindowWords::borrow(&self.words_pool, WINDOW_STEPS);
            let mut counts = WindowCounts::default();
            state.bucket_counts = counts.ram.as_mut_ptr();
            state.alu_counts = counts.alu.as_mut_ptr();
            while step - start.step < WINDOW_STEPS {
                let left = WINDOW_STEPS - (step - start.step);
                let limit = max_cycles.unwrap_or(u64::MAX).saturating_sub(u64::from(step - 1));
                if limit == 0 {
                    return Err(RunError::ExceededCycleLimit(max_cycles.unwrap()).to_string());
                }
                let budget = (u32::MAX - step).min(left).min(limit.min(u32::MAX as u64) as u32);
                if budget == 0 {
                    return Err(RunError::ExecutionTimeExhausted.to_string());
                }
                state.steps_left = budget;
                state.stop = 0;
                let cursor = words.words.as_mut_ptr().wrapping_add(words.len());
                state.old_words = cursor;
                // Each instruction saves at most one cell. The buffer covers the full window.
                let exit = unsafe { self.program.execute(&mut state) };
                if exit != ExecutorExitCode::SUCCESS {
                    return Err(format!("AOT RV64 {exit:?} at {:#x}", state.pc));
                }
                let used = budget.checked_sub(state.steps_left).ok_or("invalid AOT step count")?;
                let bytes = state
                    .old_words
                    .addr()
                    .checked_sub(cursor.addr())
                    .ok_or("invalid AOT old-word cursor")?;
                let recorded = bytes / size_of::<u64>();
                if !bytes.is_multiple_of(size_of::<u64>()) || recorded > used as usize {
                    return Err("invalid AOT old-word count".into());
                }
                // The trusted executor initializes exactly the returned prefix.
                let len = words.len() + recorded;
                unsafe {
                    words.words.set_len(len);
                }
                step += used;
                let interpreted_steps = match state.stop {
                    window::STOP_CALL | window::STOP_HIGH_ADDRESS if state.steps_left > 0 => 1,
                    window::STOP_SHORT_BLOCK => state.steps_left,
                    _ => return Err("invalid AOT RV64 window stop".into()),
                };
                for _ in 0..interpreted_steps {
                    if state.pc & 3 != 0 {
                        return Err("unaligned RV64 instruction".into());
                    }
                    let offset = state
                        .pc
                        .checked_sub(u64::from(self.image.pc_base))
                        .ok_or("PC below ROM")?;
                    let inst = self
                        .image
                        .instructions
                        .get(usize::try_from(offset / 4).map_err(|_| "PC above ROM")?)
                        .ok_or("PC above ROM")?;
                    if inst.kind == Opcode::ECALL {
                        let selector = state.registers[5];
                        let halt = call(step, &mut state.registers, &mut memory, &mut calls)?;
                        if selector == SyscallCode::U256XU2048_MUL as u64 {
                            counts.cpu_rows += 1;
                        }
                        step += 1;
                        if halt {
                            state.pc = 0;
                            halted_at = Some(Instant::now());
                            break;
                        }
                        state.pc += 4;
                    } else {
                        edge(*inst, &mut state, &mut memory, &mut counts, &mut words.words)
                            .map_err(|e| e.to_string())?;
                        step += 1;
                    }
                }
                if halted_at.is_some() {
                    break;
                }
            }
            counts.cpu_rows += step - start.step;
            let end = WindowBoundary { pc: state.pc, step, registers: state.registers };
            publish(Captured { start, end, counts, old_words: words, calls })?;
        }
        if let Some(mut slot) = resident {
            let initial = Arc::clone(&self.initial);
            match thread::Builder::new().spawn(move || match memory.reset(&initial) {
                Ok(()) => Some(memory),
                Err(e) => {
                    tracing::warn!("discard RV64 mapping after reset failure: {e}");
                    None
                }
            }) {
                Ok(task) => *slot = Some(Resident::Resetting(task)),
                Err(e) => tracing::warn!("discard RV64 mapping after reset thread failure: {e}"),
            }
        }
        Ok((u64::from(step - 1), halted_at.unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rv64::execution::RunRequest;
    use rv64_vm::{
        rv64::{Calls, Memory, Services},
        ExecutionConfig,
    };

    #[test]
    fn trusted_cache_selection() {
        assert!(select_cache(|_| None).is_err());
        for value in ["", "relative"] {
            assert!(select_cache(|_| Some(value.into())).is_err());
        }
        let cache = select_cache(|k| (k == "HOME").then(|| "/home/guest".into())).unwrap();
        assert_eq!(cache, Path::new("/home/guest/.cache/zkdtvm-aot"));
        assert_eq!(select_cache(|_| Some("/trusted".into())).unwrap(), Path::new("/trusted"));
    }

    #[test]
    fn imports_agree_across_the_native_mapping_boundary() {
        let initial = Initial::new(&[]).unwrap();
        let mut native = Ram::new(&initial).unwrap();
        let mut portable = rv64_vm::rv64::PortableRam::default();
        let last = (1u64 << 48) - 8;
        for ram in [&mut native as &mut dyn Memory, &mut portable] {
            ram.import(4, &[]).unwrap();
            assert!(ram.import(36, &[1]).is_err());
            assert!(ram.import(u64::MAX - 7, &[1]).is_err());
            assert!(ram.import(last, &[1; 9]).is_err());
            ram.import(last, &[1; 8]).unwrap();
            let start = MEMORY_BYTES as u64 - 8;
            ram.import(start, &[2; 9]).unwrap();
            assert_eq!(ram.read(start), Ok(u64::from_le_bytes([2; 8])));
            assert_eq!(ram.read(start + 8), Ok(2));
            assert!(ram.import(start + 8, &[1]).is_err());
            for (i, len) in [1, 4, 7, 8].into_iter().enumerate() {
                let addr = 32 + 8 * i as u64;
                ram.import(addr, &[0xff; 8][..len]).unwrap();
                assert_eq!(ram.read(addr), Ok(u64::MAX >> (8 * (8 - len))));
            }
        }
    }

    #[test]
    fn capture_uses_one_signature_and_contiguous_division_outputs() {
        let mut services = Services::new(RunRequest::default(), ExecutionConfig::default());
        let mut calls = Calls::default();
        let mut regs = [0; 32];
        let initial = Initial::new(&[(128, u64::MAX), (256, 29), (320, 7)]).unwrap();
        let mut memory = Ram::new(&initial).unwrap();
        regs[5] = SyscallCode::SECP256K1_RECOVER as u64 | (1 << 16);
        regs[10] = 64;
        regs[11] = 512;
        services.execute(1, &mut regs, &mut memory, &mut calls).unwrap();
        assert_eq!(calls.cells, [u64::MAX]);
        assert!(calls.recoveries[0].odd);
        assert_eq!(calls.recoveries[0].input, [0; 96]);
        assert_eq!(memory.read(128).unwrap(), 0xffff_ffff_0000_0000);
        regs[5] = SyscallCode::UINT256_DIVREM as u64;
        regs[10] = 256;
        regs[11] = 320;
        services.execute(2, &mut regs, &mut memory, &mut calls).unwrap();
        assert_eq!(calls.outputs.len(), 16);
        assert_eq!((calls.outputs[0], calls.outputs[8]), (4, 1));
        assert_eq!((memory.read(256).unwrap(), memory.read(288).unwrap()), (4, 1));
    }

    #[test]
    fn sha_extension_retains_schedule_predecessors() {
        let mut services = Services::new(RunRequest::default(), ExecutionConfig::default());
        let mut calls = Calls::default();
        let mut regs = [0; 32];
        let initial = Initial::new(&[]).unwrap();
        let mut memory = Ram::new(&initial).unwrap();
        regs[5] = SyscallCode::UINT256_MUL_LO as u64;
        regs[10] = 64;
        regs[11] = 96;
        services.execute(1, &mut regs, &mut memory, &mut calls).unwrap();
        assert!(calls.outputs.is_empty());
        for (step, a) in [(2, 64u64), (3, 68)] {
            regs[5] = SyscallCode::SHA_EXTEND as u64;
            regs[10] = a;
            regs[11] = 0;
            let mut before = Vec::new();
            for address in (64..a + 256).step_by(8) {
                let value = address * 0x100000001;
                memory.write(address, value).unwrap();
                if address >= 128 {
                    before.push(value);
                }
            }
            let start = calls.cells.len() + 8 + usize::from(a & 4 != 0);
            services.execute(step, &mut regs, &mut memory, &mut calls).unwrap();
            assert_eq!(&calls.cells[start..], before);
            assert_eq!(calls.outputs.len(), (step as usize - 1) * 48);
            for (i, value) in calls.outputs.iter().rev().take(48).rev().enumerate() {
                let at = a + 64 + 4 * i as u64;
                assert_eq!(
                    memory.read(at & !7).unwrap() >> ((at & 4) * 8) << 32 >> 32,
                    u64::from(*value)
                );
            }
        }
    }

    #[test]
    fn scalar_shift_saturates_before_narrowing() {
        let initial = Initial::new(&[]).unwrap();
        let mut memory = Ram::new(&initial).unwrap();
        let mut services = Services::new(RunRequest::default(), ExecutionConfig::default());
        let mut calls = Calls::default();
        for code in [SyscallCode::UINT256_SHL_IMM, SyscallCode::UINT256_SHR_IMM] {
            for amount in [255, 256, 1u64 << 32, u64::MAX] {
                let mut regs = [0; 32];
                regs[5] = code as u64;
                regs[10] = 32;
                regs[11] = amount;
                memory.write_slot(32, [u64::MAX; 4]).unwrap();
                services
                    .execute(calls.headers.len() as u32 + 1, &mut regs, &mut memory, &mut calls)
                    .unwrap();
                let expected = match (amount, code) {
                    (255, SyscallCode::UINT256_SHL_IMM) => [0, 0, 0, 1 << 63],
                    (255, _) => [1, 0, 0, 0],
                    _ => [0; 4],
                };
                assert_eq!(memory.read_slot(32).unwrap(), expected);
            }
        }
    }

    #[test]
    fn subwrite_predecessors_include_interior_cells() {
        let initial = Initial::new(&[
            (32, 1),
            (64, 2),
            (96, 3),
            (128, 4),
            (136, 5),
            (144, 6),
            (152, 7),
            (256, 8),
        ])
        .unwrap();
        let mut memory = Ram::new(&initial).unwrap();
        let mut services = Services::new(RunRequest::default(), ExecutionConfig::default());
        let mut regs = [0; 32];
        regs[5] = SyscallCode::MEMCPY_STREAM_IMM as u64 | (63 << 16);
        regs[10] = 36;
        regs[11] = 256;
        let mut calls = Calls::default();
        services.execute(1, &mut regs, &mut memory, &mut calls).unwrap();
        assert_eq!(&calls.cells[8..], &[1, 2, 3]);
        assert_eq!(memory.read(32).unwrap(), (8 << 32) | 1);
        regs[5] = SyscallCode::KECCAK256_SHORT as u64;
        regs[10] = 128;
        regs[11] = 0;
        services.execute(2, &mut regs, &mut memory, &mut calls).unwrap();
        assert_eq!(&calls.cells[calls.cells.len() - 4..], &[4, 5, 6, 7]);
        assert_eq!(memory.read(128).unwrap(), 0x3c23_f786_0146_d2c5);
    }

    #[test]
    fn jumpdest_reads_original_code_and_saves_bitmap_predecessors() {
        for bitmap in [128, 132, 256, (1u64 << 32) + 128] {
            let initial = Initial::new(&[
                (32, bitmap),
                (40, 64),
                (128, 0x5b),
                (160, 0x5b00),
                (256, u64::MAX),
            ])
            .unwrap();
            let mut memory = Ram::new(&initial).unwrap();
            let before = memory.read(bitmap & !7).unwrap();
            let mut services = Services::new(RunRequest::default(), ExecutionConfig::default());
            let mut regs = [0; 32];
            regs[5] = SyscallCode::JUMPDEST_SCAN as u64;
            regs[10] = 128;
            regs[11] = 32;
            let mut calls = Calls::default();
            services.execute(1, &mut regs, &mut memory, &mut calls).unwrap();
            assert_eq!(calls.cells[10], before);
            assert_eq!(calls.cells.len(), if bitmap & 4 == 0 { 11 } else { 12 });
            for (offset, expected) in [(0, 1), (4, 2)] {
                let at = bitmap + offset;
                let cell = memory.read(at & !7).unwrap();
                assert_eq!(semantics::load(Opcode::LWU, at, cell), expected);
            }
        }
    }
}
