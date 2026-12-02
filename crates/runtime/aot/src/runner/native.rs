//! Native fixed-window capture. Syscall handlers and the short-block edge
//! share the engine's guest semantics, while the generated loop owns hot
//! arithmetic, memory accesses, and window budgeting.

use super::{boundary, close, record_edge, CompletedWindow, WindowWords, MEMORY_END};
use crate::{
    window::{self, ExecutorWindow, WindowCounts, WINDOW_STEPS},
    CompiledProgram, ExecutorExitCode,
};
use memfd::Memfd;
use rv32::{
    execution::{HostServices, RunOutcome, RunRequest},
    syscalls::SyscallCode,
    Image, RunError,
};
use rv32_vm::{CapturePolicy, WindowGuest, WindowMemory};
use std::{
    ffi::c_void,
    io,
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    ptr,
    sync::{Arc, Condvar, Mutex},
    time::Instant,
};

const MEMORY_BYTES: usize = 1 << 32;
const PROTECTION_BYTES: usize = 64 << 20;
const DIRTY_BLOCK_BYTES: usize = 8 << 10;
const DIRTY_BYTES: usize = MEMORY_BYTES / DIRTY_BLOCK_BYTES / 8;
const PROTECTION_MAPPING_BYTES: usize = PROTECTION_BYTES + DIRTY_BYTES;

pub(super) fn cache_dir() -> Result<PathBuf, String> {
    std::env::var_os("ZKDTVM_AOT_CACHE_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("XDG_CACHE_HOME")
                .filter(|v| !v.is_empty())
                .map(|base| PathBuf::from(base).join("zkdtvm-aot"))
        })
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|home| PathBuf::from(home).join(".cache/zkdtvm-aot"))
        })
        .ok_or_else(|| "set ZKDTVM_AOT_CACHE_DIR to a trusted AOT artifact directory".into())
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

    fn word(&self, address: u32) -> u32 {
        self.words(address, 1)[0]
    }

    fn set_word(&mut self, address: u32, value: u32) {
        self.words_mut(address, 1)[0] = value;
    }

    fn word_index(&self, address: u32, len: usize) -> usize {
        assert!(address.is_multiple_of(4));
        assert!(address <= MEMORY_END && len <= ((MEMORY_END - address) / 4) as usize);
        assert!((address as usize / 4) + len <= self.len / 4);
        address as usize / 4
    }

    fn words(&self, address: u32, len: usize) -> &[u32] {
        let index = self.word_index(address, len);
        unsafe { std::slice::from_raw_parts(self.as_ptr::<u32>().add(index), len) }
    }

    fn words_mut(&mut self, address: u32, len: usize) -> &mut [u32] {
        let index = self.word_index(address, len);
        unsafe { std::slice::from_raw_parts_mut(self.as_ptr::<u32>().add(index), len) }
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

    fn protect(&mut self, address: u32) {
        assert!(address < MEMORY_END && address.is_multiple_of(4));
        let word = address as usize / 4;
        self.bitmap_mut()[word / 64] |= 1 << (word % 64);
    }

    fn copy_word_bytes(&mut self, address: u32, bytes: &[u8]) {
        assert_eq!(bytes.len() % 4, 0);
        let index = self.word_index(address, bytes.len() / 4);
        unsafe {
            ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.as_ptr::<u8>().add(index * 4),
                bytes.len(),
            );
        }
    }

    fn zero_page(&mut self, first_word: usize, words: usize) {
        assert!(first_word + words <= self.len / 4);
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

pub(super) struct NativeProgram {
    image: Arc<Image>,
    program: CompiledProgram,
    protection: Memfd,
    initial_ram: Arc<[(usize, Vec<u32>)]>,
    ram_pool: Arc<(Mutex<RamPool>, Condvar)>,
    words_pool: Arc<Mutex<Vec<Vec<u32>>>>,
}

struct RamPool {
    ready: Option<LinearRam>,
    recycling: bool,
}

impl NativeProgram {
    /// Prepared RAM, shared protection, private protection, and imports.
    pub const RESIDENT_BYTES: usize =
        MEMORY_END as usize + 2 * PROTECTION_MAPPING_BYTES + PROTECTION_BYTES;

    pub fn prepare(
        image: Arc<Image>,
        identity: &[u8; 32],
        ordered_memory: &[(u32, u32)],
    ) -> Result<Self, String> {
        Self::prepare_in_cache(image, identity, ordered_memory, &cache_dir()?)
    }

    pub(super) fn prepare_in_cache(
        image: Arc<Image>,
        identity: &[u8; 32],
        ordered_memory: &[(u32, u32)],
        cache: &Path,
    ) -> Result<Self, String> {
        let path = crate::compile(&image, *identity, cache).map_err(|e| e.to_string())?;
        let program = CompiledProgram::open(&path).map_err(|e| e.to_string())?;
        let protection = memfd("zkdtvm-window-protection", PROTECTION_MAPPING_BYTES)?;
        let mut mapped = MmapRegion::new(&protection, PROTECTION_MAPPING_BYTES, libc::MAP_SHARED)
            .map_err(|err| format!("map static protection bitmap: {err}"))?;
        let page_bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        mapped.fault_in(PROTECTION_BYTES, page_bytes);
        let mut initial_ram: Vec<(usize, Vec<u32>)> = Vec::new();
        for &(address, value) in ordered_memory {
            mapped.protect(address);
            if value == 0 {
                continue;
            }
            let offset = address as usize >> 2;
            if let Some((_, words)) =
                initial_ram.last_mut().filter(|(start, words)| *start + words.len() == offset)
            {
                words.push(value);
            } else {
                initial_ram.push((offset, vec![value]));
            }
        }
        let mut ram = LinearRam::new(&initial_ram, &protection)?;
        ram.prepare_pages(page_bytes);
        let words = Vec::with_capacity(WINDOW_STEPS as usize);
        Ok(Self {
            image,
            program,
            protection,
            initial_ram: initial_ram.into(),
            ram_pool: Arc::new((
                Mutex::new(RamPool { ready: Some(ram), recycling: false }),
                Condvar::new(),
            )),
            words_pool: Arc::new(Mutex::new(vec![words])),
        })
    }

    fn recycle_ram(&self, mut memory: LinearRam) {
        let mut pool = self.ram_pool.0.lock().unwrap();
        if pool.ready.is_some() || pool.recycling {
            return;
        }
        pool.recycling = true;
        drop(pool);
        let pool = Arc::clone(&self.ram_pool);
        let initial = Arc::clone(&self.initial_ram);
        std::thread::spawn(move || {
            let reset = memory.reset(&initial);
            let mut state = pool.0.lock().unwrap();
            state.recycling = false;
            match reset {
                Ok(()) => state.ready = Some(memory),
                Err(error) => {
                    tracing::warn!("Discard cached guest RAM after reset failure: {error}")
                }
            }
            pool.1.notify_all();
        });
    }

    pub fn capture<C, H>(
        &self,
        request: RunRequest,
        host: H,
        mut publish: impl FnMut(CompletedWindow) -> Result<(), String>,
    ) -> Result<(RunOutcome, Instant), String>
    where
        C: CapturePolicy,
        H: HostServices<Error = io::Error>,
    {
        let (state, ready) = &*self.ram_pool;
        let pooled = ready.wait_while(state.lock().unwrap(), |p| p.recycling).unwrap().ready.take();
        let memory = match pooled {
            Some(memory) => memory,
            None => LinearRam::new(&self.initial_ram, &self.protection)?,
        };
        let mut guest = WindowGuest::<_, _, C>::new(memory, host, self.image.pc_start, request);
        let mut start = boundary(&guest);
        let mut words = WindowWords::borrow(&self.words_pool);
        let mut calls = Vec::new();
        let mut counts = WindowCounts::default();
        let mut native = ExecutorWindow::default();
        let mut microsteps = 0;
        while !guest.is_halted() {
            if boundary(&guest).step - start.step == WINDOW_STEPS {
                let window =
                    close(&mut guest, start, &mut words, &mut calls, &mut counts, &mut microsteps);
                start = window.end;
                publish(window)?;
            }
            let remaining = WINDOW_STEPS - (guest.steps() as u32 + 1 - start.step);
            let budget = guest.allowance(remaining).map_err(|e| e.to_string())?;
            native.pc = guest.pc();
            native.registers.copy_from_slice(guest.registers());
            native.memory_offset = guest.memory.words();
            native.protection = guest.memory.active_protection();
            native.bucket_counts = counts.ram.as_mut_ptr();
            native.alu_counts = counts.alu.as_mut_ptr();
            native.steps_left = budget;
            native.stop = 0;
            let cursor = unsafe { words.words.as_mut_ptr().add(words.len()) };
            native.old_words = cursor;
            let exit = unsafe { self.program.execute(&mut native) };
            if exit != ExecutorExitCode::SUCCESS {
                return Err(format!(
                    "AOT window {exit:?} at {:#x} ({:#x})",
                    native.pc, native.exit_message
                ));
            }
            let recorded = unsafe { native.old_words.offset_from(cursor) as usize };
            let len = words.len() + recorded;
            unsafe { words.words.set_len(len) };
            guest
                .apply_fast(native.pc, &native.registers, budget - native.steps_left)
                .map_err(|e| e.to_string())?;
            let slow = match native.stop {
                window::STOP_CALL => 1,
                window::STOP_SHORT_BLOCK => native.steps_left,
                _ => return Err("invalid AOT window stop".into()),
            };
            for _ in 0..slow {
                if let Some(edge) = guest.edge(&self.image).map_err(|e| e.to_string())? {
                    record_edge(edge, &mut words.words, &mut calls, &mut counts, &mut microsteps);
                }
                if guest.is_halted() {
                    break;
                }
            }
        }
        let halted_at = Instant::now();
        if boundary(&guest).step != start.step {
            publish(close(
                &mut guest,
                start,
                &mut words,
                &mut calls,
                &mut counts,
                &mut microsteps,
            ))?;
        }
        let (outcome, memory) = guest.finish();
        self.recycle_ram(memory);
        Ok((outcome, halted_at))
    }
}

fn memfd(name: &str, len: usize) -> Result<Memfd, String> {
    let fd = memfd::MemfdOptions::default().create(name).map_err(|e| e.to_string())?;
    fd.as_file().set_len(len as u64).map_err(|e| e.to_string())?;
    Ok(fd)
}

struct LinearRam {
    shared: MmapRegion,
    protection: MmapRegion,
    imports: Box<[u64]>,
}

// The mappings and descriptor move together. A capture has exclusive use of
// its instance, and generated code does not keep any of its pointers.
unsafe impl Send for LinearRam {}

impl LinearRam {
    fn new(initial_ram: &[(usize, Vec<u32>)], protection: &Memfd) -> Result<Self, String> {
        let fd = memfd("zkdtvm-window-ram", MEMORY_BYTES)?;
        let shared = MmapRegion::new(&fd, MEMORY_BYTES, libc::MAP_SHARED)
            .map_err(|err| format!("map guest RAM: {err}"))?;
        let protection = MmapRegion::new(protection, PROTECTION_MAPPING_BYTES, libc::MAP_PRIVATE)
            .map_err(|err| format!("map request protection bitmap: {err}"))?;
        let imports = vec![0; PROTECTION_BYTES / size_of::<u64>()].into_boxed_slice();
        let mut ram = Self { shared, protection, imports };
        ram.copy_initial_ram(initial_ram);
        Ok(ram)
    }

    fn copy_initial_ram(&mut self, initial_ram: &[(usize, Vec<u32>)]) {
        for (offset, words) in initial_ram {
            self.shared.words_mut((4 * offset) as u32, words.len()).copy_from_slice(words);
        }
    }

    fn prepare_pages(&mut self, page_bytes: usize) {
        // The kernel may ignore huge-page advice for shared memfd mappings.
        let _ = self.shared.advise(libc::MADV_HUGEPAGE);
        let _ = self.protection.advise(libc::MADV_HUGEPAGE);
        // Hint imports may land anywhere in guest RAM. Keep the whole supported
        // address range resident in the prepared mapping reused by capture.
        self.shared.fault_in(MEMORY_END as usize, page_bytes);
        self.protection.prefault_bitmap(page_bytes);
    }

    fn reset(&mut self, initial_ram: &[(usize, Vec<u32>)]) -> Result<(), String> {
        const BLOCK_WORDS: usize = DIRTY_BLOCK_BYTES / size_of::<u32>();
        const BLOCK_SLOTS: usize = BLOCK_WORDS / u64::BITS as usize;
        for (index, &dirty) in self.protection.dirty().iter().enumerate() {
            let mut pending = dirty;
            while pending != 0 {
                let block = index * 64 + pending.trailing_zeros() as usize;
                self.shared.zero_page(block * BLOCK_WORDS, BLOCK_WORDS);
                self.imports[block * BLOCK_SLOTS..(block + 1) * BLOCK_SLOTS].fill(0);
                pending &= pending - 1;
            }
        }
        // Restore both the initialized words and the empty dirty-block bitmap.
        self.protection
            .advise(libc::MADV_DONTNEED)
            .map_err(|error| format!("reset request protection: {error}"))?;
        self.copy_initial_ram(initial_ram);
        Ok(())
    }

    fn words(&self) -> *mut u32 {
        self.shared.as_ptr()
    }
    fn active_protection(&self) -> *mut u64 {
        self.protection.as_ptr()
    }
}

fn hint_word_masks(address: u32, len: usize) -> impl Iterator<Item = (usize, u64)> {
    let mut word = address as usize / 4;
    let end = word + len.div_ceil(4);
    std::iter::from_fn(move || {
        if word == end {
            return None;
        }
        let shift = word & 63;
        let count = (64 - shift).min(end - word);
        let mask = (u64::MAX >> (64 - count)) << shift;
        let slot = word / 64;
        word += count;
        Some((slot, mask))
    })
}

impl WindowMemory for LinearRam {
    fn word(&self, address: u32) -> u32 {
        if address >= MEMORY_END {
            return 0;
        }
        self.shared.word(address)
    }
    fn set_word(&mut self, address: u32, word: u32) {
        self.shared.set_word(address, word);
        self.protection.mark_dirty_words(address, 1);
    }
    fn touch(&mut self, address: u32) {
        self.protection.protect(address);
    }
    fn with_words<R>(&self, address: u32, len: usize, read: impl FnOnce(&[u32]) -> R) -> R {
        if len == 0 {
            return read(&[]);
        }
        if len <= (MEMORY_END.saturating_sub(address) / 4) as usize {
            read(self.shared.words(address, len))
        } else {
            let words = (0..len).map(|i| self.word(address + 4 * i as u32)).collect::<Vec<_>>();
            read(&words)
        }
    }
    fn set_words(&mut self, address: u32, values: &[u32]) {
        if values.is_empty() {
            return;
        }
        self.shared.words_mut(address, values.len()).copy_from_slice(values);
        self.protection.mark_dirty_words(address, values.len());
    }
    fn touch_words(&mut self, address: u32, mut len: usize) {
        assert!(len <= (MEMORY_END.saturating_sub(address) / 4) as usize);
        let bitmap = self.protection.bitmap_mut();
        let mut index = address as usize >> 2;
        while len != 0 {
            let shift = index & 63;
            let count = len.min(64 - shift);
            let mask = (u64::MAX >> (64 - count)) << shift;
            bitmap[index >> 6] |= mask;
            index += count;
            len -= count;
        }
    }
    fn check_hint_destination(&self, address: u32, len: u32) -> Result<(), RunError> {
        if len == 0 {
            return Ok(());
        }
        let initialized = self.protection.bitmap();
        for (slot, mask) in hint_word_masks(address, len as usize) {
            if (initialized[slot] | self.imports[slot]) & mask != 0 {
                return Err(RunError::InvalidSyscallUsage(u64::from(
                    SyscallCode::HINT_READ.syscall_id(),
                )));
            }
        }
        Ok(())
    }

    fn import_frame(&mut self, address: u32, frame: &[u8]) {
        if frame.is_empty() {
            return;
        }
        self.protection.mark_dirty_words(address, frame.len().div_ceil(4));
        for (slot, mask) in hint_word_masks(address, frame.len()) {
            self.imports[slot] |= mask;
        }
        let (words, tail) = frame.split_at(frame.len() & !3);
        self.shared.copy_word_bytes(address, words);
        if !tail.is_empty() {
            let mut last = [0; 4];
            last[..tail.len()].copy_from_slice(tail);
            self.shared.set_word(address + words.len() as u32, u32::from_le_bytes(last));
        }
    }
}
