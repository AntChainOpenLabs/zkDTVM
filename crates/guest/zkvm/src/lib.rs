//! Guest entry points, framed I/O, and precompile bindings for zkDTVM programs.
//! Guest randomness is deterministic and follows a public seed.
//!
//! With `memory-precompiles`, memcpy and memmove use the copy precompile
//! for at least 32 bytes when the addresses differ modulo four. Only zero
//! fills of at least 64 bytes use the memset precompile.

#![allow(clippy::print_stderr)]

#[cfg(all(target_os = "zkvm", not(target_arch = "riscv64")))]
compile_error!("zkDTVM requires an RV64 guest target");

extern crate alloc;

pub use abi::ReadVecResult;

#[cfg(target_os = "zkvm")]
pub mod allocators;

pub mod syscalls;

pub mod bls12381;
pub mod bn254;
pub mod io;
pub mod secp256k1;
pub mod secp256r1;
pub mod utils;

pub use abi::OracleId;
pub use syscalls::*;

#[cfg(all(target_os = "zkvm", feature = "libm"))]
mod libm;

/// Number of 32-bit words in the public values digest.
pub const PV_DIGEST_NUM_WORDS: usize = 8;
/// Size of the reserved region for input values with the embedded allocator.
#[cfg(all(target_os = "zkvm", feature = "embedded"))]
pub(crate) const EMBEDDED_RESERVED_INPUT_REGION_SIZE: usize = 1024 * 1024 * 1024;

/// Start of the reserved region for inputs with the embedded allocator.
#[cfg(all(target_os = "zkvm", feature = "embedded"))]
pub(crate) const EMBEDDED_RESERVED_INPUT_START: usize =
    abi::consts::GUEST_MEMORY_LIMIT - EMBEDDED_RESERVED_INPUT_REGION_SIZE;

/// Pointer to the current position in the reserved region for inputs with the embedded allocator.
#[cfg(all(target_os = "zkvm", feature = "embedded"))]
static mut EMBEDDED_RESERVED_INPUT_PTR: usize = EMBEDDED_RESERVED_INPUT_START;

#[cfg(target_os = "zkvm")]
fn read_fresh_frame_raw() -> Option<(*mut u8, usize, usize)> {
    let len = syscall_hint_len();
    if len == usize::MAX {
        return None;
    }
    let capacity = len.checked_next_multiple_of(8).expect("vec is too large");
    let ptr = if len == 0 {
        core::ptr::NonNull::<u64>::dangling().as_ptr().cast()
    } else {
        #[cfg(feature = "embedded")]
        {
            // SAFETY: Guest execution is single-threaded, and this region is never reused.
            let start = unsafe { EMBEDDED_RESERVED_INPUT_PTR };
            let end = start.checked_add(capacity).expect("input region overflowed");
            assert!(end <= abi::consts::GUEST_MEMORY_LIMIT, "input region overflowed");
            unsafe { EMBEDDED_RESERVED_INPUT_PTR = end };
            start as *mut u8
        }
        #[cfg(not(feature = "embedded"))]
        {
            let layout =
                std::alloc::Layout::from_size_align(capacity, 1).expect("vec is too large");
            let ptr = unsafe { std::alloc::alloc(layout) };
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            ptr
        }
    };
    // SAFETY: The bump allocator and the embedded input region both provide
    // fresh, eight-byte-aligned storage. The rounded capacity covers the last
    // partial cell. An empty frame consumes no storage and uses an aligned sentinel.
    unsafe { syscall_hint_read(ptr, len) };
    Some((ptr, len, capacity))
}

/// Consume one input frame. EOF returns a null pointer and an empty frame returns
/// a non-null, aligned sentinel. The bump allocator transfers the padded buffer.
/// With `embedded`, the caller receives a heap copy of exactly `len` bytes.
/// See [`ReadVecResult`] for the ownership contract.
#[no_mangle]
pub extern "C" fn read_vec_raw() -> ReadVecResult {
    #[cfg(not(target_os = "zkvm"))]
    unreachable!("read_vec_raw should only be called on the zkvm target");

    #[cfg(target_os = "zkvm")]
    {
        let Some((ptr, len, capacity)) = read_fresh_frame_raw() else {
            return ReadVecResult { ptr: core::ptr::null_mut(), len: 0, capacity: 0 };
        };
        #[cfg(feature = "embedded")]
        if len != 0 {
            let layout = std::alloc::Layout::from_size_align(len, 1).expect("vec is too large");
            let owned = unsafe { std::alloc::alloc(layout) };
            if owned.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            // SAFETY: The reserved input region and the global heap are disjoint.
            unsafe { core::ptr::copy_nonoverlapping(ptr, owned, len) };
            return ReadVecResult { ptr: owned, len, capacity: len };
        }
        ReadVecResult { ptr, len, capacity }
    }
}

#[cfg(target_os = "zkvm")]
mod zkvm {
    use crate::syscalls::syscall_halt;

    #[cfg(not(feature = "blake3"))]
    use sha2::{Digest, Sha256};

    #[cfg(feature = "blake3")]
    pub static mut PUBLIC_VALUES_HASHER: Option<blake3::Hasher> = None;
    #[cfg(not(feature = "blake3"))]
    pub static mut PUBLIC_VALUES_HASHER: Option<Sha256> = None;

    #[no_mangle]
    unsafe extern "C" fn __start() {
        {
            #[cfg(feature = "embedded")]
            crate::allocators::init();

            #[cfg(feature = "blake3")]
            {
                PUBLIC_VALUES_HASHER = Some(blake3::Hasher::new());
            }
            #[cfg(not(feature = "blake3"))]
            {
                PUBLIC_VALUES_HASHER = Some(Sha256::new());
            }

            extern "C" {
                fn main();
            }
            main()
        }

        syscall_halt(0);
    }

    static STACK_TOP: u64 = abi::consts::GUEST_STACK_TOP as u64; // Loaded by _start with ld.

    core::arch::global_asm!(include_str!("memset.s"));
    core::arch::global_asm!(include_str!("memcpy.s"));
    core::arch::global_asm!(include_str!("memcmp.s"));
    core::arch::global_asm!(include_str!("memmove.s"));

    #[cfg(feature = "memory-precompiles")]
    mod memory_wrappers {
        use abi::syscalls::{MEMCPY_STREAM_IMM, MEMSET_ZERO};
        use core::{
            arch::asm,
            ffi::{c_int, c_void},
        };

        const COPY_THRESHOLD: usize = 32;
        const ZERO_THRESHOLD: usize = 64;
        const CHUNK: usize = abi::memory_precompile::MEMORY_STREAM_BYTES as usize;

        extern "C" {
            fn __real_memcpy(dst: *mut c_void, src: *const c_void, len: usize) -> *mut c_void;
            fn __real_memmove(dst: *mut c_void, src: *const c_void, len: usize) -> *mut c_void;
            fn __real_memset(dst: *mut c_void, value: c_int, len: usize) -> *mut c_void;
        }

        fn eligible(dst: *mut c_void, src: *const c_void, len: usize) -> bool {
            len >= COPY_THRESHOLD && (dst as usize ^ src as usize) & 3 != 0
        }

        #[inline(never)]
        unsafe fn copy(
            dst: *mut c_void,
            src: *const c_void,
            mut len: usize,
            backward: bool,
        ) -> *mut c_void {
            let mut offset = 0;
            while len != 0 {
                let chunk = len.min(CHUNK);
                if backward {
                    offset = len - chunk;
                }
                let selector = MEMCPY_STREAM_IMM | (((chunk - 1) as u32) << 16);
                asm!(
                    "ecall",
                    inlateout("t0") selector as usize => _,
                    in("a0") dst.cast::<u8>().add(offset),
                    in("a1") src.cast::<u8>().add(offset),
                    options(nostack),
                );
                if !backward {
                    offset += chunk;
                }
                len -= chunk;
            }
            dst
        }

        #[no_mangle]
        unsafe extern "C" fn __wrap_memcpy(
            dst: *mut c_void,
            src: *const c_void,
            len: usize,
        ) -> *mut c_void {
            if !eligible(dst, src, len) {
                return __real_memcpy(dst, src, len);
            }
            copy(dst, src, len, false)
        }

        #[no_mangle]
        unsafe extern "C" fn __wrap_memmove(
            dst: *mut c_void,
            src: *const c_void,
            len: usize,
        ) -> *mut c_void {
            if !eligible(dst, src, len) {
                return __real_memmove(dst, src, len);
            }
            let distance = (dst as usize).wrapping_sub(src as usize);
            copy(dst, src, len, distance < len)
        }

        #[no_mangle]
        unsafe extern "C" fn __wrap_memset(
            dst: *mut c_void,
            value: c_int,
            len: usize,
        ) -> *mut c_void {
            if value as u8 != 0 || len < ZERO_THRESHOLD {
                return __real_memset(dst, value, len);
            }
            zero(dst, len)
        }

        #[inline(never)]
        unsafe fn zero(dst: *mut c_void, len: usize) -> *mut c_void {
            let mut offset = 0;
            while len - offset >= ZERO_THRESHOLD {
                let chunk = (len - offset).min(CHUNK);
                asm!(
                    "ecall",
                    inlateout("t0") MEMSET_ZERO as usize => _,
                    in("a0") dst.cast::<u8>().add(offset),
                    in("a1") chunk,
                    options(nostack),
                );
                offset += chunk;
            }
            if offset != len {
                __real_memset(dst.cast::<u8>().add(offset).cast(), 0, len - offset);
            }
            dst
        }
    }

    core::arch::global_asm!(
        r#"
    .section .text._start;
    .globl _start;
    _start:
        .option push;
        .option norelax;
        la gp, __global_pointer$;
        .option pop;
        la sp, {0}
        ld sp, 0(sp)
        call __start;
    "#,
        sym STACK_TOP
    );

    /// Fill bytes from the guest's deterministic, publicly seeded stream.
    /// Use externally supplied inputs when an application needs unpredictability.
    pub fn zkvm_getrandom(s: &mut [u8]) -> Result<(), getrandom::Error> {
        crate::syscalls::fill_random_bytes(s);

        Ok(())
    }

    getrandom::register_custom_getrandom!(zkvm_getrandom);
}

#[macro_export]
macro_rules! entrypoint {
    ($path:path) => {
        const ZKVM_ENTRY: fn() = $path;

        mod zkvm_generated_main {

            #[no_mangle]
            extern "C" fn main() {
                // Host builds print a diagnostic and return without running the guest.
                if cfg!(target_os = "zkvm") {
                    super::ZKVM_ENTRY()
                } else {
                    eprintln!("Not running in zkVM, skipping entrypoint");
                }
            }
        }
    };
}
