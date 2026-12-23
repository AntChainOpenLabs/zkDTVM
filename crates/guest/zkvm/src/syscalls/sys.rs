#[cfg(target_os = "zkvm")]
use core::mem::align_of;
use core::mem::size_of;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::sync::{LazyLock, Mutex};

#[cfg(target_os = "zkvm")]
use crate::syscalls::sys_alloc_aligned;
use crate::syscalls::syscall_halt;

/// The random number generator seed for the zkVM.
const PRNG_SEED: u64 = 0x123456789abcdef0;

/// Guest pseudorandom generator, initialized on first use.
static RNG: LazyLock<Mutex<StdRng>> =
    LazyLock::new(|| Mutex::new(StdRng::seed_from_u64(PRNG_SEED)));

/// A lazy static to print a warning once for using the `sys_rand` system call.
static SYS_RAND_WARNING: std::sync::Once = std::sync::Once::new();

/// Fills a byte slice with deterministic guest randomness.
pub(crate) fn fill_random_bytes(bytes: &mut [u8]) {
    SYS_RAND_WARNING.call_once(|| {
        eprintln!("WARNING: Using insecure random number generator.");
    });
    RNG.lock().unwrap().fill(bytes);
}

/// Generates deterministic words from a public fixed seed for the upstream zkVM ABI.
/// This is not secret entropy: never use it for private keys, signing nonces or ZK blinding.
///
/// # Safety
///
/// When `words` is nonzero, `recv_buf` must point to writable storage for at least `words` values.
#[no_mangle]
pub unsafe extern "C" fn sys_rand(recv_buf: *mut u32, words: usize) {
    if words == 0 {
        return;
    }
    let byte_len = words.checked_mul(size_of::<u32>()).expect("random request is too large");
    let destination = recv_buf.cast::<u8>();
    let bytes = unsafe {
        destination.write_bytes(0, byte_len);
        core::slice::from_raw_parts_mut(destination, byte_len)
    };
    fill_random_bytes(bytes);
}

/// Forward the supplied panic text to the shared diagnostic stream and halt
/// with failure. The panic runtime may have no message to forward.
///
/// # Safety
/// `msg_ptr` is nonnull and readable for `len` bytes throughout the call.
#[no_mangle]
pub unsafe extern "C" fn sys_panic(msg_ptr: *const u8, len: usize) -> ! {
    sys_write(2, msg_ptr, len);
    syscall_halt(1);
}

/// Environment variables are unavailable in the guest.
///
/// # Safety
/// This stub does not access either pointer.
#[no_mangle]
pub unsafe extern "C" fn sys_getenv(
    _recv_buf: *mut u32,
    _words: usize,
    _varname: *const u8,
    _varname_len: usize,
) -> usize {
    usize::MAX
}

/// Allocate storage for `nwords` guest words.
///
/// # Safety
/// The guest allocator must be initialized, and callers must stay within the returned
/// allocation and initialize the words before reading them.
#[no_mangle]
pub unsafe extern "C" fn sys_alloc_words(nwords: usize) -> *mut u32 {
    #[cfg(target_os = "zkvm")]
    {
        let bytes = nwords.checked_mul(size_of::<u32>()).expect("allocation request is too large");
        unsafe { sys_alloc_aligned(bytes, align_of::<u32>()).cast() }
    }

    #[cfg(not(target_os = "zkvm"))]
    {
        let _ = nwords;
        core::ptr::null_mut()
    }
}

/// The zkDTVM guest ABI does not expose command-line arguments.
#[no_mangle]
pub extern "C" fn sys_argc() -> usize {
    0
}

/// The zkDTVM guest ABI does not expose command-line arguments.
///
/// # Safety
/// This stub does not access the output pointer.
#[no_mangle]
pub unsafe extern "C" fn sys_argv(
    _out_words: *mut u32,
    _out_nwords: usize,
    _arg_index: usize,
) -> usize {
    0
}

/// Standard input is not connected to the framed zkDTVM hint stream.
/// Guest inputs must be read through the `zkdtvm_guest::io` API.
///
/// # Safety
/// This stub does not access the receive pointer.
#[no_mangle]
pub unsafe extern "C" fn sys_read(_fd: u32, _recv_buf: *mut u8, _nrequested: usize) -> usize {
    0
}

// The single-threaded guest owns one partial character per stream. The
// fourth byte is scratch space for completing a three-byte prefix.
#[cfg(target_os = "zkvm")]
static mut PENDING: [([u8; 4], usize); 2] = [([0; 4], 0); 2];

#[cfg(target_os = "zkvm")]
const REPLACEMENT: &[u8] = "\u{fffd}".as_bytes();

#[cfg(target_os = "zkvm")]
fn emit(bytes: &[u8]) {
    if !bytes.is_empty() {
        unsafe { super::syscall_debug_write(bytes.as_ptr(), bytes.len()) }
    }
}

#[cfg(target_os = "zkvm")]
pub(super) fn finish_stdio() {
    for (_, len) in unsafe { PENDING } {
        if len != 0 {
            emit(REPLACEMENT);
        }
    }
}

/// Forward standard output and error to one diagnostic stream. Each source
/// can split a UTF-8 character across writes. Invalid sequences and incomplete
/// characters at exit are replaced with U+FFFD.
///
/// Flush stdout explicitly for text without a newline (`use std::io::Write;`
/// then `std::io::stdout().flush().unwrap();`). HALT sees only bytes already
/// delivered by the standard library.
///
/// # Safety
/// For nonzero `nbytes`, `write_buf` must reference a readable slice of that
/// many initialized bytes for the duration of the call.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn sys_write(fd: u32, write_buf: *const u8, nbytes: usize) {
    if nbytes == 0 {
        return;
    }
    #[cfg(target_os = "zkvm")]
    {
        let bytes = unsafe { core::slice::from_raw_parts(write_buf, nbytes) };
        write_stdio(usize::from(fd == 2), bytes);
    }
    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

#[cfg(target_os = "zkvm")]
fn write_stdio(stream: usize, mut bytes: &[u8]) {
    use core::str::from_utf8;

    // Complete at most one character before forwarding the rest in place.
    // Keep only a local copy of the prefix across ECALLs.
    let (mut buf, mut len) = unsafe { PENDING[stream] };
    while len != 0 {
        let Some((&next, rest)) = bytes.split_first() else {
            unsafe { PENDING[stream] = (buf, len) };
            return;
        };
        buf[len] = next;
        match from_utf8(&buf[..=len]) {
            Ok(text) => {
                emit(text.as_bytes());
                bytes = rest;
            }
            Err(error) if error.error_len().is_none() => {
                len += 1;
                bytes = rest;
                continue;
            }
            // Retry the offending byte as the start of the next character.
            Err(_) => emit(REPLACEMENT),
        }
        unsafe { PENDING[stream].1 = 0 };
        break;
    }

    while let Err(error) = from_utf8(bytes) {
        let (valid, invalid) = bytes.split_at(error.valid_up_to());
        emit(valid);
        let Some(skip) = error.error_len() else {
            buf[..invalid.len()].copy_from_slice(invalid);
            unsafe { PENDING[stream] = (buf, invalid.len()) };
            return;
        };
        emit(REPLACEMENT);
        bytes = &invalid[skip..];
    }
    emit(bytes);
}
