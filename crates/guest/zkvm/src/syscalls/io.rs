#[cfg(target_os = "zkvm")]
use core::arch::asm;

/// Append public bytes and update the digest committed at guest exit.
/// # Safety
/// For nonzero length, the pointer must address an initialized slice of the given length.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_public_write(pointer: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(target_os = "zkvm")]
    unsafe {
        #[cfg(not(feature = "blake3"))]
        use sha2::digest::Update;
        asm!("ecall", inout("t0") super::PUBLIC_WRITE => _, in("a0") pointer, in("a1") len);
        let bytes = core::slice::from_raw_parts(pointer, len);
        #[allow(static_mut_refs)]
        crate::zkvm::PUBLIC_VALUES_HASHER.as_mut().unwrap().update(bytes);
    }
    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

/// Send UTF-8 guest diagnostics.
/// # Safety
/// The pointer must address an initialized slice of the given length.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_debug_write(pointer: *const u8, len: usize) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!("ecall", inout("t0") super::DEBUG_WRITE => _, in("a0") pointer, in("a1") len)
    };
    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

/// Submit an oracle request with the ABI-encoded selector and length in `packed`.
/// # Safety
/// The pointer must address the initialized payload described by `packed`.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_hint_oracle(packed: u32, pointer: *const u8) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!("ecall", inout("t0") super::HINT_ORACLE => _, in("a0") packed, in("a1") pointer)
    };
    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

/// Return the next frame length; zero is an empty frame and usize::MAX is EOF.
#[no_mangle]
pub extern "C" fn syscall_hint_len() -> usize {
    #[cfg(target_os = "zkvm")]
    unsafe {
        let len;
        asm!(
            "ecall",
            in("t0") crate::syscalls::HINT_LEN,
            lateout("t0") len,
        );
        len
    }

    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

/// Consume one frame of exactly `len` bytes into fresh guest storage.
///
/// # Safety
/// The destination must be fresh, writable, and four-byte aligned with capacity rounded up to four bytes. A zero-length
/// frame accepts an aligned dangling pointer; EOF is not a frame. The executor rejects mismatched
/// lengths, invalid alignment, and nonempty out-of-range spans before consuming input.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_hint_read(ptr: *mut u8, len: usize) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!(
            "ecall",
            inout("t0") crate::syscalls::HINT_READ => _,
            in("a0") ptr,
            in("a1") len,
        );
    }

    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}
