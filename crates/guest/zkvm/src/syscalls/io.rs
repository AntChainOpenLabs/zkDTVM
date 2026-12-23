#[cfg(target_os = "zkvm")]
use core::arch::asm;

/// Append public bytes and update the digest committed at guest exit.
///
/// # Safety
///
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
        asm!(
            "ecall",
            inout("t0") super::PUBLIC_WRITE as usize => _,
            in("a0") pointer,
            in("a1") len,
        );
        let bytes = core::slice::from_raw_parts(pointer, len);
        #[allow(static_mut_refs)]
        crate::zkvm::PUBLIC_VALUES_HASHER.as_mut().unwrap().update(bytes);
    }
    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

/// Send a complete UTF-8 message to the shared diagnostic stream. The VM checks
/// each call independently. A cycle-tracker command must fit in one call.
/// Use standard output or standard error for text split across byte writes.
///
/// # Safety
///
/// The pointer must address an initialized slice of the given length.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_debug_write(pointer: *const u8, len: usize) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!(
            "ecall",
            inout("t0") super::DEBUG_WRITE as usize => _,
            in("a0") pointer,
            in("a1") len,
        )
    };
    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

/// Submit an oracle request with the ABI-encoded selector and length in `packed`.
///
/// # Safety
///
/// The pointer must address the initialized payload described by `packed`.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_hint_oracle(packed: u32, pointer: *const u8) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!(
            "ecall",
            inout("t0") super::HINT_ORACLE as usize => _,
            in("a0") packed as usize,
            in("a1") pointer,
        )
    };
    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

/// Return the next frame length without consuming it. Zero denotes an empty
/// frame and `usize::MAX` denotes EOF.
#[no_mangle]
pub extern "C" fn syscall_hint_len() -> usize {
    #[cfg(target_os = "zkvm")]
    unsafe {
        let len: usize;
        asm!(
            "ecall",
            in("t0") crate::syscalls::HINT_LEN as usize,
            lateout("t0") len,
        );
        len
    }

    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

/// Consume one frame of exactly `len` bytes into fresh guest storage.
///
/// The executor rejects EOF, a length mismatch, invalid alignment, or an
/// out-of-range nonempty destination before consuming any input.
///
/// # Safety
///
/// For a nonempty frame, `ptr` must be eight-byte aligned and point to fresh,
/// writable storage for `len` bytes rounded up to a multiple of eight. The
/// executor writes the entire final RV64 cell, including any padding.
/// An empty frame accepts an aligned dangling pointer.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_hint_read(ptr: *mut u8, len: usize) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        asm!(
            "ecall",
            inout("t0") crate::syscalls::HINT_READ as usize => _,
            in("a0") ptr,
            in("a1") len,
        );
    }

    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}
