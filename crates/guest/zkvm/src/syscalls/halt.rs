#[cfg(target_os = "zkvm")]
use crate::{zkvm, PV_DIGEST_NUM_WORDS};
#[cfg(target_os = "zkvm")]
use core::arch::asm;
#[cfg(all(target_os = "zkvm", not(feature = "blake3")))]
use sha2::Digest;

/// Halts the program with the given exit code.
///
/// Finish pending diagnostic characters, then commit the public values.
/// Flush unterminated stdout text in the guest before calling this function.
#[allow(unused_variables)]
#[no_mangle]
pub extern "C" fn syscall_halt(exit_code: u8) -> ! {
    #[cfg(target_os = "zkvm")]
    unsafe {
        super::sys::finish_stdio();
        let pv_digest_bytes =
            core::mem::take(&mut *core::ptr::addr_of_mut!(zkvm::PUBLIC_VALUES_HASHER))
                .unwrap()
                .finalize();

        #[cfg(feature = "blake3")]
        let pv_digest_bytes = pv_digest_bytes.as_bytes();

        // COMMIT reads the full index and only the low 32 bits of the digest word.
        for i in 0..PV_DIGEST_NUM_WORDS {
            let word = u32::from_le_bytes(pv_digest_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
            asm!("ecall", in("t0") crate::syscalls::COMMIT as usize, in("a0") i, in("a1") word);
        }

        asm!(
            "ecall",
            in("t0") crate::syscalls::HALT as usize,
            in("a0") exit_code as usize
        );
        unreachable!()
    }

    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}
