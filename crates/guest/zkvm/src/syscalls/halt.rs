#[cfg(target_os = "zkvm")]
use crate::{zkvm, PV_DIGEST_NUM_WORDS};
#[cfg(target_os = "zkvm")]
use core::arch::asm;
#[cfg(all(target_os = "zkvm", not(feature = "blake3")))]
use sha2::Digest;

/// Halts the program with the given exit code.
///
/// Before halting, the syscall will commit to the public values.
#[allow(unused_variables)]
#[no_mangle]
pub extern "C" fn syscall_halt(exit_code: u8) -> ! {
    #[cfg(target_os = "zkvm")]
    unsafe {
        // When we halt, we retrieve the public values finalized digest.  This is the hash of all
        // the bytes written to the public values fd.
        let pv_digest_bytes =
            core::mem::take(&mut *core::ptr::addr_of_mut!(zkvm::PUBLIC_VALUES_HASHER))
                .unwrap()
                .finalize();

        #[cfg(feature = "blake3")]
        let pv_digest_bytes = pv_digest_bytes.as_bytes();

        // For each digest word, call COMMIT ecall.  In the runtime, this will store the digest
        // words into the runtime's execution record's public values digest.  In the AIR, it
        // will be used to verify that the provided public values digest matches the one
        // computed by the program.
        for i in 0..PV_DIGEST_NUM_WORDS {
            let word = u32::from_le_bytes(pv_digest_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
            asm!("ecall", in("t0") crate::syscalls::COMMIT, in("a0") i, in("a1") word);
        }

        asm!(
            "ecall",
            in("t0") crate::syscalls::HALT,
            in("a0") exit_code
        );
        unreachable!()
    }

    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}
