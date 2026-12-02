//! Allocation and verification exports for the standalone WebAssembly Seal verifier.

#![cfg(target_arch = "wasm32")]
#![no_std]
#![deny(unsafe_code)]

extern crate alloc;

use alloc::vec::Vec;
use spin::Mutex;
use zkdtvm_verifier::{SealKey, Verifier, VerifyError, MAX_PUBLIC_BYTES, MAX_SEAL_RECEIPT_BYTES};

#[global_allocator]
static ALLOCATOR: dlmalloc::GlobalDlmalloc = dlmalloc::GlobalDlmalloc;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}

const SEAL_KEY_BYTES: usize = 32;
const RESULT_BYTES: usize = 70;

struct Input {
    bytes: Vec<u8>,
    proof_len: usize,
    result: Option<[u8; RESULT_BYTES]>,
    error: u32,
}

struct Session {
    input: Input,
    verifier: Option<Result<Verifier, VerifyError>>,
}

static SESSION: Mutex<Session> = Mutex::new(Session {
    input: Input { bytes: Vec::new(), proof_len: 0, result: None, error: 0 },
    verifier: None,
});

/// Reserve a linear-memory buffer for the trusted 32-byte SealKey, Seal, and optional public bytes.
/// A return of zero denotes a rejected size or allocation failure.
#[no_mangle]
#[allow(unsafe_code)]
pub extern "C" fn seal_input(proof_len: u32, public_len: u32) -> u32 {
    let input = &mut SESSION.lock().input;
    input.bytes = Vec::new();
    input.proof_len = 0;
    input.result = None;
    input.error = 1;
    if proof_len == 0
        || proof_len as usize > MAX_SEAL_RECEIPT_BYTES
        || public_len as usize > MAX_PUBLIC_BYTES
    {
        return 0;
    }
    let Some(len) = SEAL_KEY_BYTES
        .checked_add(proof_len as usize)
        .and_then(|len| len.checked_add(public_len as usize))
    else {
        return 0;
    };
    if input.bytes.try_reserve_exact(len).is_err() {
        return 0;
    }
    input.bytes.resize(len, 0);
    input.proof_len = proof_len as usize;
    input.error = 0;
    input.bytes.as_mut_ptr() as u32
}

/// Verify the populated input. Returns 1 on acceptance and 0 on rejection.
/// Pass 1 to authenticate the public bytes, including an empty public output.
#[no_mangle]
#[allow(unsafe_code)]
pub extern "C" fn seal_verify(check_public: u32) -> u32 {
    let Session { input, verifier } = &mut *SESSION.lock();
    input.result = None;
    if check_public > 1 || input.proof_len == 0 {
        input.error = 1;
        return 0;
    }
    let (expected, bytes) = input.bytes.split_at(SEAL_KEY_BYTES);
    let (proof, public) = bytes.split_at(input.proof_len);
    if check_public == 0 && !public.is_empty() {
        input.error = 1;
        return 0;
    }
    let key = SealKey::from_bytes(expected.try_into().expect("fixed-size Seal key"));
    let verified =
        verifier.get_or_insert_with(Verifier::new).as_ref().map_err(|error| *error).and_then(
            |verifier| {
                verifier.verify_with_public(&key, proof, (check_public == 1).then_some(public))
            },
        );
    let verified = match verified {
        Ok(verified) => verified,
        Err(error) => {
            input.error = match error {
                VerifyError::SealKeyMismatch => 2,
                VerifyError::PublicOutputMismatch => 3,
                VerifyError::ReceiptFormat => 4,
                VerifyError::Catalog(_) => 5,
                VerifyError::NonZeroExitCode(_) => 7,
                _ => 6,
            };
            return 0;
        }
    };
    let mut result = [0; RESULT_BYTES];
    result[0] = verified.mode.tag();
    result[1] = verified.output_hash.tag();
    result[2..6].copy_from_slice(&verified.exit_code.to_le_bytes());
    result[6..38].copy_from_slice(&verified.output_digest);
    result[38..].copy_from_slice(&verified.elf_sha256);
    input.result = Some(result);
    input.error = 0;
    1
}

/// Pointer to mode, digest algorithm, LE32 exit code, output digest, and ELF digest.
/// The 70-byte record expires on the next input reservation or verification call.
#[no_mangle]
#[allow(unsafe_code)]
pub extern "C" fn seal_result() -> u32 {
    SESSION.lock().input.result.as_ref().map_or(0, |result| result.as_ptr() as u32)
}

/// Error code from the last input reservation or verification.
#[export_name = "seal_last_error"]
#[allow(unsafe_code)]
pub extern "C" fn last_error() -> u32 {
    SESSION.lock().input.error
}
