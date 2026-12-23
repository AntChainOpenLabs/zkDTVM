//! Keccak-256 absorbs one rate block per guest call.

use super::SyscallCode;

pub const RATE: usize = 136;

pub fn has_more(code: SyscallCode) -> bool {
    matches!(code, SyscallCode::KECCAK256_INIT | SyscallCode::KECCAK256_MID)
}

pub fn needs_previous(code: SyscallCode) -> bool {
    matches!(code, SyscallCode::KECCAK256_MID | SyscallCode::KECCAK256_FINAL)
}

pub fn permute_state(mut state: [u64; 25]) -> [u64; 25] {
    tiny_keccak::keccakf(&mut state);
    state
}
