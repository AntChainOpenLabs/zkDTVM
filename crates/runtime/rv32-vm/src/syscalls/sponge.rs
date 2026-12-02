//! Keccak-256 absorbs one rate block per guest call.
use std::collections::BTreeMap;

use super::{GuestCallContext, SyscallCode};
use crate::{
    memory::{check_byte_span, check_word_span},
    RunError,
};

pub const RATE: usize = 136;
pub const SOURCE_WORDS: usize = 35;
pub(crate) type Contexts = BTreeMap<u32, (u32, [u64; 25])>;

pub fn has_more(code: SyscallCode) -> bool {
    matches!(code, SyscallCode::KECCAK256_INIT | SyscallCode::KECCAK256_MID)
}

pub fn needs_previous(code: SyscallCode) -> bool {
    matches!(code, SyscallCode::KECCAK256_MID | SyscallCode::KECCAK256_FINAL)
}

pub fn state_words(state: &[u64; 25]) -> [u32; 50] {
    std::array::from_fn(|i| (state[i / 2] >> (32 * (i % 2))) as u32)
}

pub fn word_state(words: &[u32]) -> [u64; 25] {
    std::array::from_fn(|i| u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32))
}

pub fn permute_state(mut state: [u64; 25]) -> [u64; 25] {
    tiny_keccak::keccakf(&mut state);
    state
}

pub fn permute(
    source: &[u32],
    alignment: usize,
    length: usize,
    previous: [u64; 25],
) -> ([u64; 25], [u64; 25]) {
    let mut input = previous;
    for i in 0..length {
        let at = alignment + i;
        let byte = (source[at / 4] >> (8 * (at % 4))) as u8;
        input[i / 8] ^= u64::from(byte) << (8 * (i % 8));
    }
    if length != RATE {
        input[length / 8] ^= 1u64 << (8 * (length % 8));
        input[RATE / 8 - 1] ^= 1u64 << 63;
    }
    (input, permute_state(input))
}

pub(super) fn execute<C: GuestCallContext>(
    ctx: &mut C,
    code: SyscallCode,
    dst: u32,
    src: u32,
    immediate: u16,
) -> Result<Option<u32>, RunError> {
    let invalid = || RunError::InvalidSyscallUsage(u64::from(code.syscall_id()));
    let more = has_more(code);
    let needs_previous = needs_previous(code);
    let length = if more { RATE } else { usize::from(immediate) };
    if !more && length >= RATE {
        return Err(invalid());
    }
    check_word_span(dst, 8)?;
    check_byte_span(src, length as u32)?;
    let step = ctx.sponge_step();
    if step == 0 {
        return Err(RunError::ExecutionTimeExhausted);
    }
    let prior = ctx.sponges().get(&dst).copied();
    let (previous_step, previous) = match (needs_previous, prior) {
        (true, Some((prev, state))) if prev < step && ctx.read_word_untraced(dst) == prev => {
            (prev, state)
        }
        (false, None) => (0, [0; 25]),
        _ => return Err(invalid()),
    };

    let alignment = (src & 3) as usize;
    let count = if length == 0 { 0 } else { (alignment + length).div_ceil(4) };
    let mut snapshot = [0; 2 + SOURCE_WORDS + 50];
    snapshot[0] = previous_step;
    snapshot[1] = count as u32;
    for (i, word) in snapshot[2..2 + count].iter_mut().enumerate() {
        *word = ctx.mr((src & !3) + 4 * i as u32);
    }
    let (input, output) = permute(&snapshot[2..2 + count], alignment, length, previous);
    if more {
        ctx.sponges().insert(dst, (step, output));
        ctx.mw(dst, step);
    } else {
        if needs_previous {
            ctx.sponges().remove(&dst);
        }
        for (i, word) in state_words(&output)[..8].iter().enumerate() {
            ctx.mw(dst + 4 * i as u32, *word);
        }
    }
    let mut end = 2 + count;
    if needs_previous {
        snapshot[end..end + 50].copy_from_slice(&state_words(&previous));
        end += 50;
    }
    if C::WITNESS {
        ctx.record_words(&[&snapshot[..end], &state_words(&input), &state_words(&output)]);
    }
    Ok(None)
}
