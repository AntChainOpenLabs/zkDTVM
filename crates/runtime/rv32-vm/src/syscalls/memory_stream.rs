use super::{GuestCallContext, SyscallCode};
use crate::{
    memory::{check_byte_span, check_word_span},
    Opcode, RunError,
};
use abi::memory_precompile::{
    covered_words, is_aligned_copy32, zext256, MemoryStream, MEMORY_STREAM_BYTES,
    MEMORY_STREAM_SOURCE_WORDS, SLOT_WORDS,
};

pub(super) fn store_u32_zext256<C: GuestCallContext>(
    ctx: &mut C,
    dst: u32,
    value: u32,
) -> Result<Option<u32>, RunError> {
    if !dst.is_multiple_of(32) {
        return Err(RunError::InvalidMemoryAccess(Opcode::ECALL, dst));
    }
    check_word_span(dst, SLOT_WORDS)?;
    ctx.mw_slice(dst, &zext256(value));
    Ok(None)
}

pub(super) fn execute<C: GuestCallContext>(
    ctx: &mut C,
    code: SyscallCode,
    dst: u32,
    second: u32,
    immediate: u16,
) -> Result<Option<u32>, RunError> {
    let copy = code == SyscallCode::MEMCPY_STREAM_IMM;
    let (src, len) = if copy { (second, u32::from(immediate) + 1) } else { (0, second) };
    if !(1..=MEMORY_STREAM_BYTES).contains(&len) {
        return Err(RunError::InvalidMemoryAccess(Opcode::ECALL, dst));
    }
    check_byte_span(dst, len)?;
    if copy && is_aligned_copy32(dst, src, immediate) {
        check_word_span(src, SLOT_WORDS)?;
        let snapshot: [u32; SLOT_WORDS] = core::array::from_fn(|i| ctx.mr(src + 4 * i as u32));
        ctx.mw_slice(dst, &snapshot);
        ctx.record_words(&[&snapshot]);
        return Ok(None);
    }
    let mut words = [0; 4 + MEMORY_STREAM_SOURCE_WORDS];
    words[..2].copy_from_slice(&[src, len]);
    let reads = if copy {
        check_byte_span(src, len)?;
        let count = covered_words(src, len);
        for (i, value) in words[4..][..count].iter_mut().enumerate() {
            *value = ctx.mr((src & !3) + 4 * i as u32);
        }
        count
    } else {
        0
    };
    let writes = covered_words(dst, len);
    let base = dst & !3;
    if dst & 3 != 0 {
        words[2] = ctx.read_word_untraced(base);
    }
    if (dst + len) & 3 != 0 && (writes != 1 || dst & 3 == 0) {
        words[3] = ctx.read_word_untraced(base + 4 * (writes as u32 - 1));
    }
    let span =
        MemoryStream { dst, src, len, old: [words[2], words[3]], source: &words[4..4 + reads] };
    for i in 0..writes {
        let old = span.kept(i).unwrap_or_default();
        ctx.mw(base + 4 * i as u32, span.overwrite(i, old));
    }
    ctx.record_words(&[&words[..4 + reads]]);
    Ok(None)
}
