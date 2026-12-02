use super::GuestCallContext;
use crate::{memory::check_word_span, Opcode, RunError};
use abi::memory_precompile::jumpdest_bitmap;

pub(super) fn execute<C: GuestCallContext>(
    ctx: &mut C,
    code: u32,
    descriptor: u32,
) -> Result<Option<u32>, RunError> {
    check_word_span(descriptor, 2)?;
    if descriptor + 4 >= 0x7f00_0000 {
        return Err(RunError::InvalidMemoryAccess(Opcode::ECALL, descriptor));
    }
    let bitmap = ctx.mr(descriptor);
    let length = ctx.mr(descriptor + 4);
    let chunks = length / 32;
    if !length.is_multiple_of(32) || !(1..=u16::MAX as u32).contains(&chunks) {
        return Err(RunError::InvalidMemoryAccess(Opcode::ECALL, code));
    }
    for (base, count) in [(code, length / 4), (bitmap, chunks)] {
        check_word_span(base, count as usize)?;
        if base + 4 * (count - 1) >= 0x7f00_0000 {
            return Err(RunError::InvalidMemoryAccess(Opcode::ECALL, base));
        }
    }
    let mut words = ctx.take_jumpdest_words();
    words.reserve(2 + (length / 4) as usize);
    words.extend([bitmap, length]);
    // All input words retain their original values even if the bitmap aliases code.
    for i in 0..length / 4 {
        words.push(ctx.mr(code + 4 * i));
    }
    let mut skip = 0;
    for (i, chunk) in words[2..].chunks_exact(8).enumerate() {
        ctx.mw(bitmap + 4 * i as u32, jumpdest_bitmap(chunk, &mut skip));
    }
    ctx.record_jumpdest(words);
    Ok(None)
}
