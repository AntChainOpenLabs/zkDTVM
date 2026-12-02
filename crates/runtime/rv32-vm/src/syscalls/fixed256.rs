use super::{GuestCallContext, SyscallCode};
use crate::{
    memory::{check_byte_span, check_word_span},
    RunError,
};
use abi::{
    memory_precompile::{covered_words, reverse_to_slot, SLOT_WORDS},
    syscalls::{Aligned256, DivRemProjection},
};

pub(super) fn execute_aligned<C: GuestCallContext>(
    ctx: &mut C,
    code: SyscallCode,
    dst: u32,
    src: u32,
) -> Result<Option<u32>, RunError> {
    let op = Aligned256::from_code(code as u32).expect("aligned 256-bit selector");
    let invalid = |address| RunError::InvalidMemoryAccess(crate::Opcode::ECALL, address);
    if dst & 31 != 0 {
        return Err(invalid(dst));
    }
    check_word_span(dst, 8)?;
    if op == Aligned256::IsZero {
        if src != 0 {
            return Err(invalid(src));
        }
    } else {
        if src & 31 != 0 || src == dst {
            return Err(invalid(src));
        }
        check_word_span(src, 8)?;
    }
    if ctx.try_aligned_256(op, dst, src) {
        return Ok(None);
    }

    let x = std::array::from_fn(|i| ctx.read_word_untraced(dst + 4 * i as u32));
    let y = if op == Aligned256::IsZero {
        [0; 8]
    } else if op == Aligned256::Swap {
        std::array::from_fn(|i| ctx.read_word_untraced(src + 4 * i as u32))
    } else {
        std::array::from_fn(|i| ctx.mr(src + 4 * i as u32))
    };
    if op == Aligned256::Swap {
        for (i, value) in x.into_iter().enumerate() {
            ctx.mw(src + 4 * i as u32, value);
        }
    }
    for (i, value) in op.destination(&x, &y).into_iter().enumerate() {
        ctx.mw(dst + 4 * i as u32, value);
    }
    if C::WITNESS {
        let mut words = [0; 17];
        words[..8].copy_from_slice(&y);
        words[9..].copy_from_slice(&x);
        ctx.record_words(&[&words]);
    }
    Ok(None)
}

pub(super) fn execute_addmod<C: GuestCallContext>(
    ctx: &mut C,
    dst: u32,
    src: u32,
) -> Result<Option<u32>, RunError> {
    let code = SyscallCode::UINT256_ADDMOD;
    let invalid = |address| RunError::InvalidMemoryAccess(crate::Opcode::ECALL, address);
    if dst & 31 != 0 {
        return Err(invalid(dst));
    }
    if src & 31 != 0 || dst == src || src.checked_add(32) == Some(dst) {
        return Err(invalid(src));
    }
    check_word_span(dst, 8)?;
    check_word_span(src, 16)?;
    if ctx.try_fixed_words(code, dst, src) {
        return Ok(None);
    }
    let modulus = std::array::from_fn(|i| ctx.read_word_untraced(dst + 4 * i as u32));
    if modulus[0] < 2 && modulus[1..] == [0; 7] {
        return Err(RunError::InvalidSyscallUsage(u64::from(code.syscall_id())));
    }
    let y = std::array::from_fn(|i| ctx.mr(src + 4 * i as u32));
    let x = std::array::from_fn(|i| ctx.mr(src + 32 + 4 * i as u32));
    let (quotient, remainder) = curves::uint256::add_div_rem(&x, &y, &modulus);
    for (i, value) in remainder.into_iter().enumerate() {
        ctx.mw(dst + 4 * i as u32, value);
    }
    ctx.record_words(&[[x, y, modulus, quotient, remainder].as_flattened()]);
    Ok(None)
}

pub(super) fn execute_shift<C: GuestCallContext>(
    ctx: &mut C,
    code: SyscallCode,
    dst: u32,
    src: u32,
) -> Result<Option<u32>, RunError> {
    use abi::syscalls::Shift256;
    let op = Shift256::from_code(code as u32).expect("shift selector");
    let invalid = |address| RunError::InvalidMemoryAccess(crate::Opcode::ECALL, address);
    if dst & 31 != 0 {
        return Err(invalid(dst));
    }
    check_word_span(dst, 8)?;
    if !op.scalar() {
        if src & 31 != 0 || src == dst {
            return Err(invalid(src));
        }
        check_word_span(src, 8)?;
    }
    if ctx.try_fixed_words(code, dst, src) {
        return Ok(None);
    }
    let shift =
        if op.scalar() { [0; 8] } else { std::array::from_fn(|i| ctx.mr(src + 4 * i as u32)) };
    let value = std::array::from_fn(|i| ctx.read_word_untraced(dst + 4 * i as u32));
    for (i, word) in op.destination(&value, op.amount(src, &shift)).into_iter().enumerate() {
        ctx.mw(dst + 4 * i as u32, word);
    }
    if C::WITNESS {
        let mut words = [0; 17];
        words[..8].copy_from_slice(&shift);
        words[9..].copy_from_slice(&value);
        ctx.record_words(&[&words]);
    }
    Ok(None)
}

pub(super) fn execute<C: GuestCallContext>(
    ctx: &mut C,
    code: SyscallCode,
    dst: u32,
    src: u32,
    immediate: u16,
) -> Result<Option<u32>, RunError> {
    if code == SyscallCode::REVERSE_COPY32 && immediate != 0 {
        if dst & 31 != 0 {
            return Err(RunError::InvalidMemoryAccess(crate::Opcode::ECALL, dst));
        }
        let len = 32 - u32::from(immediate);
        check_byte_span(src, len)?;
        check_word_span(dst, SLOT_WORDS)?;
        let count = covered_words(src, len);
        let mut snapshot = [0; SLOT_WORDS + 1];
        for (i, word) in snapshot[..count].iter_mut().enumerate() {
            *word = ctx.mr((src & !3) + 4 * i as u32);
        }
        ctx.mw_slice(dst, &reverse_to_slot(&snapshot[..count], src & 3, len));
        ctx.record_words(&[&snapshot[..count]]);
        return Ok(None);
    }
    let mut words = [0; 17];
    if code == SyscallCode::REVERSE_COPY32 {
        check_byte_span(src, 32)?;
        check_byte_span(dst, 32)?;
        let src_align = (src & 3) as usize;
        let dst_align = (dst & 3) as usize;
        let src_base = src & !3;
        let dst_base = dst & !3;
        let mut bytes = [0; 36];
        for (i, slot) in words[..8 + usize::from(src_align != 0)].iter_mut().enumerate() {
            *slot = ctx.mr(src_base + 4 * i as u32);
            bytes[i * 4..i * 4 + 4].copy_from_slice(&slot.to_le_bytes());
        }
        let mut output = [0; 36];
        if dst_align != 0 {
            words[9] = ctx.read_word_untraced(dst_base);
            words[10] = ctx.read_word_untraced(dst_base + 32);
            output[..4].copy_from_slice(&words[9].to_le_bytes());
            output[32..].copy_from_slice(&words[10].to_le_bytes());
        }
        for i in 0..32 {
            output[dst_align + i] = bytes[src_align + 31 - i];
        }
        for (i, word) in output.chunks_exact(4).take(8 + usize::from(dst_align != 0)).enumerate() {
            ctx.mw(dst_base + 4 * i as u32, u32::from_le_bytes(word.try_into().unwrap()));
        }
    } else {
        check_word_span(src, 8)?;
        check_word_span(dst, 8)?;
        for i in 0..8 {
            words[i] = ctx.mr(src + 4 * i as u32);
            words[9 + i] = ctx.read_word_untraced(dst + 4 * i as u32);
        }
        let mut product = [0u32; 8];
        for i in 0..8 {
            let mut carry = 0;
            for j in 0..8 - i {
                let total = u64::from(words[i]) * u64::from(words[9 + j])
                    + u64::from(product[i + j])
                    + carry;
                product[i + j] = total as u32;
                carry = total >> 32;
            }
        }
        for (i, value) in product.into_iter().enumerate() {
            ctx.mw(dst + 4 * i as u32, value);
        }
    }
    ctx.record_words(&[&words]);
    Ok(None)
}

pub(super) fn execute_divrem<C: GuestCallContext>(
    ctx: &mut C,
    dst: u32,
    src: u32,
    immediate: u16,
) -> Result<Option<u32>, RunError> {
    let code = SyscallCode::UINT256_DIVREM;
    let invalid = |address| RunError::InvalidMemoryAccess(crate::Opcode::ECALL, address);
    if let Some(projection) = DivRemProjection::decode(immediate) {
        if dst & 31 != 0 {
            return Err(invalid(dst));
        }
        if src & 31 != 0 || src == dst {
            return Err(invalid(src));
        }
        check_word_span(dst, 8)?;
        check_word_span(src, 8)?;
        let other = std::array::from_fn(|i| ctx.mr(src + 4 * i as u32));
        let prior = std::array::from_fn(|i| ctx.read_word_untraced(dst + 4 * i as u32));
        let (x, y) = if projection.dst_is_dividend { (prior, other) } else { (other, prior) };
        if y == [0; 8] {
            return Err(RunError::InvalidSyscallUsage(u64::from(code.syscall_id())));
        }
        let (quotient, remainder) = curves::uint256::div_rem(&x, &y);
        ctx.mw_slice(dst, if projection.remainder { &remainder } else { &quotient });
        ctx.record_words(&[&other, &prior, &quotient, &remainder]);
        return Ok(None);
    }
    if dst & 63 != 0 {
        return Err(invalid(dst));
    }
    check_word_span(dst, 16)?;
    if src & 31 != 0 || src == dst || src == dst + 32 {
        return Err(invalid(src));
    }
    check_word_span(src, 8)?;
    if ctx.try_fixed_words(code, dst, src) {
        return Ok(None);
    }
    let y = std::array::from_fn(|i| ctx.mr(src + 4 * i as u32));
    if y == [0; 8] {
        return Err(RunError::InvalidSyscallUsage(u64::from(code.syscall_id())));
    }
    let x = std::array::from_fn(|i| ctx.read_word_untraced(dst + 4 * i as u32));
    let (quotient, remainder) = curves::uint256::div_rem(&x, &y);
    for (i, value) in quotient.into_iter().chain(remainder).enumerate() {
        ctx.mw(dst + 4 * i as u32, value);
    }
    ctx.record_words(&[[x, y, [0; 8], quotient, remainder].as_flattened()]);
    Ok(None)
}
