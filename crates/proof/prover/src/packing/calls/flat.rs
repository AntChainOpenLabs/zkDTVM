//! The RAM cursor resolves partial writes before packing. Only the compact
//! writer record needs to outlive the captured operands.
use super::{fixed, numeric, Arc, Call, CopyChunk, FixedInput, Inline, Kind, Lease, Result};
use abi::syscalls::{short_mul_operand, DivRemProjection, Shift256};
use prover_core::engine::raw::HostTrace;
use rv64::{byte::ByteCounts, syscalls::SyscallCode, witness::MemoryEffect};
use rv64_vm::rv64::Header;

fn valid(p: u64, len: u64, alignment: u64) -> bool {
    (32..=(1u64 << 48) - len).contains(&p) && p.is_multiple_of(alignment)
}

pub(crate) fn reverse(h: &Header, imm: u16, events: &[MemoryEffect]) -> Result<Call> {
    let [dst, src] = h.args;
    let left = 32u16.checked_sub(imm).ok_or("invalid reverse length")?;
    if left == 0 || !valid(src, left as u64, 1) || !valid(dst, 32, if imm == 0 { 1 } else { 32 }) {
        return Err("invalid RV64 reverse span");
    }
    let mut row = CopyChunk { src, dst, left, step: h.step, ..Default::default() };
    let reads = ((src as usize & 7) + left as usize).div_ceil(8);
    let writes = 4 + usize::from(dst & 7 != 0);
    if events.len() != reads + writes {
        return Err("invalid reverse snapshot");
    }
    for (out, e) in row.source.iter_mut().zip(&events[..reads]) {
        *out = e.before;
    }
    for (i, e) in events[reads..].iter().enumerate() {
        row.before[i] = e.before;
        row.after[i] = e.after;
    }
    let kind = if imm == 0 { Kind::ReverseCopy32 } else { Kind::ShortReverse };
    Ok(Call::Reverse(Inline(kind, row)))
}

fn limbs(raw: &[u64], offset: usize) -> [u32; 8] {
    std::array::from_fn(|i| (raw[(i + offset) / 2] >> (32 * ((i + offset) % 2))) as u32)
}

pub(crate) fn shift(h: &Header, raw: &[u64]) -> Result<Call> {
    let [dst, src] = h.args;
    let op = Shift256::from_code(h.selector).ok_or("invalid RV64 shift selector")?;
    if !valid(dst, 32, 32)
        || (!op.scalar() && (!valid(src, 32, 32) || dst == src))
        || raw.len() != if op.scalar() { 4 } else { 8 }
    {
        return Err("invalid RV64 shift snapshot");
    }
    let mut cells = [0; 8];
    cells[4..].copy_from_slice(&raw[..4]);
    let amount = if op.scalar() {
        Shift256::scalar_amount(src)
    } else {
        cells[..4].copy_from_slice(&raw[4..]);
        op.amount(0, &limbs(&raw[4..], 0))
    };
    let kind = if amount % 8 == 0 { Kind::ShortShift } else { Kind::Shift256 };
    Ok(Call::Shift(Inline(kind, FixedInput { dst, src, step: h.step, mode: h.selector, cells })))
}

pub(crate) fn multiply(h: &Header, raw: &[u64]) -> Result<Call> {
    let [dst, src] = h.args;
    let a = usize::from(dst & 4 != 0);
    let b = usize::from(src & 4 != 0);
    // A half-cell destination appends two partial-write predecessors after
    // the operands. The RAM visitor consumed them, the writer uses x instead.
    let operands = 8 + a + b;
    if !valid(dst, 32, 4) || !valid(src, 32, 4) || raw.len() != operands + 2 * a {
        return Err("invalid RV64 multiply snapshot");
    }
    let (x, y) = raw[..operands].split_at(4 + a);
    let mut cells = [0; 10];
    cells[..y.len()].copy_from_slice(y);
    cells[5..5 + x.len()].copy_from_slice(x);
    let kind = if short_mul_operand(&limbs(x, a), &limbs(y, b)).is_some() {
        Kind::ShortMulLo
    } else {
        Kind::Uint256MulLo
    };
    Ok(Call::Multiply(Inline(kind, FixedInput { dst, src, step: h.step, mode: 0, cells })))
}

pub(crate) fn division(
    h: &Header,
    code: SyscallCode,
    imm: u16,
    raw: &[u64],
    result: &[u32],
) -> Result<Call> {
    let [dst, src] = h.args;
    let add = code == SyscallCode::UINT256_ADDMOD;
    let projection = DivRemProjection::decode(imm);
    let dl = if !add && imm == 0 { 64 } else { 32 };
    let sl = if add { 64 } else { 32 };
    if (imm != 0 && (add || projection.is_none()))
        || !valid(dst, dl, dl)
        || !valid(src, sl, 32)
        || (dst < src + sl && src < dst + dl)
        || raw.len() != if add { 12 } else { 8 }
        || result.len() != 16
    {
        return Err("invalid RV64 division snapshot");
    }
    let mut cells = [0; 20];
    if add {
        if raw[0] < 2 && raw[1..4] == [0; 3] {
            return Err("invalid ADDMOD modulus");
        }
        cells[..4].copy_from_slice(&raw[8..12]);
        cells[8..12].copy_from_slice(&raw[..4]);
    } else {
        let divisor =
            if projection.is_some_and(|p| !p.dst_is_dividend) { &raw[..4] } else { &raw[4..8] };
        if divisor == [0; 4] {
            return Err("zero RV64 U256 divisor");
        }
        cells[..4].copy_from_slice(&raw[..4]);
    }
    cells[4..8].copy_from_slice(&raw[4..8]);
    for (out, pair) in cells[12..].iter_mut().zip(result.chunks_exact(2)) {
        *out = u64::from(pair[0]) | u64::from(pair[1]) << 32;
    }
    let (kind, mode) = if projection.is_some() {
        (Kind::ProjectedDivRem, u32::from(imm))
    } else {
        (Kind::Uint256DivRem, code as u32)
    };
    Ok(Call::Division(Inline(kind, FixedInput { dst, src, step: h.step, mode, cells })))
}

// Only the host fallback needs the expanded AIR inputs.
pub(super) fn reverse_host(r: &CopyChunk) -> Result<numeric::CopyCall> {
    numeric::CopyCall::new(r.step, SyscallCode::REVERSE_COPY32, 32 - r.left, r.dst, r.src, |p| {
        let first = r.src & !7;
        if (first..r.src + r.left as u64).contains(&p) {
            r.source[((p - first) / 8) as usize]
        } else {
            r.before[((p - (r.dst & !7)) / 8) as usize]
        }
    })
}

pub(super) fn shift_host(r: &FixedInput<8>) -> Result<fixed::Call> {
    fixed::Call::new(r.step, SyscallCode::from_u32(r.mode), 0, r.dst, r.src, |p| {
        if (r.dst..r.dst + 32).contains(&p) {
            r.cells[4 + ((p - r.dst) / 8) as usize]
        } else {
            r.cells[((p - r.src) / 8) as usize]
        }
    })
}

pub(super) fn multiply_host(r: &FixedInput<10>) -> Result<fixed::Call> {
    fixed::Call::new(r.step, SyscallCode::UINT256_MUL_LO, 0, r.dst, r.src, |p| {
        if ((r.dst & !7)..r.dst + 32).contains(&p) {
            r.cells[5 + ((p - (r.dst & !7)) / 8) as usize]
        } else {
            r.cells[((p - (r.src & !7)) / 8) as usize]
        }
    })
}

pub(super) fn division_host(k: Kind, r: &FixedInput<20>) -> Result<fixed::Call> {
    let (code, imm) = if k == Kind::ProjectedDivRem {
        (SyscallCode::UINT256_DIVREM, r.mode as u16)
    } else {
        (SyscallCode::from_u32(r.mode), 0)
    };
    let add = code == SyscallCode::UINT256_ADDMOD;
    let result = std::array::from_fn(|i| (r.cells[12 + i / 2] >> (32 * (i % 2))) as u32);
    fixed::Call::from_division(r.step, code, imm, r.dst, r.src, &result, |p| {
        if (r.dst..r.dst + 32).contains(&p) {
            r.cells[8 * usize::from(add) + ((p - r.dst) / 8) as usize]
        } else {
            r.cells[(4 + ((p - r.src) / 8) as usize) % 8]
        }
    })
}

pub(super) fn host(
    k: Kind,
    calls: impl Iterator<Item = Result<fixed::Call>>,
    packed: bool,
    owner: Option<&Arc<Lease>>,
) -> Result<(HostTrace, ByteCounts)> {
    let calls = calls.collect::<Result<Vec<_>>>()?;
    if packed && k != Kind::Uint256DivRem {
        fixed::packed_trace(k, &calls, owner)
    } else {
        fixed::trace(k, &calls)
    }
}
