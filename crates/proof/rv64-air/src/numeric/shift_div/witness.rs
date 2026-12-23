use super::*;

type Words = [u32; 8];

fn read_block(ptr: u64, read: &mut impl FnMut(u64) -> u64) -> Words {
    let cells: [u64; 4] = core::array::from_fn(|i| read(ptr + 8 * i as u64));
    core::array::from_fn(|i| (cells[i / 2] >> (32 * (i % 2))) as u32)
}
fn emit(
    effects: &mut Vec<CellEffect>,
    step: u32,
    site: u16,
    address: u64,
    kind: WriteKind,
    before: &Words,
    after: &Words,
) {
    let pair = |a: &Words, i: usize| u64::from(a[2 * i]) | (u64::from(a[2 * i + 1]) << 32);
    for i in 0..4 {
        effects.push(CellEffect {
            step,
            site: site + i as u16,
            address: address + 8 * i as u64,
            write_kind: kind,
            before: pair(before, i),
            after: pair(after, i),
        });
    }
}

pub(in crate::numeric) fn new(
    step: u32,
    code: SyscallCode,
    immediate: u16,
    dst: u64,
    src: u64,
    result: Option<&[u32; 16]>,
    read: &mut impl FnMut(u64) -> u64,
) -> Result<Call, &'static str> {
    let shift = Shift256::from_code(code as u32);
    let projected = DivRemProjection::decode(immediate);
    let div = code == SyscallCode::UINT256_DIVREM && immediate == 0;
    let add = code == SyscallCode::UINT256_ADDMOD;
    if immediate != 0 && (code != SyscallCode::UINT256_DIVREM || projected.is_none())
        || (shift.is_none() && !div && !add && projected.is_none())
    {
        return Err("invalid fixed shift or division selector");
    }
    let dst_len = if div { 64 } else { 32 };
    if !dst.is_multiple_of(dst_len as u64) {
        return Err("unaligned RV64 destination");
    }
    span::check_span(dst, dst_len)?;
    if !shift.is_some_and(Shift256::scalar) {
        let src_len = if add { 64 } else { 32 };
        if !src.is_multiple_of(32) {
            return Err("unaligned RV64 source");
        }
        span::check_span(src, src_len)?;
        if dst < src + src_len as u64 && src < dst + dst_len as u64 {
            return Err("overlapping RV64 fixed operands");
        }
    }
    let old = read_block(dst, read);
    let mut effects = Vec::new();
    let mut words = Vec::new();
    let kind = if let Some(op) = shift {
        let shift = if op.scalar() { [0; 8] } else { read_block(src, read) };
        let amount = if op.scalar() { Shift256::scalar_amount(src) } else { op.amount(0, &shift) };
        let result = op.destination(&old, amount);
        if !op.scalar() {
            emit(&mut effects, step, 0, src, WriteKind::Read, &shift, &shift);
        }
        emit(&mut effects, step, 4, dst, WriteKind::SubWrite, &old, &result);
        words.extend(shift);
        words.extend(old);
        if amount % 8 == 0 {
            Kind::ShortShift
        } else {
            Kind::Shift256
        }
    } else {
        let other = read_block(src, read);
        let x = if add { read_block(src + 32, read) } else { old };
        let m = if add { old } else { [0; 8] };
        let saved = result
            .map(|words| (*words.first_chunk::<8>().unwrap(), *words.last_chunk::<8>().unwrap()));
        let (q, r) = if add {
            if m[0] < 2 && m[1..].iter().all(|&w| w == 0) {
                return Err("ADDMOD requires a modulus of at least two");
            }
            saved.unwrap_or_else(|| ::curves::uint256::add_div_rem(&x, &other, &m))
        } else {
            let (numerator, denominator) = if projected.is_some_and(|p| !p.dst_is_dividend) {
                (&other, &x)
            } else {
                (&x, &other)
            };
            if *denominator == [0; 8] {
                return Err("zero RV64 U256 divisor");
            }
            saved.unwrap_or_else(|| ::curves::uint256::div_rem(numerator, denominator))
        };
        emit(&mut effects, step, 0, src, WriteKind::Read, &other, &other);
        if add {
            emit(&mut effects, step, 4, src + 32, WriteKind::Read, &x, &x);
            emit(&mut effects, step, 8, dst, WriteKind::SubWrite, &m, &r);
        } else if let Some(mode) = projected {
            emit(
                &mut effects,
                step,
                4,
                dst,
                WriteKind::SubWrite,
                &old,
                if mode.remainder { &r } else { &q },
            );
        } else {
            emit(&mut effects, step, 4, dst, WriteKind::SubWrite, &old, &q);
            emit(&mut effects, step, 8, dst + 32, WriteKind::FullOverwrite, &[0; 8], &r);
        }
        words.extend([x, other, m, q, r].into_iter().flatten());
        if projected.is_some() {
            Kind::ProjectedDivRem
        } else {
            Kind::Uint256DivRem
        }
    };
    Ok(Call { kind, step, code, immediate, dst, src, words, effects })
}
