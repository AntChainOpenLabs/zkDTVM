//! Low 256-bit multiplication on four-byte-aligned operands. If the destination
//! starts halfway through a cell, both boundary writes preserve the other half.
use super::*;
use crate::bytes::air::{slice_u16_range_precompute_lc, slice_u8_range_precompute_lc};
use crate::precompiles::direct::fixed256::{eval_mul, mul_output};
use abi::syscalls::short_mul_operand;

#[derive(AlignedBorrow)]
#[repr(C)]
struct Header<T> {
    active: T,
    step: [T; 2],
    dst: span::Address<T, 4>,
    src: span::Address<T, 4>,
    half: [T; 2],
    lhs: [[T; 4]; 5],
    rhs: [[T; 4]; 5],
    out: [[T; 4]; 5],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Mul<T> {
    x: [T; 32],
    y: [T; 32],
    result: [T; 16],
    carry: [T; 16],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Scalar<T> {
    x: [T; 16],
    y: [T; 16],
    result: [T; 16],
    lhs_scalar: T,
    scalar: T,
}

pub(super) fn width(kind: Kind) -> usize {
    size_of::<Header<u8>>()
        + if kind == Kind::ShortMulLo { size_of::<Scalar<u8>>() } else { size_of::<Mul<u8>>() }
}

pub(super) fn build<AB: NativeAirBuilder>(b: &mut AB, kind: Kind) {
    let main = b.main().to_vec();
    let (h, body) = main.split_at(size_of::<Header<u8>>());
    let h: &Header<_> = h.borrow();
    let live = h.active.clone();
    span::boolean(b, live.clone());
    let regs = core::array::from_fn::<_, 2, _>(|i| {
        let p = [&h.dst, &h.src][i];
        let half = h.half[i].clone();
        b.assert_zero(half.clone() * (half.clone() - live.clone()));
        p.eval(b, live.clone());
        let mut arg = register::<AB>(p.cell::<AB>(0));
        arg[0] = arg[0].clone() + constant::<AB>(4) * half;
        arg
    });
    receive(
        b,
        h.step.clone(),
        SyscallCode::UINT256_MUL_LO,
        AB::zero_maybe(),
        regs[0].clone(),
        regs[1].clone(),
        live.clone(),
    );
    let (x, y, z) = if kind == Kind::ShortMulLo {
        let r: &Scalar<_> = body.borrow();
        for flag in [&r.lhs_scalar, &r.scalar] {
            span::boolean(b, flag.clone());
        }
        for i in 0..16 {
            let d = r.lhs_scalar.clone() * (r.x[i].clone() - r.y[i].clone());
            b.assert_eq(
                r.y[i].clone() + d.clone(),
                if i == 0 { r.scalar.clone() } else { AB::zero_maybe() },
            );
            b.assert_eq(r.result[i].clone(), r.scalar.clone() * (r.x[i].clone() - d));
        }
        (r.x.clone(), r.y.clone(), r.result.clone())
    } else {
        let r: &Mul<_> = body.borrow();
        for bytes in [&r.x, &r.y] {
            slice_u8_range_precompute_lc(b, bytes);
            for _ in 0..16 {
                b.send(live.clone());
            }
        }
        for carry in &r.carry {
            bit_range_precompute_lc(b, carry.clone(), constant::<AB>(13));
            b.send(live.clone());
        }
        slice_u16_range_precompute_lc(b, &r.result);
        for _ in 0..16 {
            b.send(live.clone());
        }
        eval_mul(b, &r.x, &r.y, &r.result, &r.carry);
        let pack = |v: &[AB::VarMaybeExt; 32]| {
            core::array::from_fn(|i| v[2 * i].clone() + constant::<AB>(256) * v[2 * i + 1].clone())
        };
        (pack(&r.x), pack(&r.y), r.result.clone())
    };
    for (cells, words, half) in
        [(&h.lhs, &x, &h.half[0]), (&h.rhs, &y, &h.half[1]), (&h.out, &z, &h.half[0])]
    {
        for (i, w) in words.iter().enumerate() {
            let low = cells[i / 4][i % 4].clone();
            let high = cells[(i + 2) / 4][(i + 2) % 4].clone();
            b.assert_eq(w.clone(), low.clone() + half.clone() * (high - low));
        }
    }
    for i in 0..5 {
        let (rd, wr) = if i == 4 {
            (h.half[1].clone(), h.half[0].clone())
        } else {
            (live.clone(), live.clone())
        };
        send_cell(
            b,
            h.step.clone(),
            constant::<AB>(i as u32),
            h.src.cell::<AB>(i),
            WriteKind::Read,
            h.rhs[i].clone(),
            h.rhs[i].clone(),
            rd,
        );
        send_cell(
            b,
            h.step.clone(),
            constant::<AB>((5 + i) as u32),
            h.dst.cell::<AB>(i),
            WriteKind::SubWrite,
            h.lhs[i].clone(),
            h.out[i].clone(),
            wr,
        );
    }
    for (i, j) in [(0, 0), (0, 1), (4, 2), (4, 3)] {
        b.assert_zero(h.half[0].clone() * (h.out[i][j].clone() - h.lhs[i][j].clone()));
    }
}

pub(super) fn call(
    step: u32,
    code: SyscallCode,
    immediate: u16,
    dst: u64,
    src: u64,
    read: &mut impl FnMut(u64) -> u64,
) -> Result<fixed::Call, &'static str> {
    if immediate != 0 || !(dst | src).is_multiple_of(4) {
        return Err("invalid MUL_LO arguments");
    }
    for p in [dst, src] {
        span::check_span(p, 32)?;
    }
    let snapshot = |p: u64, rd: &mut dyn FnMut(u64) -> u64| {
        let mut cells = [0u64; 5];
        let n = 4 + usize::from(p & 4 != 0);
        for (i, c) in cells[..n].iter_mut().enumerate() {
            *c = rd((p & !7) + 8 * i as u64);
        }
        let words: [u32; 8] = core::array::from_fn(|i| {
            let i = i + usize::from(p & 4 != 0);
            (cells[i / 2] >> (32 * (i % 2))) as u32
        });
        (cells, words, n)
    };
    let (rhs, y, ny) = snapshot(src, read);
    let (lhs, x, nx) = snapshot(dst, read);
    let mut words = [0; 17];
    words[..8].copy_from_slice(&y);
    words[9..].copy_from_slice(&x);
    let (out, _) = mul_output(&words);
    let kind =
        if short_mul_operand(&x, &y).is_some() { Kind::ShortMulLo } else { Kind::Uint256MulLo };
    let mut after = lhs;
    for (i, v) in out.into_iter().enumerate() {
        let j = i + 2 * usize::from(dst & 4 != 0);
        let shift = 16 * (j % 4);
        after[j / 4] = (after[j / 4] & !(0xffffu64 << shift)) | (u64::from(v) << shift);
    }
    let mut effects = Vec::with_capacity(nx + ny);
    for i in 0..ny {
        effects.push(CellEffect {
            step,
            site: i as u16,
            address: (src & !7) + 8 * i as u64,
            write_kind: WriteKind::Read,
            before: rhs[i],
            after: rhs[i],
        });
    }
    for i in 0..nx {
        effects.push(CellEffect {
            step,
            site: (5 + i) as u16,
            address: (dst & !7) + 8 * i as u64,
            write_kind: WriteKind::SubWrite,
            before: lhs[i],
            after: after[i],
        });
    }
    Ok(fixed::Call { kind, code, step, immediate, dst, src, words: words.to_vec(), effects })
}

pub(super) fn packed_widths(kind: Kind) -> Vec<u8> {
    let mut widths = vec![2; width(kind)];
    let (head, body) = widths.split_at_mut(size_of::<Header<u8>>());
    let h: &mut Header<u8> = head.borrow_mut();
    h.active = 1;
    h.half.fill(1);
    if kind == Kind::ShortMulLo {
        let r: &mut Scalar<u8> = body.borrow_mut();
        r.scalar = 1;
        r.lhs_scalar = 1;
    } else {
        let r: &mut Mul<u8> = body.borrow_mut();
        r.x.fill(1);
        r.y.fill(1);
    }
    widths
}

pub(super) fn fill(row: &mut [F], c: &fixed::Call, bytes: &mut ByteCounts) {
    let (head, body) = row.split_at_mut(size_of::<Header<u8>>());
    let h: &mut Header<F> = head.borrow_mut();
    h.active = F::one();
    h.step = limbs(c.step.into());
    h.dst.fill(c.dst & !7, bytes);
    h.src.fill(c.src & !7, bytes);
    h.half = [c.dst, c.src].map(|p| F::from_bool(p & 4 != 0));
    for e in &c.effects {
        let i = usize::from(e.site);
        if i < 5 {
            h.rhs[i] = limbs(e.before);
        } else {
            h.lhs[i - 5] = limbs(e.before);
            h.out[i - 5] = limbs(e.after);
        }
    }
    let words: &[u32; 17] = c.words.as_slice().try_into().unwrap();
    let (result, carry) = mul_output(words);
    let (x, y) = (&words[9..], &words[..8]);
    if c.kind == Kind::ShortMulLo {
        let r: &mut Scalar<F> = body.borrow_mut();
        let split = |v: &[u32]| {
            core::array::from_fn(|i| F::from_canonical_u16((v[i / 2] >> (16 * (i % 2))) as u16))
        };
        let (left, k) = short_mul_operand(x, y).expect("short operand");
        r.x = split(x);
        r.y = split(y);
        r.result = result.map(F::from_canonical_u16);
        r.lhs_scalar = F::from_bool(left);
        r.scalar = F::from_canonical_u32(k);
    } else {
        let r: &mut Mul<F> = body.borrow_mut();
        for (arr, v) in [(&mut r.x, x), (&mut r.y, y)] {
            let bs = abi::consts::words_to_bytes_le::<32>(v);
            bytes.add_u8_range_checks(&bs);
            *arr = bs.map(F::from_canonical_u8);
        }
        r.result = result.map(F::from_canonical_u16);
        r.carry = carry.map(F::from_canonical_u16);
        bytes.add_u16_range_checks(&result);
        for v in carry {
            bytes.add_bit_range_check(v, 13);
        }
    }
}
