//! Division and projected remainder share the same integer relation.
use super::*;
use crate::bytes::air::{slice_u8_range_precompute_lc, u16_range_precompute_lc};
use crate::precompiles::direct::fixed256::aligned::divrem::{
    eval_product, populate_carries, split,
};

#[derive(AlignedBorrow)]
#[repr(C)]
struct Values<T> {
    x: [T; 32],
    y: [T; 32],
    quotient: [T; 32],
    remainder: [T; 32],
    carry: [T; 16],
    difference: T,
    highest: [T; 15],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Full<T> {
    addmod: T,
    modulus: [T; 32],
    slot: T,
    next: BlockAddress<T>,
    carry: [T; 2],
    different: [T; 3],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Projection<T> {
    dst_is_dividend: T,
    want_remainder: T,
    output: [T; 16],
}

pub(super) fn width(kind: Kind) -> usize {
    size_of::<Header<u8>>()
        + size_of::<Values<u8>>()
        + if kind == Kind::ProjectedDivRem {
            size_of::<Projection<u8>>()
        } else {
            size_of::<Full<u8>>()
        }
}

fn ranges<AB: NativeAirBuilder>(b: &mut AB, v: &[AB::VarMaybeExt; 32], active: &AB::VarMaybeExt) {
    slice_u8_range_precompute_lc(b, v);
    crate::bytes::air::slice_u8_range_lookup(b, active.clone(), v.len() / 2);
}

fn limb<AB: NativeAirBuilder>(v: &[AB::VarMaybeExt], i: usize) -> AB::VarMaybeExt {
    v[2 * i].clone() + constant::<AB>(256) * v[2 * i + 1].clone()
}

pub(super) fn build<AB: NativeAirBuilder<F = F>>(b: &mut AB, kind: Kind) {
    let cols = b.main().to_vec();
    let (head, body) = cols.split_at(size_of::<Header<u8>>());
    let h: &Header<_> = head.borrow();
    let (cert, extra) = body.split_at(size_of::<Values<u8>>());
    let v: &Values<_> = cert.borrow();
    let active = h.active.clone();
    for bytes in [&v.x, &v.y, &v.quotient, &v.remainder] {
        ranges(b, bytes, &active);
    }
    for c in &v.carry {
        bit_range_precompute_lc(b, c.clone(), constant::<AB>(13));
        b.send(active.clone());
    }
    u16_range_precompute_lc(b, v.difference.clone());
    b.send(active.clone());
    let src = register::<AB>(h.src.cell::<AB>(0));
    let divcode = constant::<AB>(SyscallCode::UINT256_DIVREM as u32);
    let (modulus, expected) = if kind == Kind::ProjectedDivRem {
        let p: &Projection<_> = extra.borrow();
        span::boolean(b, p.dst_is_dividend.clone());
        span::boolean(b, p.want_remainder.clone());
        h.bind(
            b,
            divcode,
            AB::one_maybe()
                + constant::<AB>(2) * p.dst_is_dividend.clone()
                + p.want_remainder.clone(),
            src,
            active.clone(),
        );
        for i in 0..16 {
            let q = limb::<AB>(&v.quotient, i);
            b.assert_eq(
                p.output[i].clone(),
                q.clone() + p.want_remainder.clone() * (limb::<AB>(&v.remainder, i) - q),
            );
        }
        for i in 0..4 {
            // x is the previous destination, y is the other operand.
            let other = packed::<AB>(&v.y, i);
            send_cell(
                b,
                h.step.clone(),
                constant::<AB>(i as u32),
                h.src.cell::<AB>(i),
                WriteKind::Read,
                other.clone(),
                other,
                active.clone(),
            );
            send_cell(
                b,
                h.step.clone(),
                constant::<AB>(4 + i as u32),
                h.dst.cell::<AB>(i),
                WriteKind::SubWrite,
                packed::<AB>(&v.x, i),
                core::array::from_fn(|j| p.output[4 * i + j].clone()),
                active.clone(),
            );
        }
        (
            core::array::from_fn(|i| {
                v.x[i].clone() + p.dst_is_dividend.clone() * (v.y[i].clone() - v.x[i].clone())
            }),
            core::array::from_fn(|i| {
                let y = limb::<AB>(&v.y, i);
                y.clone() + p.dst_is_dividend.clone() * (limb::<AB>(&v.x, i) - y)
            }),
        )
    } else {
        let f: &Full<_> = extra.borrow();
        let add = f.addmod.clone();
        let div = active.clone() - add.clone();
        b.assert_zero(add.clone() * (add.clone() - active.clone()));
        let code = divcode
            + constant::<AB>(
                SyscallCode::UINT256_ADDMOD as u32 - SyscallCode::UINT256_DIVREM as u32,
            ) * add.clone();
        h.bind(b, code, AB::zero_maybe(), src, active.clone());
        ranges(b, &f.modulus, &active);
        bit_range_precompute_lc(b, f.slot.clone(), constant::<AB>(14));
        b.send(active.clone());
        b.assert_zero(div.clone() * (h.dst.block_lo.clone() - constant::<AB>(2) * f.slot.clone()));
        let upper = f.modulus[1..].iter().cloned().sum::<AB::VarMaybeExt>();
        // The 32 range-checked modulus bytes sum to at most 8160.
        b.assert_zero(div.clone() * (f.modulus[0].clone() + upper.clone()));
        b.assert_zero(
            add.clone()
                * (f.modulus[0].clone() + constant::<AB>(2) * upper
                    - constant::<AB>(2)
                    - f.slot.clone()),
        );
        for c in &f.carry {
            span::boolean(b, c.clone());
        }
        f.next.eval(b, active.clone());
        let radix = constant::<AB>(65536);
        let a = h.dst.cell::<AB>(0);
        let s = h.src.cell::<AB>(0);
        let n = f.next.cell::<AB>(0);
        for i in 0..3 {
            let current = a[i].clone() * div.clone() + s[i].clone() * add.clone();
            let incoming =
                if i == 0 { constant::<AB>(32) * active.clone() } else { f.carry[i - 1].clone() };
            let outgoing = f.carry.get(i).cloned().unwrap_or_else(AB::zero_maybe);
            b.assert_eq(n[i].clone(), current + incoming - radix.clone() * outgoing);
        }
        let other =
            core::array::from_fn(|i| s[i].clone() * div.clone() + a[i].clone() * add.clone());
        distinct(b, n, other, &f.different, active.clone());
        for i in 0..4 {
            let y = packed::<AB>(&v.y, i);
            let x = packed::<AB>(&v.x, i);
            let q = packed::<AB>(&v.quotient, i);
            let r = packed::<AB>(&v.remainder, i);
            let m = packed::<AB>(&f.modulus, i);
            let site = |j| constant::<AB>((j + i) as u32);
            send_cell(
                b,
                h.step.clone(),
                site(0),
                h.src.cell::<AB>(i),
                WriteKind::Read,
                y.clone(),
                y,
                active.clone(),
            );
            send_cell(
                b,
                h.step.clone(),
                site(4),
                h.dst.cell::<AB>(i),
                WriteKind::SubWrite,
                x.clone(),
                q,
                div.clone(),
            );
            send_cell(
                b,
                h.step.clone(),
                site(4),
                f.next.cell::<AB>(i),
                WriteKind::Read,
                x.clone(),
                x,
                add.clone(),
            );
            send_cell(
                b,
                h.step.clone(),
                site(8),
                f.next.cell::<AB>(i),
                WriteKind::FullOverwrite,
                core::array::from_fn(|_| AB::zero_maybe()),
                r.clone(),
                div.clone(),
            );
            send_cell(
                b,
                h.step.clone(),
                site(8),
                h.dst.cell::<AB>(i),
                WriteKind::SubWrite,
                m,
                r,
                add.clone(),
            );
        }
        (
            core::array::from_fn(|i| div.clone() * v.y[i].clone() + f.modulus[i].clone()),
            core::array::from_fn(|i| limb::<AB>(&v.x, i) + add.clone() * limb::<AB>(&v.y, i)),
        )
    };
    eval_product(b, active.clone(), &modulus, &expected, &v.quotient, &v.remainder, &v.carry);
    // A single selected limb proves m > r. All higher limbs must
    // agree, including on the projected path where m has degree two.
    let mut remaining = active.clone();
    let mut chosen = AB::zero_maybe();
    for i in (0..16).rev() {
        let flag = if i == 0 { remaining.clone() } else { v.highest[i - 1].clone() };
        span::boolean(b, flag.clone());
        let d = limb::<AB>(&modulus, i) - limb::<AB>(&v.remainder, i);
        chosen += flag.clone() * d.clone();
        if i > 0 {
            remaining -= flag;
            b.assert_zero(remaining.clone() * d);
        }
    }
    b.assert_eq(chosen, v.difference.clone() + active);
}

pub(super) fn full_widths(rest: &mut [u8]) {
    let (values, extra) = rest.split_at_mut(size_of::<Values<u8>>());
    let v: &mut Values<u8> = values.borrow_mut();
    v.carry.fill(2);
    v.difference = 2;
    let f: &mut Full<u8> = extra.borrow_mut();
    f.slot = 2;
    f.next.block_lo = 2;
    f.next.upper.fill(2);
    f.different.fill(4);
}

pub(super) fn projection_widths(rest: &mut [u8]) {
    let (values, extra) = rest.split_at_mut(size_of::<Values<u8>>());
    let v: &mut Values<u8> = values.borrow_mut();
    v.carry.fill(2);
    v.difference = 2;
    let p: &mut Projection<u8> = extra.borrow_mut();
    p.output.fill(2);
}

pub(super) fn fill(main: &mut [F], call: &Call, bytes: &mut ByteCounts) {
    let (header, rest) = main.split_at_mut(size_of::<Header<u8>>());
    let h: &mut Header<F> = header.borrow_mut();
    h.fill(call, true, bytes);
    let (values, extra) = rest.split_at_mut(size_of::<Values<u8>>());
    let v: &mut Values<F> = values.borrow_mut();
    let [x, y, m, q, r] = call.words.as_chunks::<8>().0 else { unreachable!("division witness") };
    let [x, y, m, q, r] = [x, y, m, q, r].map(split);
    for (data, slot) in
        [(&x, &mut v.x), (&y, &mut v.y), (&q, &mut v.quotient), (&r, &mut v.remainder)]
    {
        *slot = data.map(F::from_canonical_u8);
        bytes.add_u8_range_checks(data);
    }
    let add = call.code == SyscallCode::UINT256_ADDMOD;
    let mut modulus = if add { &m } else { &y };
    let mut dividend = &x;
    let half = |data: &[u8; 32], i: usize| u16::from_le_bytes([data[2 * i], data[2 * i + 1]]);
    if call.kind == Kind::ProjectedDivRem {
        let p: &mut Projection<F> = extra.borrow_mut();
        let mode = DivRemProjection::decode(call.immediate).expect("projected division mode");
        p.dst_is_dividend = F::from_bool(mode.dst_is_dividend);
        p.want_remainder = F::from_bool(mode.remainder);
        if !mode.dst_is_dividend {
            modulus = &x;
            dividend = &y;
        }
        p.output = core::array::from_fn(|i| {
            F::from_canonical_u16(half(if mode.remainder { &r } else { &q }, i))
        });
    } else {
        let f: &mut Full<F> = extra.borrow_mut();
        let (base, other) = if add { (call.src, call.dst) } else { (call.dst, call.src) };
        let next = base + 32;
        f.next.fill(next, bytes);
        f.different = difference(next, other);
        f.carry = core::array::from_fn(|i| {
            F::from_bool((base >> (16 * (i + 1))) != (next >> (16 * (i + 1))))
        });
        f.addmod = F::from_bool(add);
        f.modulus = m.map(F::from_canonical_u8);
        bytes.add_u8_range_checks(&m);
        let slot = if add {
            u16::from(m[0]) + 2 * m[1..].iter().copied().map(u16::from).sum::<u16>() - 2
        } else {
            (call.dst as u16) >> 6
        };
        f.slot = F::from_canonical_u16(slot);
        bytes.add_bit_range_check(slot, 14);
    }
    let expected = core::array::from_fn(|i| {
        i32::from(half(dividend, i)) + i32::from(add) * i32::from(half(&y, i))
    });
    populate_carries(&q, &r, modulus, &expected, &mut v.carry, bytes);
    let index = (0..16).rev().find(|&i| half(modulus, i) != half(&r, i)).unwrap_or(0);
    if index > 0 {
        v.highest[index - 1] = F::one();
    }
    let difference = half(modulus, index).wrapping_sub(half(&r, index)).wrapping_sub(1);
    v.difference = F::from_canonical_u16(difference);
    bytes.add_u16_range_check(difference);
}

#[cfg(test)]
#[test]
fn reject_wide_division_overflow() {
    use crate::numeric::{fixed, Kernel, NumericAir};
    use p3_field::AbstractExtensionField;
    use prover_core::{engine::raw::HostTrace, ir::program::Source, Challenge as E, Chip};
    let kind = Kind::Uint256DivRem;
    let chip = Chip::<_, F>::new_terminal(NumericAir::Kernel(Kernel(kind)));
    let p = chip.terminal_program();
    let src = 0x2_0000_0000;
    let call = Call::new(65536, SyscallCode::UINT256_DIVREM, 0, 0x1_ffff_ffc0, src, |addr| {
        if addr == src + 24 {
            1u64 << 56
        } else {
            0
        }
    })
    .unwrap();
    let (HostTrace::Compressed(t), _) = fixed::trace(kind, &[call]).unwrap() else { panic!() };
    let mut v = Vec::new();
    let mut valid = |row: &[F]| {
        p.evaluate(
            |s| match s {
                Source::Main(i) => E::from_base(row[i]),
                _ => unreachable!(),
            },
            |_| E::two(),
            &mut v,
        );
        p.gates.iter().all(|&g| v[g] == E::zero())
    };
    let row = &t.main.values[..p.main_width];
    assert!(valid(row));
    let start = size_of::<Header<u8>>();
    for i in 1..32 {
        // q=256^i and m=2^248. Every low-half equation still holds.
        let mut bad = row.to_vec();
        bad[start + core::mem::offset_of!(Values<u8>, quotient) + i] = F::one();
        assert!(!valid(&bad), "q byte {i}");
    }
    for i in 0..16 {
        let mut bad = row.to_vec();
        bad[start + core::mem::offset_of!(Values<u8>, difference) + i] += F::one();
        assert!(!valid(&bad), "comparison {i}");
    }
}
