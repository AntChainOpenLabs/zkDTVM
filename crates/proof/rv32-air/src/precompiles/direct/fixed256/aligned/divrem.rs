//! Exact integer division and modular addition on aligned 256-bit words.
use super::{binary, c, populate_address, relations, AlignedHeader, Event, WriteKind, F};
use crate::bytes::air::{bit_range_precompute_lc, u16_range_precompute_lc};
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::NativeAirBuilder;
use rv32::{byte::ByteRecord, syscalls::SyscallCode};

pub(crate) mod projected;

#[derive(AlignedBorrow)]
#[repr(C)]
struct Row<T> {
    header: AlignedHeader<T>,
    dst_slot: T,
    disjoint_remainder: T,
    addmod: T,
    second_quotient: T,
    second_high: T,
    src_page_carry: T,
    dividend: [T; 32],
    divisor: [T; 32],
    modulus: [T; 32],
    quotient: [T; 32],
    remainder: [T; 32],
    second_after: [T; 16],
    carry: [T; 31],
    difference: [T; 16],
    borrow: [T; 16],
}

pub(crate) const WIDTH: usize = size_of::<Row<u8>>();
const _: () = assert!(WIDTH == 255);
const SITES: usize = 1 + 10 + 5 * 16 + 3 * 8 + 31 + 16;

pub(crate) fn widths() -> Vec<u8> {
    let mut widths = vec![2; WIDTH];
    widths[0] = 1;
    for offset in [
        offset_of!(AlignedHeader<u8>, dst) + 2,
        offset_of!(AlignedHeader<u8>, src) + 2,
        offset_of!(AlignedHeader<u8>, disjoint),
        offset_of!(Row<u8>, disjoint_remainder),
    ] {
        widths[offset] = 4;
    }
    widths[offset_of!(Row<u8>, addmod)] = 1;
    widths[offset_of!(Row<u8>, src_page_carry)..offset_of!(Row<u8>, second_after)].fill(1);
    widths[offset_of!(Row<u8>, borrow)..].fill(1);
    widths
}

pub(crate) fn precompute<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let r: &Row<AB::VarMaybeExt> = main.borrow();
    let h = &r.header;
    let dst = h.dst.limbs::<AB>(0);
    let src = h.src.limbs::<AB>(0);
    let div = h.active.clone() - r.addmod.clone();
    let code = c::<AB>(SyscallCode::UINT256_DIVREM as u32)
        + c::<AB>(SyscallCode::UINT256_ADDMOD as u32 - SyscallCode::UINT256_DIVREM as u32)
            * r.addmod.clone();
    let z = AB::zero_maybe();
    b.retain_request_lookup(
        c::<AB>(relations::Relation::NumericCall as u32),
        [
            h.step[0].clone(),
            h.step[1].clone(),
            code.clone(),
            z.clone(),
            dst[0].clone(),
            dst[1].clone(),
            src[0].clone(),
            src[1].clone(),
            code,
            z.clone(),
        ],
    );
    bit_range_precompute_lc(b, r.dst_slot.clone(), c::<AB>(14));
    for address in [&h.dst, &h.src] {
        bit_range_precompute_lc(b, address.quotient.clone(), c::<AB>(11));
        bit_range_precompute_lc(b, address.high.clone(), c::<AB>(15));
        bit_range_precompute_lc(b, address.high.clone() + c::<AB>(256), c::<AB>(15));
    }
    bit_range_precompute_lc(b, r.second_quotient.clone(), c::<AB>(11));
    bit_range_precompute_lc(b, r.second_high.clone(), c::<AB>(15));
    bit_range_precompute_lc(b, r.second_high.clone() + c::<AB>(256), c::<AB>(15));
    for limbs in [&r.dividend, &r.divisor, &r.modulus, &r.quotient, &r.remainder] {
        super::super::range_bytes(b, limbs);
    }
    for i in 0..8 {
        let word = |values: &[AB::VarMaybeExt]| super::super::word::<AB>(&values[4 * i..4 * i + 4]);
        let y = word(&r.divisor);
        let second = [
            c::<AB>(32) * r.second_quotient.clone() + c::<AB>(4 * i as u32),
            r.second_high.clone(),
        ];
        let third = h.dst.limbs::<AB>(i);
        let output = [third[0].clone() + c::<AB>(32) * div.clone(), third[1].clone()];
        for ([lo, hi], site, kind, before, after) in [
            (h.src.limbs::<AB>(i), i, c::<AB>(WriteKind::Read as u32), y.clone(), y),
            (
                second,
                8 + i,
                c::<AB>(WriteKind::SubWrite as u32) * div.clone()
                    + c::<AB>(WriteKind::Read as u32) * r.addmod.clone(),
                word(&r.dividend),
                [r.second_after[2 * i].clone(), r.second_after[2 * i + 1].clone()],
            ),
            (
                output,
                16 + i,
                c::<AB>(WriteKind::FullOverwrite as u32) * div.clone()
                    + c::<AB>(WriteKind::SubWrite as u32) * r.addmod.clone(),
                word(&r.modulus),
                word(&r.remainder),
            ),
        ] {
            b.retain_request_lookup(
                c::<AB>(relations::Relation::RamEffect as u32),
                [
                    h.step[0].clone(),
                    h.step[1].clone(),
                    c::<AB>(site as u32),
                    lo,
                    hi,
                    kind,
                    before[0].clone(),
                    before[1].clone(),
                    after[0].clone(),
                    after[1].clone(),
                ],
            );
        }
    }
    for carry in &r.carry {
        bit_range_precompute_lc(b, carry.clone(), c::<AB>(13));
    }
    for difference in &r.difference {
        u16_range_precompute_lc(b, difference.clone());
    }
}

pub(crate) fn lookup<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let active = main[0].clone();
    b.recv(active.clone());
    for _ in 1..SITES {
        b.send(active.clone());
    }
}

pub(crate) fn eval<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let r: &Row<AB::VarMaybeExt> = main.borrow();
    let h = &r.header;
    let active = h.active.clone();
    binary(b, active.clone());
    let add = r.addmod.clone();
    let div = active.clone() - add.clone();
    b.assert_zero(add.clone() * (active.clone() - add.clone()));
    b.assert_zero(div.clone() * (h.dst.quotient.clone() - c::<AB>(2) * r.dst_slot.clone()));
    let page = r.src_page_carry.clone();
    b.assert_zero(page.clone() * (add.clone() - page.clone()));
    b.assert_eq(
        r.second_quotient.clone(),
        div.clone() * h.dst.quotient.clone()
            + add.clone() * (h.src.quotient.clone() + AB::one_maybe())
            - c::<AB>(2048) * page.clone(),
    );
    b.assert_eq(
        r.second_high.clone(),
        div.clone() * h.dst.high.clone() + add.clone() * h.src.high.clone() + page,
    );
    let dst = h.dst.block::<AB>();
    let src = h.src.block::<AB>();
    b.assert_eq(dst.clone() * h.dst.inverse.clone(), active.clone());
    b.assert_eq(src.clone() * h.src.inverse.clone(), active.clone());
    let distance = src - dst;
    b.assert_eq(distance.clone() * h.disjoint.clone(), active.clone());
    b.assert_eq(
        ((div.clone() - add.clone()) * distance - active.clone()) * r.disjoint_remainder.clone(),
        active.clone(),
    );

    let modulus: [AB::VarMaybeExt; 32] = core::array::from_fn(|i| {
        b.assert_zero(div.clone() * r.modulus[i].clone());
        div.clone() * r.divisor[i].clone() + r.modulus[i].clone()
    });
    // ADDMOD needs a modulus of at least two. Its alignment slot can certify
    // this using the already range-checked bytes without adding a column.
    let upper = r.modulus[1..].iter().cloned().sum::<AB::VarMaybeExt>();
    b.assert_zero(
        add.clone() * (r.modulus[0].clone() + c::<AB>(2) * upper - c::<AB>(2) - r.dst_slot.clone()),
    );
    let limb = |values: &[AB::VarMaybeExt; 32], i: usize| {
        values[2 * i].clone() + c::<AB>(256) * values[2 * i + 1].clone()
    };
    for (i, after) in r.second_after.iter().enumerate() {
        b.assert_eq(
            after.clone(),
            div.clone() * limb(&r.quotient, i) + add.clone() * limb(&r.dividend, i),
        );
    }

    let expected =
        std::array::from_fn(|i| limb(&r.dividend, i) + add.clone() * limb(&r.divisor, i));
    eval_relation(
        b,
        active,
        &modulus,
        &expected,
        &r.quotient,
        &r.remainder,
        &r.carry,
        &r.difference,
        &r.borrow,
    );
}

fn eval_relation<AB: NativeAirBuilder>(
    b: &mut AB,
    active: AB::VarMaybeExt,
    modulus: &[AB::VarMaybeExt; 32],
    expected: &[AB::VarMaybeExt; 16],
    quotient: &[AB::VarMaybeExt; 32],
    remainder: &[AB::VarMaybeExt; 32],
    carries: &[AB::VarMaybeExt; 31],
    difference: &[AB::VarMaybeExt; 16],
    borrows: &[AB::VarMaybeExt; 16],
) {
    let limb = |values: &[AB::VarMaybeExt; 32], i: usize| {
        values[2 * i].clone() + c::<AB>(256) * values[2 * i + 1].clone()
    };
    // Fold pairs of byte diagonals into radix-65536 limbs. Factor each
    // quotient byte once across the two diagonals to bound live field values.
    // Each diagonal has at most 32 byte products and each carry is 13 bits.
    // The combined equality therefore cannot wrap the field.
    let mut previous = active.clone();
    for i in 0usize..32 {
        let byte = 2 * i;
        let product = (byte.saturating_sub(31)..=(byte + 1).min(31))
            .map(|j| {
                let lower = byte.checked_sub(j).map_or_else(AB::zero_maybe, |k| modulus[k].clone());
                let upper = modulus.get(byte + 1 - j).cloned().unwrap_or_else(AB::zero_maybe);
                quotient[j].clone() * (lower + c::<AB>(256) * upper)
            })
            .sum::<AB::VarMaybeExt>();
        let (addend, expected) = if i < 16 {
            (limb(remainder, i), expected[i].clone())
        } else {
            (AB::zero_maybe(), AB::zero_maybe())
        };
        let carry = carries.get(i).cloned().unwrap_or_else(|| active.clone());
        b.assert_eq(
            product + addend + previous - active.clone(),
            expected + c::<AB>(65536) * (carry.clone() - active.clone()),
        );
        previous = carry;
    }

    // The final borrow is one, proving r<y and thereby y!=0.
    let mut previous = AB::zero_maybe();
    for i in 0..16 {
        let borrow = borrows[i].clone();
        binary(b, borrow.clone());
        b.assert_eq(
            limb(modulus, i) + difference[i].clone() + previous,
            limb(remainder, i) + c::<AB>(65536) * borrow.clone(),
        );
        previous = borrow;
    }
    b.assert_eq(previous, active);
}

pub(crate) fn populate(
    main: &mut [F],
    ev: &Event,
    words: &[[u32; 8]; 5],
    bytes: &mut impl ByteRecord,
) {
    let r: &mut Row<F> = main.borrow_mut();
    let [x, y, m, quotient, remainder] = words;
    let add = ev.code == SyscallCode::UINT256_ADDMOD;
    let dst = F::from_canonical_u32(ev.arg0 >> 5);
    let src = F::from_canonical_u32(ev.arg1 >> 5);
    r.header = AlignedHeader {
        active: F::one(),
        step: [
            F::from_canonical_u16(ev.step as u16),
            F::from_canonical_u16((ev.step >> 16) as u16),
        ],
        dst: populate_address(ev.arg0, bytes),
        src: populate_address(ev.arg1, bytes),
        disjoint: (src - dst).inverse(),
    };
    let distance = if add { dst - src } else { src - dst };
    r.disjoint_remainder = (distance - F::one()).inverse();
    r.addmod = F::from_bool(add);
    let second = if add { ev.arg1 + 32 } else { ev.arg0 };
    let second_q = (second as u16) >> 5;
    let second_hi = (second >> 16) as u16;
    r.second_quotient = F::from_canonical_u16(second_q);
    r.second_high = F::from_canonical_u16(second_hi);
    r.src_page_carry = F::from_bool(add && (ev.arg1 >> 16 != second >> 16));
    bytes.add_bit_range_check(second_q, 11);
    bytes.add_bit_range_check(second_hi, 15);
    bytes.add_bit_range_check(second_hi + 256, 15);
    let (x, y, m, q, rem) = (split(x), split(y), split(m), split(quotient), split(remainder));
    let slot = if add {
        u16::from(m[0]) + 2 * m[1..].iter().copied().map(u16::from).sum::<u16>() - 2
    } else {
        (ev.arg0 as u16) >> 6
    };
    r.dst_slot = F::from_canonical_u16(slot);
    bytes.add_bit_range_check(slot, 14);
    for (out, values) in [
        (&mut r.dividend, &x),
        (&mut r.divisor, &y),
        (&mut r.modulus, &m),
        (&mut r.quotient, &q),
        (&mut r.remainder, &rem),
    ] {
        *out = values.map(F::from_canonical_u8);
        bytes.add_u8_range_checks(values);
    }
    let limb = |values: &[u8; 32], i: usize| u16::from_le_bytes([values[2 * i], values[2 * i + 1]]);
    for (i, value) in r.second_after.iter_mut().enumerate() {
        *value = F::from_canonical_u16(limb(if add { &x } else { &q }, i));
    }
    let modulus = if add { &m } else { &y };
    let expected =
        std::array::from_fn(|i| i32::from(limb(&x, i)) + i32::from(add) * i32::from(limb(&y, i)));
    populate_cert(
        &q,
        &rem,
        modulus,
        &expected,
        &mut r.carry,
        &mut r.difference,
        &mut r.borrow,
        bytes,
    );
}

fn split(words: &[u32; 8]) -> [u8; 32] {
    std::array::from_fn(|i| (words[i / 4] >> (8 * (i % 4))) as u8)
}

fn populate_cert(
    q: &[u8; 32],
    rem: &[u8; 32],
    modulus: &[u8; 32],
    expected: &[i32; 16],
    carries: &mut [F; 31],
    differences: &mut [F; 16],
    borrows: &mut [F; 16],
    bytes: &mut impl ByteRecord,
) {
    let limb = |values: &[u8; 32], i: usize| u16::from_le_bytes([values[2 * i], values[2 * i + 1]]);
    let mut carry = 0i32;
    let diagonal = |i: usize| {
        (i.saturating_sub(31)..=i.min(31))
            .map(|j| i32::from(q[j]) * i32::from(modulus[i - j]))
            .sum::<i32>()
    };
    for (i, out) in carries.iter_mut().enumerate() {
        let product = diagonal(2 * i) + 256 * diagonal(2 * i + 1);
        let (addend, expected) =
            if i < 16 { (i32::from(limb(rem, i)), expected[i]) } else { (0, 0) };
        carry = (product + addend + carry - expected) >> 16;
        *out = F::from_canonical_u16((carry + 1) as u16);
        bytes.add_bit_range_check((carry + 1) as u16, 13);
    }
    let mut borrow = 0i32;
    for i in 0..16 {
        let difference = i32::from(limb(rem, i)) - i32::from(limb(modulus, i)) - borrow;
        borrow = i32::from(difference < 0);
        differences[i] = F::from_canonical_u16(difference as u16);
        borrows[i] = F::from_bool(borrow != 0);
        bytes.add_u16_range_check(difference as u16);
    }
}
