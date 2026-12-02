//! The projected DIVREM authenticates both input words and writes one result.
use super::{
    binary, c, eval_relation, populate_address, populate_cert, relations, split, AlignedHeader,
    Event, WriteKind, F,
};
use crate::{
    bytes::air::{bit_range_precompute_lc, u16_range_precompute_lc},
    precompiles::direct::fixed256::{range_bytes, word},
    ram::Effect,
};
use abi::syscalls::DivRemProjection;
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field, PrimeField32};
use prover_core::ir::air::NativeAirBuilder;
use rv32::{byte::ByteRecord, syscalls::SyscallCode};

#[derive(AlignedBorrow)]
#[repr(C)]
struct Row<T> {
    header: AlignedHeader<T>,
    dst_is_dividend: T,
    want_remainder: T,
    other: [T; 32],
    previous_dst: [T; 32],
    quotient: [T; 32],
    remainder: [T; 32],
    writeback: [T; 16],
    carry: [T; 31],
    difference: [T; 16],
    borrow: [T; 16],
}

pub(crate) const WIDTH: usize = size_of::<Row<u8>>();

pub(crate) fn widths() -> Vec<u8> {
    let mut widths = vec![2; WIDTH];
    widths[0] = 1;
    for offset in [
        offset_of!(AlignedHeader<u8>, dst) + 2,
        offset_of!(AlignedHeader<u8>, src) + 2,
        offset_of!(AlignedHeader<u8>, disjoint),
    ] {
        widths[offset] = 4;
    }
    widths[offset_of!(Row<u8>, dst_is_dividend)..offset_of!(Row<u8>, writeback)].fill(1);
    widths[offset_of!(Row<u8>, borrow)..].fill(1);
    widths
}

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let row: &Row<_> = main.as_slice().borrow();
    let h = &row.header;
    let active = h.active.clone();
    binary(b, active.clone());
    binary(b, row.dst_is_dividend.clone());
    binary(b, row.want_remainder.clone());

    let mode =
        AB::one_maybe() + c::<AB>(2) * row.dst_is_dividend.clone() + row.want_remainder.clone();
    let code = c::<AB>(SyscallCode::UINT256_DIVREM as u32);
    let dst = h.dst.limbs::<AB>(0);
    let src = h.src.limbs::<AB>(0);
    b.retain_request_lookup(
        c::<AB>(relations::Relation::NumericCall as u32),
        [
            h.step[0].clone(),
            h.step[1].clone(),
            code.clone(),
            mode.clone(),
            dst[0].clone(),
            dst[1].clone(),
            src[0].clone(),
            src[1].clone(),
            code,
            mode,
        ],
    );
    b.recv(active.clone());

    for address in [&h.dst, &h.src] {
        bit_range_precompute_lc(b, address.quotient.clone(), c::<AB>(11));
        bit_range_precompute_lc(b, address.high.clone(), c::<AB>(15));
        bit_range_precompute_lc(b, address.high.clone() + c::<AB>(256), c::<AB>(15));
        for _ in 0..3 {
            b.send(active.clone());
        }
        b.assert_eq(address.block::<AB>() * address.inverse.clone(), active.clone());
    }
    b.assert_eq((h.src.block::<AB>() - h.dst.block::<AB>()) * h.disjoint.clone(), active.clone());

    for input in [&row.other, &row.previous_dst, &row.quotient, &row.remainder] {
        range_bytes(b, input);
        for _ in 0..16 {
            b.send(active.clone());
        }
    }
    for i in 0..8 {
        let limbs = |values: &[AB::VarMaybeExt]| word::<AB>(&values[4 * i..4 * i + 4]);
        let src = limbs(&row.other);
        let prior = limbs(&row.previous_dst);
        let output = [row.writeback[2 * i].clone(), row.writeback[2 * i + 1].clone()];
        for ([lo, hi], site, kind, before, after) in [
            (h.src.limbs::<AB>(i), i, WriteKind::Read, src.clone(), src),
            (h.dst.limbs::<AB>(i), 8 + i, WriteKind::SubWrite, prior, output),
        ] {
            b.retain_request_lookup(
                c::<AB>(relations::Relation::RamEffect as u32),
                [
                    h.step[0].clone(),
                    h.step[1].clone(),
                    c::<AB>(site as u32),
                    lo,
                    hi,
                    c::<AB>(kind as u32),
                    before[0].clone(),
                    before[1].clone(),
                    after[0].clone(),
                    after[1].clone(),
                ],
            );
            b.send(active.clone());
        }
    }
    for carry in &row.carry {
        bit_range_precompute_lc(b, carry.clone(), c::<AB>(13));
        b.send(active.clone());
    }
    for difference in &row.difference {
        u16_range_precompute_lc(b, difference.clone());
        b.send(active.clone());
    }

    let limb = |input: &[AB::VarMaybeExt; 32], i: usize| {
        input[2 * i].clone() + c::<AB>(256) * input[2 * i + 1].clone()
    };
    let modulus = std::array::from_fn(|i| {
        row.previous_dst[i].clone()
            + row.dst_is_dividend.clone() * (row.other[i].clone() - row.previous_dst[i].clone())
    });
    let expected = std::array::from_fn(|i| {
        let other = limb(&row.other, i);
        other.clone() + row.dst_is_dividend.clone() * (limb(&row.previous_dst, i) - other)
    });
    for (i, result) in row.writeback.iter().enumerate() {
        let quotient = limb(&row.quotient, i);
        let remainder = limb(&row.remainder, i);
        b.assert_eq(
            result.clone(),
            quotient.clone() + row.want_remainder.clone() * (remainder - quotient),
        );
    }
    eval_relation(
        b,
        active,
        &modulus,
        &expected,
        &row.quotient,
        &row.remainder,
        &row.carry,
        &row.difference,
        &row.borrow,
    );
}

pub(crate) fn populate(main: &mut [F], ev: &Event, bytes: &mut impl ByteRecord) {
    let row: &mut Row<_> = main.borrow_mut();
    let mode = DivRemProjection::decode(ev.imm16).expect("projected DIVREM mode");
    let [other, old, quotient, remainder] = ev.words.as_chunks::<8>().0 else {
        unreachable!("projected DIVREM record");
    };
    let dst = F::from_canonical_u32(ev.arg0 >> 5);
    let src = F::from_canonical_u32(ev.arg1 >> 5);
    row.header = AlignedHeader {
        active: F::one(),
        step: [
            F::from_canonical_u16(ev.step as u16),
            F::from_canonical_u16((ev.step >> 16) as u16),
        ],
        dst: populate_address(ev.arg0, bytes),
        src: populate_address(ev.arg1, bytes),
        disjoint: (src - dst).inverse(),
    };
    row.dst_is_dividend = F::from_bool(mode.dst_is_dividend);
    row.want_remainder = F::from_bool(mode.remainder);
    let (other, old, quotient, remainder) =
        (split(other), split(old), split(quotient), split(remainder));
    for (target, source) in [
        (&mut row.other, &other),
        (&mut row.previous_dst, &old),
        (&mut row.quotient, &quotient),
        (&mut row.remainder, &remainder),
    ] {
        *target = source.map(F::from_canonical_u8);
        bytes.add_u8_range_checks(source);
    }
    let limb = |values: &[u8; 32], i| u16::from_le_bytes([values[2 * i], values[2 * i + 1]]);
    let (dividend, divisor) = if mode.dst_is_dividend { (&old, &other) } else { (&other, &old) };
    let output = if mode.remainder { &remainder } else { &quotient };
    row.writeback = std::array::from_fn(|i| F::from_canonical_u16(limb(output, i)));
    let expected = std::array::from_fn(|i| i32::from(limb(dividend, i)));
    populate_cert(
        &quotient,
        &remainder,
        divisor,
        &expected,
        &mut row.carry,
        &mut row.difference,
        &mut row.borrow,
        bytes,
    );
}

pub(crate) fn populate_packed(main: &mut [u32], ev: &Event, bytes: &mut impl ByteRecord) {
    let mut row = [F::zero(); WIDTH];
    populate(&mut row, ev, bytes);
    for (out, value) in main.iter_mut().zip(row) {
        *out = value.as_canonical_u32();
    }
}

pub(crate) fn effects<E>(
    ev: &Event,
    mut consume: impl FnMut(Effect) -> Result<(), E>,
) -> Result<(), E> {
    let mode = DivRemProjection::decode(ev.imm16).expect("projected DIVREM mode");
    let [other, old, quotient, remainder] = ev.words.as_chunks::<8>().0 else {
        unreachable!("projected DIVREM record");
    };
    let output = if mode.remainder { remainder } else { quotient };
    for (base, site, kind, before, after) in [
        (ev.arg1, 0, WriteKind::Read, other, other),
        (ev.arg0, 8, WriteKind::SubWrite, old, output),
    ] {
        for i in 0..8 {
            consume(Effect {
                address: base + 4 * i as u32,
                step: ev.step,
                site: (site + i) as u16,
                write_kind: kind,
                before: before[i],
                after: after[i],
            })?;
        }
    }
    Ok(())
}
