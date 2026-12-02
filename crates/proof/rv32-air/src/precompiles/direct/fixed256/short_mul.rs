//! The narrow MUL_LO shape proves one operand is exactly zero or one.
use super::{fill_header, precompute_header, ram, Effect, Event, Header, WriteKind, F};
use crate::bytes::air::slice_u16_range_precompute_lc;
use abi::syscalls::short_mul_operand;
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, PrimeField32};
use prover_core::ir::air::NativeAirBuilder;
use rv32::{byte::ByteRecord, syscalls::SyscallCode};

#[derive(AlignedBorrow)]
#[repr(C)]
struct Row<T> {
    header: Header<T, 7>,
    lhs: [T; 16],
    rhs: [T; 16],
    product: [T; 16],
    lhs_is_scalar: T,
    scalar: T,
}

pub(crate) const WIDTH: usize = size_of::<Row<u8>>();
const _: () = assert!(WIDTH == 71);

pub(crate) fn operands(ev: &Event) -> Option<(bool, u32)> {
    short_mul_operand(&ev.words[9..], &ev.words[..8])
}

pub(crate) fn widths() -> Vec<u8> {
    let mut widths = vec![2; WIDTH];
    widths[0] = 1;
    widths[offset_of!(Row<u8>, lhs_is_scalar)..].fill(1);
    widths
}

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let row: &Row<_> = main.as_slice().borrow();
    let h = &row.header;
    let one = AB::one_maybe();
    let z = AB::zero_maybe();
    for flag in [&h.active, &row.scalar, &row.lhs_is_scalar] {
        b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
    }
    precompute_header(b, h, SyscallCode::UINT256_MUL_LO, [z.clone(), z.clone()]);
    b.recv(h.active.clone());
    for input in [&row.lhs, &row.rhs] {
        slice_u16_range_precompute_lc(b, input);
    }
    for _ in 0..4 + 32 {
        b.send(h.active.clone());
    }
    for i in 0..16 {
        let delta = row.lhs_is_scalar.clone() * (row.lhs[i].clone() - row.rhs[i].clone());
        let scalar_limb = if i == 0 { row.scalar.clone() } else { z.clone() };
        b.assert_eq(row.rhs[i].clone() + delta.clone(), scalar_limb);
        b.assert_eq(row.product[i].clone(), row.scalar.clone() * (row.lhs[i].clone() - delta));
    }
    let limbs =
        |limbs: &[AB::VarMaybeExt; 16], i: usize| [limbs[2 * i].clone(), limbs[2 * i + 1].clone()];
    for i in 0..8 {
        let rhs = limbs(&row.rhs, i);
        ram(b, &h.step, &h.src, i, i, WriteKind::Read, rhs.clone(), rhs);
        b.send(h.active.clone());
        ram(
            b,
            &h.step,
            &h.dst,
            i,
            8 + i,
            WriteKind::SubWrite,
            limbs(&row.lhs, i),
            limbs(&row.product, i),
        );
        b.send(h.active.clone());
    }
}

pub(crate) fn populate(main: &mut [F], ev: &Event, bytes: &mut impl ByteRecord) {
    let row: &mut Row<_> = main.borrow_mut();
    fill_header(&mut row.header, ev, bytes);
    let (lhs_is_scalar, scalar) = operands(ev).expect("MUL_LO short operand");
    row.lhs_is_scalar = F::from_bool(lhs_is_scalar);
    row.scalar = F::from_canonical_u32(scalar);
    let split = |words: &[u32], bytes: &mut _| {
        let limbs: [u16; 16] = std::array::from_fn(|i| (words[i / 2] >> (16 * (i % 2))) as u16);
        ByteRecord::add_u16_range_checks(bytes, &limbs);
        limbs.map(F::from_canonical_u16)
    };
    row.lhs = split(&ev.words[9..], bytes);
    row.rhs = split(&ev.words[..8], bytes);
    row.product = if lhs_is_scalar { row.rhs } else { row.lhs }.map(|limb| row.scalar * limb);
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
    let (lhs_is_scalar, scalar) = operands(ev).expect("MUL_LO short operand");
    let lhs = &ev.words[9..];
    let rhs = &ev.words[..8];
    let other = if lhs_is_scalar { rhs } else { lhs };
    for (i, &word) in rhs.iter().enumerate() {
        consume(Effect {
            address: ev.arg1 + 4 * i as u32,
            step: ev.step,
            site: i as u16,
            write_kind: WriteKind::Read,
            before: word,
            after: word,
        })?;
    }
    for (i, (&before, &value)) in lhs.iter().zip(other).enumerate() {
        consume(Effect {
            address: ev.arg0 + 4 * i as u32,
            step: ev.step,
            site: (8 + i) as u16,
            write_kind: WriteKind::SubWrite,
            before,
            after: value * scalar,
        })?;
    }
    Ok(())
}
