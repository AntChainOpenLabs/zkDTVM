//! Aligned in-place RV32 operations, with one lookup for each RAM transition.
use super::{c, relations, Event, Fixed256, F};
use crate::bytes::air::{bit_range_precompute_lc, u16_range_precompute_lc};
use abi::syscalls::Aligned256;
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::NativeAirBuilder;
use rv32::{byte::ByteRecord, native_record::WriteKind};

pub(crate) mod divrem;
pub(crate) mod shift;

#[derive(Clone, Copy)]
pub(crate) enum AlignedRow {
    Swap,
    AddSubCmp,
    EqIsZero,
}

#[derive(AlignedBorrow)]
#[repr(C)]
pub(super) struct AlignedAddress<T> {
    pub(super) quotient: T,
    pub(super) high: T,
    pub(super) inverse: T,
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct AlignedHeader<T> {
    active: T,
    step: [T; 2],
    dst: AlignedAddress<T>,
    src: AlignedAddress<T>,
    disjoint: T,
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Operands<T> {
    header: AlignedHeader<T>,
    dst: [T; 16],
    src: [T; 16],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct AddSubCmpRow<T> {
    operands: Operands<T>,
    difference: [T; 16],
    carry: [T; 16],
    output: [T; 16],
    sub: T,
    compare: T,
    forward: T,
    signed: T,
    sign: [T; 2],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct EqIsZeroRow<T> {
    operands: Operands<T>,
    unary: T,
    result: T,
    select: [T; 16],
    difference: T,
    inverse: T,
}

const _: () = assert!(size_of::<AddSubCmpRow<u8>>() == 96);

impl<T: AbstractField> AlignedAddress<T> {
    pub(super) fn block<AB: NativeAirBuilder<VarMaybeExt = T>>(&self) -> T {
        self.quotient.clone() + c::<AB>(2048) * self.high.clone()
    }

    pub(super) fn limbs<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, word: usize) -> [T; 2] {
        [c::<AB>(32) * self.quotient.clone() + c::<AB>(4 * word as u32), self.high.clone()]
    }
}

fn limbs<T: Clone>(values: &[T; 16], word: usize) -> [T; 2] {
    [values[2 * word].clone(), values[2 * word + 1].clone()]
}

fn binary<AB: NativeAirBuilder>(b: &mut AB, value: AB::VarMaybeExt) {
    b.assert_zero(value.clone() * (value - AB::one_maybe()));
}

impl AlignedRow {
    pub(crate) fn for_kind(kind: Fixed256) -> Self {
        match kind {
            Fixed256::Swap => Self::Swap,
            Fixed256::AddSubCmp => Self::AddSubCmp,
            Fixed256::EqIsZero => Self::EqIsZero,
            _ => unreachable!("aligned 256-bit row"),
        }
    }

    pub(crate) fn width(self) -> usize {
        match self {
            Self::Swap => size_of::<Operands<u8>>(),
            Self::AddSubCmp => size_of::<AddSubCmpRow<u8>>(),
            Self::EqIsZero => size_of::<EqIsZeroRow<u8>>(),
        }
    }

    pub(crate) fn widths(self) -> Vec<u8> {
        let mut widths = vec![2; self.width()];
        widths[0] = 1;
        let inverse = offset_of!(AlignedAddress<u8>, inverse);
        widths[offset_of!(AlignedHeader<u8>, dst) + inverse] = 4;
        widths[offset_of!(AlignedHeader<u8>, src) + inverse] = 4;
        widths[offset_of!(AlignedHeader<u8>, disjoint)] = 4;
        match self {
            Self::Swap => {}
            Self::AddSubCmp => {
                let carry = offset_of!(AddSubCmpRow<u8>, carry);
                let modes = offset_of!(AddSubCmpRow<u8>, sub);
                let sign = offset_of!(AddSubCmpRow<u8>, sign);
                widths[carry..carry + 16].fill(1);
                widths[modes..modes + 4].fill(1);
                widths[sign..sign + 2].fill(1);
            }
            Self::EqIsZero => {
                let unary = offset_of!(EqIsZeroRow<u8>, unary);
                let difference = offset_of!(EqIsZeroRow<u8>, difference);
                widths[unary..difference].fill(1);
                widths[difference..].fill(4);
            }
        }
        widths
    }

    fn operands<AB: NativeAirBuilder>(
        self,
        main: &[AB::VarMaybeExt],
    ) -> (&Operands<AB::VarMaybeExt>, AB::VarMaybeExt, AB::VarMaybeExt) {
        match self {
            Self::Swap => (main.borrow(), c::<AB>(Aligned256::Swap as u32), AB::zero_maybe()),
            Self::AddSubCmp => {
                let row: &AddSubCmpRow<AB::VarMaybeExt> = main.borrow();
                let base = Aligned256::Add as u32;
                let lt = Aligned256::Lt as u32;
                let code = c::<AB>(base)
                    + c::<AB>(Aligned256::ReverseSub as u32 - base) * row.sub.clone()
                    + c::<AB>(lt - base) * row.compare.clone()
                    + c::<AB>(Aligned256::Gt as u32 - lt) * row.forward.clone()
                    + c::<AB>(Aligned256::Slt as u32 - lt) * row.signed.clone();
                (&row.operands, code, AB::zero_maybe())
            }
            Self::EqIsZero => {
                let row: &EqIsZeroRow<AB::VarMaybeExt> = main.borrow();
                (
                    &row.operands,
                    c::<AB>(Aligned256::Eq as u32) + row.unary.clone(),
                    row.unary.clone(),
                )
            }
        }
    }

    pub(crate) fn precompute<AB: NativeAirBuilder>(self, b: &mut AB, main: &[AB::VarMaybeExt]) {
        let (operands, code, unary) = self.operands::<AB>(main);
        let h = &operands.header;
        let dst = h.dst.limbs::<AB>(0);
        let src = h.src.limbs::<AB>(0);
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
        for address in [&h.dst, &h.src] {
            bit_range_precompute_lc(b, address.quotient.clone(), c::<AB>(11));
            bit_range_precompute_lc(b, address.high.clone(), c::<AB>(15));
            bit_range_precompute_lc(b, address.high.clone() + c::<AB>(256), c::<AB>(15));
        }
        let output = match self {
            Self::Swap => operands.src.clone(),
            Self::AddSubCmp => {
                let row: &AddSubCmpRow<AB::VarMaybeExt> = main.borrow();
                row.output.clone()
            }
            Self::EqIsZero => {
                let row: &EqIsZeroRow<AB::VarMaybeExt> = main.borrow();
                std::array::from_fn(|i| if i == 0 { row.result.clone() } else { z.clone() })
            }
        };
        for word in 0..8 {
            let dst = limbs(&operands.dst, word);
            let src = limbs(&operands.src, word);
            let mut ram = |addr: &AlignedAddress<_>,
                           site,
                           kind: WriteKind,
                           before: [AB::VarMaybeExt; 2],
                           after: [AB::VarMaybeExt; 2]| {
                let [lo, hi] = addr.limbs::<AB>(word);
                b.retain_request_lookup(
                    c::<AB>(relations::Relation::RamEffect as u32),
                    [
                        h.step[0].clone(),
                        h.step[1].clone(),
                        site,
                        lo,
                        hi,
                        c::<AB>(kind as u32),
                        before[0].clone(),
                        before[1].clone(),
                        after[0].clone(),
                        after[1].clone(),
                    ],
                );
            };
            let (kind, src_after) = if matches!(self, Self::Swap) {
                (WriteKind::SubWrite, dst.clone())
            } else {
                (WriteKind::Read, src.clone())
            };
            ram(&h.src, c::<AB>(word as u32), kind, src, src_after);
            ram(
                &h.dst,
                c::<AB>(8 + word as u32) - c::<AB>(8) * unary.clone(),
                WriteKind::SubWrite,
                dst,
                limbs(&output, word),
            );
        }
        if !matches!(self, Self::Swap) {
            for value in operands.dst.iter().chain(&operands.src) {
                u16_range_precompute_lc(b, value.clone());
            }
        }
        if let Self::AddSubCmp = self {
            let row: &AddSubCmpRow<AB::VarMaybeExt> = main.borrow();
            for value in &row.difference {
                u16_range_precompute_lc(b, value.clone());
            }
            for (i, high) in [&operands.dst[15], &operands.src[15]].into_iter().enumerate() {
                let low = high.clone() - c::<AB>(32768) * row.sign[i].clone();
                bit_range_precompute_lc(b, low, c::<AB>(15));
            }
        }
    }

    pub(crate) fn lookup<AB: NativeAirBuilder>(self, b: &mut AB, main: &[AB::VarMaybeExt]) {
        let (operands, _, unary) = self.operands::<AB>(main);
        let active = operands.header.active.clone();
        let two = active.clone() - unary;
        b.recv(active.clone());
        for _ in 0..3 {
            b.send(active.clone());
        }
        for _ in 0..3 {
            b.send(two.clone());
        }
        for _ in 0..8 {
            b.send(two.clone());
            b.send(active.clone());
        }
        if !matches!(self, Self::Swap) {
            for _ in 0..16 {
                b.send(active.clone());
            }
            for _ in 0..16 {
                b.send(two.clone());
            }
        }
        if let Self::AddSubCmp = self {
            let row: &AddSubCmpRow<AB::VarMaybeExt> = main.borrow();
            for _ in 0..16 {
                b.send(active.clone());
            }
            for _ in 0..2 {
                b.send(row.signed.clone());
            }
        }
    }

    pub(crate) fn eval<AB: NativeAirBuilder>(self, b: &mut AB, main: &[AB::VarMaybeExt]) {
        let (operands, _, unary) = self.operands::<AB>(main);
        let h = &operands.header;
        let active = h.active.clone();
        let two = active.clone() - unary.clone();
        binary(b, active.clone());
        binary(b, two.clone());
        let td = h.dst.block::<AB>();
        let ts = h.src.block::<AB>();
        b.assert_eq(td.clone() * h.dst.inverse.clone(), active.clone());
        b.assert_eq(ts.clone() * h.src.inverse.clone(), two.clone());
        b.assert_eq((td - ts) * h.disjoint.clone(), two);
        if let Self::EqIsZero = self {
            let row: &EqIsZeroRow<AB::VarMaybeExt> = main.borrow();
            binary(b, unary.clone());
            b.assert_zero(unary.clone() * h.src.quotient.clone());
            b.assert_zero(unary.clone() * h.src.high.clone());
            binary(b, row.result.clone());
            let mut selected = AB::zero_maybe();
            for (i, flag) in row.select.iter().enumerate() {
                let delta = operands.dst[i].clone() - operands.src[i].clone();
                binary(b, flag.clone());
                b.assert_zero(unary.clone() * operands.src[i].clone());
                b.assert_zero(row.result.clone() * delta.clone());
                selected = selected + flag.clone() * delta;
            }
            let unequal = active.clone() - row.result.clone();
            b.assert_eq(row.select.iter().cloned().sum::<AB::VarMaybeExt>(), unequal.clone());
            b.assert_eq(row.difference.clone(), selected);
            b.assert_eq(row.difference.clone() * row.inverse.clone(), unequal);
        }
        if let Self::AddSubCmp = self {
            let row: &AddSubCmpRow<AB::VarMaybeExt> = main.borrow();
            for mode in [&row.sub, &row.compare, &row.forward, &row.signed] {
                binary(b, mode.clone());
            }
            let sub = row.sub.clone();
            let compare = row.compare.clone();
            let forward = row.forward.clone();
            let signed = row.signed.clone();
            let reverse = compare.clone() - forward.clone();
            let add = active - compare.clone() - sub.clone();
            binary(b, add.clone());
            let not_compare = AB::one_maybe() - compare.clone();
            b.assert_zero(not_compare.clone() * forward.clone());
            b.assert_zero(not_compare * signed.clone());
            for sign in &row.sign {
                binary(b, sign.clone());
                b.assert_zero((AB::one_maybe() - signed.clone()) * sign.clone());
            }
            let mut previous = AB::zero_maybe();
            for i in 0..16 {
                let mut x = operands.dst[i].clone();
                let mut y = operands.src[i].clone();
                if i == 15 {
                    x = x + c::<AB>(32768) * (signed.clone() - c::<AB>(2) * row.sign[0].clone());
                    y = y + c::<AB>(32768) * (signed.clone() - c::<AB>(2) * row.sign[1].clone());
                }
                let w = row.difference[i].clone();
                let next = row.carry[i].clone();
                binary(b, next.clone());
                let chain = previous - c::<AB>(65536) * next.clone();
                b.assert_zero(add.clone() * (x.clone() + y.clone() - w.clone() + chain.clone()));
                b.assert_zero(
                    (sub.clone() + reverse.clone())
                        * (x.clone() + w.clone() - y.clone() + chain.clone()),
                );
                b.assert_zero(forward.clone() * (y + w.clone() - x + chain));
                let flag = if i == 0 { row.carry[15].clone() } else { AB::zero_maybe() };
                b.assert_eq(
                    row.output[i].clone(),
                    (add.clone() + sub.clone()) * w + compare.clone() * flag,
                );
                previous = next;
            }
        }
    }
}

pub(super) fn populate_address(address: u32, byte: &mut impl ByteRecord) -> AlignedAddress<F> {
    let q = (address as u16) >> 5;
    let high = (address >> 16) as u16;
    byte.add_bit_range_check(q, 11);
    byte.add_bit_range_check(high, 15);
    byte.add_bit_range_check(high + 256, 15);
    AlignedAddress {
        quotient: F::from_canonical_u16(q),
        high: F::from_canonical_u16(high),
        inverse: F::from_canonical_u32(address >> 5).inverse(),
    }
}

pub(crate) fn populate(
    values: &mut [F],
    ev: &Event,
    words: &[u32; 17],
    op: Aligned256,
    byte: &mut impl ByteRecord,
) {
    let unary = op == Aligned256::IsZero;
    let (src, dst) = (&words[..8], &words[9..]);
    let split = |words: &[u32]| -> [u16; 16] {
        std::array::from_fn(|i| (words[i / 2] >> (16 * (i % 2))) as u16)
    };
    let (x, y) = (split(dst), split(src));
    let operands = Operands {
        header: AlignedHeader {
            active: F::one(),
            step: [
                F::from_canonical_u16(ev.step as u16),
                F::from_canonical_u16((ev.step >> 16) as u16),
            ],
            dst: populate_address(ev.arg0, byte),
            src: if unary {
                AlignedAddress { quotient: F::zero(), high: F::zero(), inverse: F::zero() }
            } else {
                populate_address(ev.arg1, byte)
            },
            disjoint: if unary {
                F::zero()
            } else {
                (F::from_canonical_u32(ev.arg0 >> 5) - F::from_canonical_u32(ev.arg1 >> 5))
                    .inverse()
            },
        },
        dst: x.map(F::from_canonical_u16),
        src: y.map(F::from_canonical_u16),
    };
    if op == Aligned256::Swap {
        *BorrowMut::<Operands<F>>::borrow_mut(values) = operands;
        return;
    }
    byte.add_u16_range_checks(&x);
    if !unary {
        byte.add_u16_range_checks(&y);
    }
    if matches!(op, Aligned256::Eq | Aligned256::IsZero) {
        let row: &mut EqIsZeroRow<F> = values.borrow_mut();
        row.operands = operands;
        row.unary = F::from_bool(unary);
        if let Some(i) = (0..16).find(|&i| x[i] != y[i]) {
            row.select[i] = F::one();
            row.difference = F::from_canonical_u16(x[i]) - F::from_canonical_u16(y[i]);
            row.inverse = row.difference.inverse();
        } else {
            row.result = F::one();
        }
        return;
    }
    let row: &mut AddSubCmpRow<F> = values.borrow_mut();
    row.operands = operands;
    let signed = matches!(op, Aligned256::Slt | Aligned256::Sgt);
    row.sub = F::from_bool(op == Aligned256::ReverseSub);
    row.compare = F::from_bool(!matches!(op, Aligned256::Add | Aligned256::ReverseSub));
    row.forward = F::from_bool(matches!(op, Aligned256::Gt | Aligned256::Sgt));
    row.signed = F::from_bool(signed);
    if signed {
        for (i, high) in [x[15], y[15]].into_iter().enumerate() {
            let low = high & 0x7fff;
            row.sign[i] = F::from_canonical_u16(high >> 15);
            byte.add_bit_range_check(low, 15);
        }
    }
    let mut carry = 0;
    for i in 0..16 {
        let mask = if signed && i == 15 { 0x8000 } else { 0 };
        let a = i32::from(x[i] ^ mask);
        let b = i32::from(y[i] ^ mask);
        let total = match op {
            Aligned256::Add => a + b + carry,
            Aligned256::Gt | Aligned256::Sgt => a - b - carry,
            _ => b - a - carry,
        };
        let limb = total as u16;
        carry = i32::from(!(0..65536).contains(&total));
        row.difference[i] = F::from_canonical_u16(limb);
        row.carry[i] = F::from_canonical_u32(carry as u32);
        byte.add_u16_range_check(limb);
    }
    if matches!(op, Aligned256::Add | Aligned256::ReverseSub) {
        row.output = row.difference;
    } else {
        row.output[0] = row.carry[15];
    }
}
