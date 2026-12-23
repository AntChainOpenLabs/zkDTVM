//! Aligned 256-bit comparison, addition and subtraction.
use super::{c, relations, F};
use crate::bytes::air::{bit_range_precompute_lc, u16_range_precompute_lc};
use crate::numeric::{fixed::Call, send_cell, Kind};
use ::protocol::bus::{BusTuple, EffectTuple};
use abi::syscalls::Aligned256;
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::NativeAirBuilder;
use rv64::{byte::ByteRecord, native_record::WriteKind};

pub(crate) mod divrem;
pub(crate) mod shift;

#[derive(Clone, Copy)]
pub(crate) enum AlignedRow {
    AddSubCmp,
    EqIsZero,
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct AlignedHeader<T> {
    active: T,
    step: [T; 2],
    dst: [T; 3],
    src: [T; 3],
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

fn binary<AB: NativeAirBuilder>(b: &mut AB, value: AB::VarMaybeExt) {
    b.assert_zero(value.clone() * (value - AB::one_maybe()));
}

impl AlignedRow {
    pub(crate) fn width(self) -> usize {
        match self {
            Self::AddSubCmp => size_of::<AddSubCmpRow<u8>>(),
            Self::EqIsZero => size_of::<EqIsZeroRow<u8>>(),
        }
    }

    pub(crate) fn widths(self) -> Vec<u8> {
        let mut widths = vec![2; self.width()];
        widths[0] = 1;
        widths[offset_of!(AlignedHeader<u8>, disjoint)] = 4;
        match self {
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

    fn operand_ranges<AB: NativeAirBuilder>(self, b: &mut AB, main: &[AB::VarMaybeExt]) {
        let (operands, _, _) = self.operands::<AB>(main);
        for value in operands.dst.iter().chain(&operands.src) {
            u16_range_precompute_lc(b, value.clone());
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

    fn eval_operation<AB: NativeAirBuilder>(self, b: &mut AB, main: &[AB::VarMaybeExt]) {
        let (operands, _, unary) = self.operands::<AB>(main);
        let active = operands.header.active.clone();
        if let Self::EqIsZero = self {
            let row: &EqIsZeroRow<AB::VarMaybeExt> = main.borrow();
            binary(b, unary.clone());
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
            for mode in [&row.sub, &row.compare, &row.signed] {
                binary(b, mode.clone());
            }
            let sub = row.sub.clone();
            let compare = row.compare.clone();
            let forward = row.forward.clone();
            let signed = row.signed.clone();
            let reverse = compare.clone() - forward.clone();
            let add = active.clone() - compare.clone() - sub.clone();
            binary(b, add.clone());
            let not_compare = AB::one_maybe() - compare.clone();
            b.assert_zero(forward.clone() * (forward.clone() - compare.clone()));
            b.assert_zero(not_compare * signed.clone());
            for sign in &row.sign {
                b.assert_zero(sign.clone() * (sign.clone() - signed.clone()));
            }
            let twice_sub = (sub.clone() + reverse).double();
            let twice_forward = forward.double();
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
                // Subtraction and reverse comparison share a carry relation.
                b.assert_zero(
                    active.clone() * (x.clone() + y.clone() - w.clone() + chain)
                        + twice_sub.clone() * (w.clone() - y)
                        + twice_forward.clone() * (w.clone() - x),
                );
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

fn form(kind: Kind) -> AlignedRow {
    match kind {
        Kind::AddSubCmp256 => AlignedRow::AddSubCmp,
        Kind::EqIsZero256 => AlignedRow::EqIsZero,
        _ => unreachable!("aligned numerical operation"),
    }
}

pub(crate) fn storage_widths(kind: Kind) -> Vec<u8> {
    let mut widths = form(kind).widths();
    widths.extend([4, 4]);
    widths
}

pub(crate) fn width(kind: Kind) -> usize {
    form(kind).width() + 2
}

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB, kind: Kind) {
    let columns = b.main().to_vec();
    let form = form(kind);
    let (raw, extra) = columns.split_at(form.width());
    let (operands, code, unary) = form.operands::<AB>(raw);
    let h = &operands.header;
    let two = h.active.clone() - unary.clone();
    binary(b, h.active.clone());
    binary(b, two.clone());
    let addr = |a: &[AB::VarMaybeExt; 3], i| {
        [a[0].clone() * c::<AB>(32) + c::<AB>(8 * i), a[1].clone(), a[2].clone()]
    };
    let register = |a| {
        let [lo, mid, hi] = addr(a, 0);
        [lo, mid, hi, AB::zero_maybe()]
    };
    let call = EffectTuple::rv64(
        h.step.clone(),
        code.clone(),
        register(&h.dst),
        register(&h.src),
        [code, AB::zero_maybe(), AB::zero_maybe(), AB::zero_maybe()],
    );
    b.request_lookup(
        c::<AB>(relations::Relation::NumericCall as u32),
        call.fields(),
        h.active.clone(),
        false,
    );
    for (a, m) in [(&h.dst, h.active.clone()), (&h.src, two.clone())] {
        bit_range_precompute_lc(b, a[0].clone(), c::<AB>(11));
        b.send(m);
    }
    let inv = [&h.disjoint, &extra[0], &extra[1]];
    let distinct: AB::VarMaybeExt =
        (0..3).map(|i| (h.dst[i].clone() - h.src[i].clone()) * inv[i].clone()).sum();
    b.assert_eq(distinct, two.clone());
    for v in &h.src {
        b.assert_zero(unary.clone() * v.clone());
    }
    let output = match form {
        AlignedRow::AddSubCmp => Borrow::<AddSubCmpRow<_>>::borrow(raw).output.clone(),
        AlignedRow::EqIsZero => std::array::from_fn(|i| {
            if i == 0 {
                Borrow::<EqIsZeroRow<_>>::borrow(raw).result.clone()
            } else {
                AB::zero_maybe()
            }
        }),
    };
    for i in 0..4 {
        let cell = |data: &[AB::VarMaybeExt; 16]| core::array::from_fn(|j| data[4 * i + j].clone());
        let src = cell(&operands.src);
        send_cell(
            b,
            h.step.clone(),
            c::<AB>(i as u32),
            addr(&h.src, i as u32),
            WriteKind::Read,
            src.clone(),
            src,
            two.clone(),
        );
        send_cell(
            b,
            h.step.clone(),
            c::<AB>(i as u32) + c::<AB>(4) * two.clone(),
            addr(&h.dst, i as u32),
            WriteKind::SubWrite,
            cell(&operands.dst),
            cell(&output),
            h.active.clone(),
        );
    }
    form.operand_ranges(b, raw);
    for m in [h.active.clone(), two.clone()] {
        crate::bytes::air::slice_u16_range_lookup(b, m, 16);
    }
    if let AlignedRow::AddSubCmp = form {
        let r: &AddSubCmpRow<_> = raw.borrow();
        crate::bytes::air::slice_u16_range_lookup(b, h.active.clone(), 16);
        b.send(r.signed.clone());
        b.send(r.signed.clone());
    }
    form.eval_operation(b, raw);
}

fn populate_operation(
    values: &mut [F],
    words: &[u32; 17],
    op: Aligned256,
    header: AlignedHeader<F>,
    byte: &mut impl ByteRecord,
) {
    let unary = op == Aligned256::IsZero;
    let (src, dst) = (&words[..8], &words[9..]);
    let split = |words: &[u32]| -> [u16; 16] {
        std::array::from_fn(|i| (words[i / 2] >> (16 * (i % 2))) as u16)
    };
    let (x, y) = (split(dst), split(src));
    let operands =
        Operands { header, dst: x.map(F::from_canonical_u16), src: y.map(F::from_canonical_u16) };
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

pub(crate) fn fill(row: &mut [F], call: &Call, bytes: &mut impl ByteRecord) {
    fill_record(row, call.kind, &call.aligned_record().expect("aligned operand snapshot"), bytes)
}

pub(crate) fn fill_record(
    row: &mut [F],
    kind: Kind,
    call: &rv64::witness::AlignedRecord,
    bytes: &mut impl ByteRecord,
) {
    let op = Aligned256::from_code(call.code).expect("aligned integer selector");
    let unary = op == Aligned256::IsZero;
    let make = |base: u64| {
        [
            F::from_canonical_u16((base as u16) / 32),
            F::from_canonical_u16((base >> 16) as u16),
            F::from_canonical_u16((base >> 32) as u16),
        ]
    };
    let dst = make(call.dst);
    let src = make(call.src);
    bytes.add_bit_range_check((call.dst as u16) / 32, 11);
    let mut inverse = [F::zero(); 3];
    if !unary {
        bytes.add_bit_range_check((call.src as u16) / 32, 11);
        let i = (0..3).find(|&i| dst[i] != src[i]).expect("distinct aligned words");
        inverse[i] = (dst[i] - src[i]).inverse();
    }
    let header = AlignedHeader {
        active: F::one(),
        step: [
            F::from_canonical_u16(call.step as u16),
            F::from_canonical_u16((call.step >> 16) as u16),
        ],
        dst,
        src,
        disjoint: inverse[0],
    };
    let (raw, extra) = row.split_at_mut(form(kind).width());
    extra.copy_from_slice(&inverse[1..]);
    populate_operation(raw, &call.words, op, header, bytes);
}
