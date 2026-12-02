//! Single-row arithmetic and byte routing for fixed 32-byte guest calls.
use core::{
    borrow::{Borrow, BorrowMut},
    mem::size_of,
};
use derive::AlignedBorrow;
use p3_field::AbstractField;
use protocol::InteractionKind;
use prover_core::ir::air::{NativeAirBuilder, RowColumn};
use prover_core::KoalaBear as F;
use rv32::{byte::ByteRecord, native_record::WriteKind, syscalls::SyscallCode, ByteOpcode};

use crate::{
    bytes::air::{bit_range_precompute_lc, u16_range_precompute_lc},
    numeric::Event,
    ram::Effect,
    relations,
};

mod aligned;
pub(crate) use aligned::divrem::projected as projected_divrem;
pub(crate) use aligned::shift::short as short_shift;
use aligned::AlignedRow;
pub(crate) mod short_mul;
pub(crate) mod short_reverse;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fixed256 {
    ReverseCopy,
    MultiplyLow,
    Swap,
    AddSubCmp,
    EqIsZero,
    DivRem,
    Shift,
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Address<T, const N: usize> {
    arg_high: T,
    aligned_low: T,
    high: [T; N],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Header<T, const N: usize> {
    active: T,
    step: [T; 2],
    dst: Address<T, N>,
    src: Address<T, N>,
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct CopyRow<T> {
    header: Header<T, 8>,
    src_alignment: [T; 3],
    dst_alignment: [T; 3],
    source: [T; 36],
    before: [[T; 4]; 2],
    alignment_pairs: [T; 15],
    after: [T; 36],
}

const _: () = assert!(size_of::<CopyRow<u8>>() == 124);

#[derive(AlignedBorrow)]
#[repr(C)]
struct MulRow<T> {
    header: Header<T, 7>,
    rhs: [T; 32],
    lhs: [T; 32],
    product: [T; 16],
    carry: [T; 16],
}

fn c<AB: NativeAirBuilder>(value: u32) -> AB::VarMaybeExt {
    AB::F::from_canonical_u32(value).into()
}

fn word<AB: NativeAirBuilder>(bytes: &[AB::VarMaybeExt]) -> [AB::VarMaybeExt; 2] {
    [
        bytes[0].clone() + c::<AB>(256) * bytes[1].clone(),
        bytes[2].clone() + c::<AB>(256) * bytes[3].clone(),
    ]
}

fn range_bytes<AB: NativeAirBuilder>(b: &mut AB, bytes: &[AB::VarMaybeExt]) {
    let z = AB::zero_maybe();
    for pair in bytes.chunks_exact(2) {
        b.retain_precomputed(b.lookup_denominator(
            c::<AB>(InteractionKind::Byte as u32),
            [
                c::<AB>(ByteOpcode::U8Range as u32),
                z.clone(),
                z.clone(),
                pair[0].clone(),
                pair[1].clone(),
            ],
        ));
    }
}

fn ram<AB: NativeAirBuilder, const N: usize>(
    b: &mut AB,
    step: &[AB::VarMaybeExt; 2],
    base: &Address<AB::VarMaybeExt, N>,
    i: usize,
    site: usize,
    kind: WriteKind,
    before: [AB::VarMaybeExt; 2],
    after: [AB::VarMaybeExt; 2],
) {
    let high = i.checked_sub(1).map_or_else(|| base.arg_high.clone(), |i| base.high[i].clone());
    let carry = high.clone() - base.arg_high.clone();
    let low =
        c::<AB>(4) * base.aligned_low.clone() + c::<AB>(4 * i as u32) - c::<AB>(65536) * carry;
    b.retain_request_lookup(
        c::<AB>(relations::Relation::RamEffect as u32),
        [
            step[0].clone(),
            step[1].clone(),
            c::<AB>(site as u32),
            low,
            high,
            c::<AB>(kind as u32),
            before[0].clone(),
            before[1].clone(),
            after[0].clone(),
            after[1].clone(),
        ],
    );
}

fn precompute_header<AB: NativeAirBuilder, const N: usize>(
    b: &mut AB,
    h: &Header<AB::VarMaybeExt, N>,
    code: SyscallCode,
    alignment: [AB::VarMaybeExt; 2],
) {
    let code = c::<AB>(code as u32);
    let z = AB::zero_maybe();
    b.retain_request_lookup(
        c::<AB>(relations::Relation::NumericCall as u32),
        [
            h.step[0].clone(),
            h.step[1].clone(),
            code.clone(),
            z.clone(),
            c::<AB>(4) * h.dst.aligned_low.clone() + alignment[0].clone(),
            h.dst.arg_high.clone(),
            c::<AB>(4) * h.src.aligned_low.clone() + alignment[1].clone(),
            h.src.arg_high.clone(),
            code,
            z,
        ],
    );
    for address in [&h.dst, &h.src] {
        bit_range_precompute_lc(b, address.aligned_low.clone(), c::<AB>(14));
        bit_range_precompute_lc(b, address.arg_high.clone(), c::<AB>(15));
    }
}

fn copy_alignment<T: AbstractField>(active: T, flags: &[T; 3]) -> [T; 4] {
    [
        active - flags.iter().cloned().sum::<T>(),
        flags[0].clone(),
        flags[1].clone(),
        flags[2].clone(),
    ]
}

impl Fixed256 {
    pub(crate) fn code(self) -> SyscallCode {
        match self {
            Self::ReverseCopy => SyscallCode::REVERSE_COPY32,
            Self::MultiplyLow => SyscallCode::UINT256_MUL_LO,
            Self::Swap => SyscallCode::UINT256_SWAP,
            Self::AddSubCmp => SyscallCode::UINT256_ADD,
            Self::EqIsZero => SyscallCode::UINT256_EQ,
            Self::DivRem => SyscallCode::UINT256_DIVREM,
            Self::Shift => SyscallCode::UINT256_SHL,
        }
    }

    pub(crate) fn width(self) -> usize {
        match self {
            Self::ReverseCopy => size_of::<CopyRow<u8>>(),
            Self::MultiplyLow => size_of::<MulRow<u8>>(),
            Self::DivRem => aligned::divrem::WIDTH,
            Self::Shift => aligned::shift::WIDTH,
            _ => AlignedRow::for_kind(self).width(),
        }
    }

    pub(crate) fn reserved(self) -> Vec<RowColumn> {
        (0..self.width()).map(RowColumn::Main).collect()
    }

    pub(crate) fn widths(self) -> Vec<u8> {
        if self == Self::DivRem {
            return aligned::divrem::widths();
        }
        if self == Self::Shift {
            return aligned::shift::widths();
        }
        if matches!(self, Self::Swap | Self::AddSubCmp | Self::EqIsZero) {
            return AlignedRow::for_kind(self).widths();
        }
        let mut widths = vec![1; self.width()];
        let header = if self == Self::ReverseCopy {
            size_of::<Header<u8, 8>>()
        } else {
            size_of::<Header<u8, 7>>()
        };
        widths[1..header].fill(2);
        if self == Self::MultiplyLow {
            widths[header + 64..].fill(2);
        }
        widths
    }

    pub(crate) fn precompute<AB: NativeAirBuilder>(&self, b: &mut AB) {
        let main = b.main().to_vec();
        match self {
            Self::ReverseCopy => {
                let row: &CopyRow<AB::VarMaybeExt> = main.as_slice().borrow();
                let h = &row.header;
                let alignment = |flags: &[AB::VarMaybeExt; 3]| {
                    flags
                        .iter()
                        .enumerate()
                        .map(|(i, flag)| c::<AB>((i + 1) as u32) * flag.clone())
                        .sum()
                };
                precompute_header(
                    b,
                    h,
                    self.code(),
                    [alignment(&row.dst_alignment), alignment(&row.src_alignment)],
                );
                range_bytes(b, &row.source);
                for old in &row.before {
                    range_bytes(b, old);
                }
                for (i, bytes) in row.source.chunks_exact(4).enumerate() {
                    let limbs = word::<AB>(bytes);
                    ram(b, &h.step, &h.src, i, i, WriteKind::Read, limbs.clone(), limbs);
                }
                let zero = [AB::zero_maybe(), AB::zero_maybe()];
                for (i, bytes) in row.after.chunks_exact(4).take(8).enumerate() {
                    ram(
                        b,
                        &h.step,
                        &h.dst,
                        i,
                        9 + i,
                        WriteKind::FullOverwrite,
                        zero.clone(),
                        word::<AB>(bytes),
                    );
                }
                for (i, before) in [0, 8].into_iter().zip(&row.before) {
                    ram(
                        b,
                        &h.step,
                        &h.dst,
                        i,
                        9 + i,
                        WriteKind::SubWrite,
                        word::<AB>(before),
                        word::<AB>(&row.after[4 * i..4 * i + 4]),
                    );
                }
            }
            Self::MultiplyLow => {
                let row: &MulRow<AB::VarMaybeExt> = main.as_slice().borrow();
                let h = &row.header;
                precompute_header(b, h, self.code(), [AB::zero_maybe(), AB::zero_maybe()]);
                range_bytes(b, &row.rhs);
                range_bytes(b, &row.lhs);
                for (i, (product, carry)) in row.product.iter().zip(&row.carry).enumerate() {
                    u16_range_precompute_lc(b, product.clone());
                    bit_range_precompute_lc(b, carry.clone(), c::<AB>(13));
                    if i % 2 == 0 {
                        let word_i = i / 2;
                        let rhs = word::<AB>(&row.rhs[4 * word_i..4 * word_i + 4]);
                        let lhs = word::<AB>(&row.lhs[4 * word_i..4 * word_i + 4]);
                        ram(b, &h.step, &h.src, word_i, word_i, WriteKind::Read, rhs.clone(), rhs);
                        ram(
                            b,
                            &h.step,
                            &h.dst,
                            word_i,
                            8 + word_i,
                            WriteKind::SubWrite,
                            lhs,
                            [product.clone(), row.product[i + 1].clone()],
                        );
                    }
                }
            }
            Self::DivRem => aligned::divrem::precompute(b, &main),
            Self::Shift => aligned::shift::precompute(b, &main),
            _ => AlignedRow::for_kind(*self).precompute(b, &main),
        }
    }

    pub(crate) fn eval<AB: NativeAirBuilder>(&self, b: &mut AB, main: &[AB::VarMaybeExt]) {
        let one = AB::one_maybe();
        match self {
            Self::ReverseCopy => {
                let row: &CopyRow<AB::VarMaybeExt> = main.borrow();
                let h = &row.header;
                b.assert_zero(h.active.clone() * (h.active.clone() - one.clone()));
                let src = copy_alignment(h.active.clone(), &row.src_alignment);
                let dst = copy_alignment(h.active.clone(), &row.dst_alignment);
                for flag in src.iter().chain(&dst) {
                    b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
                }
                let first =
                    h.active.clone() - row.alignment_pairs.iter().cloned().sum::<AB::VarMaybeExt>();
                let pair = |a: usize, d: usize| {
                    let index = 4 * a + d;
                    if index == 0 {
                        first.clone()
                    } else {
                        row.alignment_pairs[index - 1].clone()
                    }
                };
                for (a, source) in src.iter().enumerate() {
                    for (d, destination) in dst.iter().enumerate() {
                        b.assert_eq(pair(a, d), source.clone() * destination.clone());
                    }
                }
                for (i, output) in row.after.iter().enumerate() {
                    let mut expected = AB::zero_maybe();
                    for (d, destination) in dst.iter().enumerate() {
                        if i < d {
                            expected = expected + destination.clone() * row.before[0][i].clone();
                        } else if i >= 32 + d {
                            expected =
                                expected + destination.clone() * row.before[1][i - 32].clone();
                        } else {
                            for a in 0..4 {
                                expected =
                                    expected + pair(a, d) * row.source[a + 31 - (i - d)].clone();
                            }
                        }
                    }
                    b.assert_eq(output.clone(), expected);
                }
            }
            Self::MultiplyLow => {
                let row: &MulRow<AB::VarMaybeExt> = main.borrow();
                let h = &row.header;
                b.assert_zero(h.active.clone() * (h.active.clone() - one));
                let diagonal = |n: usize| {
                    (0..=n)
                        .map(|i| row.lhs[i].clone() * row.rhs[n - i].clone())
                        .sum::<AB::VarMaybeExt>()
                };
                let mut previous = AB::zero_maybe();
                for i in 0..16 {
                    let carry = row.carry[i].clone();
                    // Byte inputs and the 13-bit carry put both sides below the field order.
                    b.assert_eq(
                        diagonal(2 * i) + c::<AB>(256) * diagonal(2 * i + 1) + previous,
                        row.product[i].clone() + c::<AB>(65536) * carry.clone(),
                    );
                    previous = carry;
                }
            }
            Self::DivRem => aligned::divrem::eval(b, main),
            Self::Shift => aligned::shift::eval(b, main),
            _ => AlignedRow::for_kind(*self).eval(b, main),
        }
    }

    pub(crate) fn lookup<AB: NativeAirBuilder>(&self, b: &mut AB, main: &[AB::VarMaybeExt]) {
        match self {
            Self::ReverseCopy => {
                let row: &CopyRow<AB::VarMaybeExt> = main.borrow();
                let active = row.header.active.clone();
                b.recv(active.clone());
                for _ in 0..4 + 18 + 4 + 8 {
                    b.send(active.clone());
                }
                b.send(row.src_alignment.iter().cloned().sum::<AB::VarMaybeExt>());
                let partial = row.dst_alignment.iter().cloned().sum::<AB::VarMaybeExt>();
                b.send(active.clone() - partial.clone());
                for _ in 0..7 {
                    b.send(active.clone());
                }
                b.send(partial.clone());
                b.send(partial);
            }
            Self::MultiplyLow => {
                b.recv(main[0].clone());
                for _ in 0..4 + 32 + 16 * 3 {
                    b.send(main[0].clone());
                }
            }
            Self::DivRem => aligned::divrem::lookup(b, main),
            Self::Shift => aligned::shift::lookup(b, main),
            _ => AlignedRow::for_kind(*self).lookup(b, main),
        }
    }
}

fn copy_output(words: &[u32; 17], src_align: usize, dst_align: usize) -> [u8; 36] {
    let mut output = [0; 36];
    output[..4].copy_from_slice(&words[9].to_le_bytes());
    output[32..].copy_from_slice(&words[10].to_le_bytes());
    for (i, out) in output[dst_align..dst_align + 32].iter_mut().enumerate() {
        let at = src_align + 31 - i;
        *out = (words[at / 4] >> (8 * (at % 4))) as u8;
    }
    output
}

fn mul_output(words: &[u32; 17]) -> ([u16; 16], [u16; 16]) {
    let (mut product, mut carry) = ([0; 16], [0; 16]);
    let mut coefficients = [0u32; 32];
    let lhs: [u8; 32] = std::array::from_fn(|i| words[9 + i / 4].to_le_bytes()[i % 4]);
    let rhs: [u8; 32] = std::array::from_fn(|i| words[i / 4].to_le_bytes()[i % 4]);
    for i in 0..32 {
        for j in 0..32 - i {
            coefficients[i + j] += u32::from(lhs[i]) * u32::from(rhs[j]);
        }
    }
    let mut previous = 0;
    for i in 0..16 {
        let total = coefficients[2 * i] + 256 * coefficients[2 * i + 1] + previous;
        previous = total >> 16;
        product[i] = total as u16;
        carry[i] = previous as u16;
    }
    (product, carry)
}

pub(crate) fn effects(ev: &Event, mut emit: impl FnMut(Effect)) {
    let (dst, src) = (ev.arg0, ev.arg1);
    let mut emit_site = |address: u32, site: usize, write_kind, before, after| {
        emit(Effect { address, step: ev.step, site: site as u16, write_kind, before, after });
    };
    if ev.words.len() == 40 {
        let [x, y, m, quotient, remainder]: &[[u32; 8]; 5] =
            ev.words.as_chunks().0.try_into().unwrap();
        let add = ev.code == SyscallCode::UINT256_ADDMOD;
        let second = if add { src + 32 } else { dst };
        let output = if add { dst } else { dst + 32 };
        let input_kind = if add { WriteKind::Read } else { WriteKind::SubWrite };
        let output_kind = if add { WriteKind::SubWrite } else { WriteKind::FullOverwrite };
        for i in 0..8 {
            emit_site(src + 4 * i as u32, i, WriteKind::Read, y[i], y[i]);
            emit_site(
                second + 4 * i as u32,
                8 + i,
                input_kind,
                x[i],
                if add { x[i] } else { quotient[i] },
            );
            emit_site(output + 4 * i as u32, 16 + i, output_kind, m[i], remainder[i]);
        }
        return;
    }
    let words: &[u32; 17] = ev.words.try_into().unwrap();
    if let Some(op) = abi::syscalls::Shift256::from_code(ev.code as u32) {
        let shift: &[u32; 8] = words[..8].try_into().unwrap();
        let input: &[u32; 8] = words[9..].try_into().unwrap();
        let output = op.destination(input, op.amount(src, shift));
        for i in 0..8 {
            if !op.scalar() {
                emit_site(src + 4 * i as u32, i, WriteKind::Read, shift[i], shift[i]);
            }
            emit_site(dst + 4 * i as u32, 8 + i, WriteKind::SubWrite, input[i], output[i]);
        }
        return;
    }
    if let Some(op) = abi::syscalls::Aligned256::from_code(ev.code as u32) {
        use abi::syscalls::Aligned256;
        let old_dst: &[u32; 8] = words[9..].try_into().unwrap();
        let old_src: &[u32; 8] = words[..8].try_into().unwrap();
        let dst_site = if op == Aligned256::IsZero { 0 } else { 8 };
        if op != Aligned256::IsZero {
            for i in 0..8 {
                let (kind, new) = if op == Aligned256::Swap {
                    (WriteKind::SubWrite, old_dst[i])
                } else {
                    (WriteKind::Read, old_src[i])
                };
                emit_site(src + 4 * i as u32, i, kind, old_src[i], new);
            }
        }
        for (i, new) in op.destination(old_dst, old_src).into_iter().enumerate() {
            emit_site(dst + 4 * i as u32, dst_site + i, WriteKind::SubWrite, old_dst[i], new);
        }
        return;
    }
    let copy = ev.code == SyscallCode::REVERSE_COPY32;
    for (i, &value) in words.iter().take(8 + usize::from(copy && src & 3 != 0)).enumerate() {
        emit_site((src & !3) + 4 * i as u32, i, WriteKind::Read, value, value);
    }
    if copy {
        let dst_align = (dst & 3) as usize;
        let output = copy_output(words, (src & 3) as usize, dst_align);
        for (i, bytes) in output.chunks_exact(4).take(8 + usize::from(dst_align != 0)).enumerate() {
            let (kind, old) = if dst_align != 0 && (i == 0 || i == 8) {
                (WriteKind::SubWrite, words[9 + i / 8])
            } else {
                (WriteKind::FullOverwrite, 0)
            };
            emit_site(
                (dst & !3) + 4 * i as u32,
                9 + i,
                kind,
                old,
                u32::from_le_bytes(bytes.try_into().unwrap()),
            );
        }
    } else {
        let (product, _) = mul_output(words);
        for i in 0..8 {
            let value = u32::from(product[2 * i]) | (u32::from(product[2 * i + 1]) << 16);
            emit_site(dst + 4 * i as u32, 8 + i, WriteKind::SubWrite, words[9 + i], value);
        }
    }
}

fn fill_header<const N: usize>(row: &mut Header<F, N>, ev: &Event, byte: &mut impl ByteRecord) {
    let limbs = |word: u32| {
        [F::from_canonical_u16(word as u16), F::from_canonical_u16((word >> 16) as u16)]
    };
    row.active = F::one();
    row.step = limbs(ev.step);
    for (out, addr) in [(&mut row.dst, ev.arg0), (&mut row.src, ev.arg1)] {
        out.arg_high = limbs(addr)[1];
        let low = (addr as u16) >> 2;
        out.aligned_low = F::from_canonical_u16(low);
        out.high = std::array::from_fn(|i| {
            F::from_canonical_u32(((addr & !3) + 4 * (i + 1) as u32) >> 16)
        });
        byte.add_bit_range_check(low, 14);
        byte.add_bit_range_check((addr >> 16) as u16, 15);
    }
}

pub(crate) fn populate(values: &mut [F], ev: &Event, byte: &mut impl ByteRecord) {
    if ev.words.len() == 40 {
        let words = ev.words.as_chunks().0.try_into().unwrap();
        return aligned::divrem::populate(values, ev, words, byte);
    }
    let words: &[u32; 17] = ev.words.try_into().unwrap();
    if abi::syscalls::Shift256::from_code(ev.code as u32).is_some() {
        return aligned::shift::populate(values, ev, words, byte);
    }
    if let Some(op) = abi::syscalls::Aligned256::from_code(ev.code as u32) {
        return aligned::populate(values, ev, words, op, byte);
    }
    if ev.code == SyscallCode::REVERSE_COPY32 {
        let row: &mut CopyRow<F> = values.borrow_mut();
        fill_header(&mut row.header, ev, byte);
        let (s, d) = ((ev.arg1 & 3) as usize, (ev.arg0 & 3) as usize);
        if s != 0 {
            row.src_alignment[s - 1] = F::one();
        }
        if d != 0 {
            row.dst_alignment[d - 1] = F::one();
        }
        for (out, &word) in row.source.chunks_exact_mut(4).zip(words) {
            let bytes = word.to_le_bytes();
            out.copy_from_slice(&bytes.map(F::from_canonical_u8));
            byte.add_u8_range_checks(&bytes);
        }
        for (out, word) in row.before.iter_mut().zip(&words[9..11]) {
            let bytes = word.to_le_bytes();
            *out = bytes.map(F::from_canonical_u8);
            byte.add_u8_range_checks(&bytes);
        }
        let pair = 4 * s + d;
        if pair != 0 {
            row.alignment_pairs[pair - 1] = F::one();
        }
        row.after = copy_output(words, s, d).map(F::from_canonical_u8);
    } else {
        let row: &mut MulRow<F> = values.borrow_mut();
        fill_header(&mut row.header, ev, byte);
        for (out, words) in [(&mut row.rhs, &words[..8]), (&mut row.lhs, &words[9..])] {
            for (bytes, &word) in out.chunks_exact_mut(4).zip(words) {
                let limbs = word.to_le_bytes();
                bytes.copy_from_slice(&limbs.map(F::from_canonical_u8));
                byte.add_u8_range_checks(&limbs);
            }
        }
        let (product, carry) = mul_output(words);
        row.product = product.map(F::from_canonical_u16);
        row.carry = carry.map(F::from_canonical_u16);
        byte.add_u16_range_checks(&product);
        for carry in carry {
            byte.add_bit_range_check(carry, 13);
        }
    }
}
