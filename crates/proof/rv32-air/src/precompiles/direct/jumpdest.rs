//! Aligned EVM bytecode scanning and its immutable byte transition dictionary.
use abi::memory_precompile::{jumpdest_bitmap, jumpdest_transition};
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::AbstractField;
use p3_matrix::dense::RowMajorMatrix;
use prover_core::KoalaBear as F;
use prover_core::{
    engine::{
        global_rows::AdjacentRelation,
        trace::{CompressedMatrix, PaddingRow},
    },
    ir::air::{NativeAirBuilder, RowColumn},
};
use rv32::{byte::ByteRecord, native_record::WriteKind, syscalls::SyscallCode};

use super::memory_stream::WitnessValue;
use crate::{
    bytes::air::{bit_range_precompute_lc, u16_range_precompute_lc},
    numeric::Event,
    ram::Effect,
    relations,
};

pub const NAME: &str = "Jumpdest";
pub use prover_core::engine::fixed::{
    JUMPDEST_FSM_HEIGHT as DICTIONARY_LOG_HEIGHT, JUMPDEST_FSM_NAME as DICTIONARY,
};
pub const DICTIONARY_ROWS: usize = 1 << DICTIONARY_LOG_HEIGHT;

#[derive(AlignedBorrow)]
#[repr(C)]
struct Row<T> {
    active: T,
    first: T,
    more: T,
    step: [T; 2],
    remaining: T,
    src: [T; 2],
    dst: [T; 2],
    descriptor: [T; 2],
    length: [T; 2],
    src_carries: [T; 7],
    descriptor_carry: T,
    upper_slack: [T; 3],
    low_page: [T; 3],
    lower_slack: [T; 3],
    incoming: [T; 6],
    outgoing: [T; 6],
    code: [T; 32],
    skip: [T; 33],
    bitmap: [T; 32],
}
pub const WIDTH: usize = size_of::<Row<u8>>();

pub(crate) fn storage_widths() -> Vec<u8> {
    let mut widths = vec![1; WIDTH];
    widths[offset_of!(Row<u8>, step)..offset_of!(Row<u8>, src_carries)].fill(2);
    for offset in [offset_of!(Row<u8>, upper_slack), offset_of!(Row<u8>, lower_slack)] {
        widths[offset..offset + 3].fill(2);
    }
    for offset in [offset_of!(Row<u8>, incoming), offset_of!(Row<u8>, outgoing)] {
        widths[offset..offset + 6].copy_from_slice(&[2, 2, 4, 4, 2, 1]);
    }
    widths
}

macro_rules! link {
    ($i:expr) => {
        AdjacentRelation {
            outgoing: &[(offset_of!(Row<u8>, outgoing) + $i, 1)],
            incoming: &[(offset_of!(Row<u8>, incoming) + $i, 1)],
            incoming_constant: 0,
            terminal_zero: true,
        }
    };
}
pub const ADJACENT: &[AdjacentRelation] = &[
    AdjacentRelation {
        outgoing: &[(offset_of!(Row<u8>, more), 1)],
        incoming: &[(offset_of!(Row<u8>, active), 1), (offset_of!(Row<u8>, first), -1)],
        incoming_constant: 0,
        terminal_zero: true,
    },
    link!(0),
    link!(1),
    link!(2),
    link!(3),
    link!(4),
    link!(5),
];

fn c<AB: NativeAirBuilder>(v: u32) -> AB::VarMaybeExt {
    AB::F::from_canonical_u32(v).into()
}
fn offset<AB: NativeAirBuilder>(
    word_address: &[AB::VarMaybeExt; 2],
    i: usize,
    carry: AB::VarMaybeExt,
) -> [AB::VarMaybeExt; 2] {
    [
        c::<AB>(4) * word_address[0].clone() + c::<AB>(4 * i as u32)
            - c::<AB>(65536) * carry.clone(),
        word_address[1].clone() + carry,
    ]
}

fn ram<AB: NativeAirBuilder>(
    b: &mut AB,
    step: &[AB::VarMaybeExt; 2],
    site: u32,
    address: [AB::VarMaybeExt; 2],
    read: bool,
    word: [AB::VarMaybeExt; 2],
) {
    let before = if read { word.clone() } else { [AB::zero_maybe(), AB::zero_maybe()] };
    b.retain_request_lookup(
        c::<AB>(relations::Relation::RamEffect as u32),
        [
            step[0].clone(),
            step[1].clone(),
            c::<AB>(site),
            address[0].clone(),
            address[1].clone(),
            c::<AB>(if read { WriteKind::Read } else { WriteKind::FullOverwrite } as u32),
            before[0].clone(),
            before[1].clone(),
            word[0].clone(),
            word[1].clone(),
        ],
    );
}

pub fn reserved() -> Vec<RowColumn> {
    (0..WIDTH).map(RowColumn::Main).collect()
}

pub fn precompute<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let r: &Row<AB::VarMaybeExt> = main.as_slice().borrow();
    let z = AB::zero_maybe();
    let src = offset::<AB>(&r.src, 0, z.clone());
    let dst = offset::<AB>(&r.dst, 0, z.clone());
    let desc = offset::<AB>(&r.descriptor, 0, z.clone());
    let code = c::<AB>(SyscallCode::JUMPDEST_SCAN as u32);
    b.retain_request_lookup(
        c::<AB>(relations::Relation::NumericCall as u32),
        [
            r.step[0].clone(),
            r.step[1].clone(),
            code.clone(),
            z.clone(),
            src[0].clone(),
            src[1].clone(),
            desc[0].clone(),
            desc[1].clone(),
            code,
            z.clone(),
        ],
    );
    ram(b, &r.step, 0, desc, true, dst.clone());
    ram(
        b,
        &r.step,
        1,
        offset::<AB>(&r.descriptor, 1, r.descriptor_carry.clone()),
        true,
        r.length.clone(),
    );
    for i in 0..8 {
        let carry = if i == 0 { z.clone() } else { r.src_carries[i - 1].clone() };
        let bytes = &r.code[4 * i..4 * i + 4];
        ram(
            b,
            &r.step,
            2,
            offset::<AB>(&r.src, i, carry),
            true,
            [
                bytes[0].clone() + c::<AB>(256) * bytes[1].clone(),
                bytes[2].clone() + c::<AB>(256) * bytes[3].clone(),
            ],
        );
    }
    let bits = |start| {
        r.bitmap[start..start + 16]
            .iter()
            .enumerate()
            .map(|(i, bit)| c::<AB>(1 << i) * bit.clone())
            .sum()
    };
    ram(b, &r.step, 3, dst, false, [bits(0), bits(16)]);
    u16_range_precompute_lc(b, r.remaining.clone());
    for address in [&r.src, &r.dst, &r.descriptor] {
        bit_range_precompute_lc(b, address[0].clone(), c::<AB>(14));
        bit_range_precompute_lc(b, address[1].clone(), c::<AB>(15));
    }
    for slack in &r.upper_slack {
        bit_range_precompute_lc(b, slack.clone(), c::<AB>(15));
    }
    for slack in &r.lower_slack {
        bit_range_precompute_lc(b, slack.clone(), c::<AB>(15));
    }
    u16_range_precompute_lc(b, r.length[0].clone());
    bit_range_precompute_lc(b, r.length[1].clone(), c::<AB>(5));
    for i in 0..32 {
        transition(
            b,
            [r.skip[i].clone(), r.code[i].clone(), r.skip[i + 1].clone(), r.bitmap[i].clone()],
        );
    }
}

fn transition<AB: NativeAirBuilder>(b: &mut AB, tuple: [AB::VarMaybeExt; 4]) {
    let denominator =
        b.lookup_denominator(c::<AB>(::protocol::interaction::JUMPDEST_FSM_BUS), tuple);
    b.retain_precomputed(denominator);
}

pub fn eval<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let r: &Row<AB::VarMaybeExt> = main.borrow();
    let one = AB::one_maybe();
    for flag in
        [&r.active, &r.first, &r.more, &r.descriptor_carry].into_iter().chain(&r.src_carries)
    {
        b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
    }
    for flag in [&r.first, &r.more] {
        b.assert_zero(flag.clone() * (one.clone() - r.active.clone()));
    }
    let continuation = r.active.clone() - r.first.clone();
    b.assert_zero(b.is_first_row() * continuation.clone());
    b.assert_zero((r.active.clone() - r.more.clone()) * (r.remaining.clone() - one.clone()));
    b.assert_zero(r.first.clone() * r.skip[0].clone());
    b.assert_zero(
        r.first.clone()
            * (c::<AB>(32) * r.remaining.clone()
                - r.length[0].clone()
                - c::<AB>(65536) * r.length[1].clone()),
    );
    for (i, address, carry) in [
        (0, &r.src, r.src_carries[6].clone()),
        (1, &r.dst, AB::zero_maybe()),
        (2, &r.descriptor, r.descriptor_carry.clone()),
    ] {
        let enabled = if i == 2 { &r.first } else { &r.active };
        b.assert_zero(
            enabled.clone()
                * (address[1].clone() + carry + r.upper_slack[i].clone() - c::<AB>(0x7eff)),
        );
        let low_page = r.low_page[i].clone();
        b.assert_zero(low_page.clone() * (low_page.clone() - enabled.clone()));
        b.assert_zero(low_page.clone() * address[1].clone());
        b.assert_zero(
            low_page.clone() * (address[0].clone() - c::<AB>(8) - r.lower_slack[i].clone()),
        );
        b.assert_zero(
            (enabled.clone() - low_page)
                * (address[1].clone() - one.clone() - r.lower_slack[i].clone()),
        );
    }
    let word_index =
        |address: &[AB::VarMaybeExt; 2]| address[0].clone() + c::<AB>(16384) * address[1].clone();
    let src = word_index(&r.src);
    let dst = word_index(&r.dst);
    let incoming = [
        r.step[0].clone(),
        r.step[1].clone(),
        src.clone(),
        dst.clone(),
        r.remaining.clone(),
        r.skip[0].clone(),
    ];
    let outgoing = [
        r.step[0].clone(),
        r.step[1].clone(),
        src + c::<AB>(8),
        dst + one.clone(),
        r.remaining.clone() - one,
        r.skip[32].clone(),
    ];
    for i in 0..incoming.len() {
        b.assert_eq(r.incoming[i].clone(), continuation.clone() * incoming[i].clone());
        b.assert_eq(r.outgoing[i].clone(), r.more.clone() * outgoing[i].clone());
    }
}

pub fn lookup<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let r: &Row<AB::VarMaybeExt> = main.borrow();
    b.recv(r.first.clone());
    for _ in 0..2 {
        b.send(r.first.clone());
    }
    for _ in 0..10 {
        b.send(r.active.clone());
    } // Code, output and remaining length.
    for active in [&r.active, &r.active, &r.first] {
        b.send(active.clone());
        b.send(active.clone());
    }
    for active in
        [&r.active, &r.active, &r.first, &r.active, &r.active, &r.first, &r.first, &r.first]
    {
        b.send(active.clone());
    }
    for _ in 0..32 {
        b.send(r.active.clone());
    }
}

pub fn dictionary_precompute<AB: NativeAirBuilder>(b: &mut AB) {
    let tuple: [_; 4] = b.preprocessed().to_vec().try_into().ok().unwrap();
    transition(b, tuple);
}

pub fn dictionary_prep() -> CompressedMatrix<F> {
    let mut values = vec![F::zero(); DICTIONARY_ROWS * 4];
    for (index, row) in values.chunks_exact_mut(4).take(33 * 256).enumerate() {
        let skip = (index / 256) as u8;
        let byte = index as u8;
        let (next, bit) = jumpdest_transition(skip, byte);
        row.copy_from_slice(&[skip, byte, next, u8::from(bit)].map(F::from_canonical_u8));
    }
    CompressedMatrix::from_full_matrix_no_padding(RowMajorMatrix::new(values, 4))
}

fn limbs<T: WitnessValue>(value: u32) -> [T; 2] {
    [T::integer(u32::from(value as u16)), T::integer(value >> 16)]
}
fn address<T: WitnessValue>(value: u32) -> [T; 2] {
    [T::integer(u32::from((value as u16) >> 2)), field(value >> 16)]
}
fn field<T: WitnessValue>(value: u32) -> T {
    T::integer(value)
}

pub(crate) fn populate<T: WitnessValue>(
    values: &mut [T],
    event: &Event,
    bytes: &mut impl ByteRecord,
    mut count: impl FnMut(usize),
) {
    let words = event.words;
    let chunks = words[1] / 32;
    let mut skip = 0;
    for (i, (row, code)) in
        values.chunks_exact_mut(WIDTH).zip(words[2..].chunks_exact(8)).enumerate()
    {
        let i = i as u32;
        let row: &mut Row<T> = row.borrow_mut();
        let src = event.arg0 + i * 32;
        let dst = words[0] + i * 4;
        let remain = chunks - i;
        row.active = T::integer(1);
        row.first = T::flag(i == 0);
        row.more = T::flag(remain > 1);
        row.step = limbs(event.step);
        row.remaining = field(remain);
        row.src = address(src);
        row.dst = address(dst);
        row.src_carries =
            core::array::from_fn(|j| T::flag((src + 4 * (j as u32 + 1)) >> 16 != src >> 16));
        let slack = |p: u32| 0x7eff - (p >> 16);
        row.upper_slack[0] = field(slack(src + 28));
        row.upper_slack[1] = field(slack(dst));
        for (j, p) in [src, dst, if i == 0 { event.arg1 } else { 0 }].into_iter().enumerate() {
            if p == 0 {
                continue;
            }
            let lo = (p as u16) >> 2;
            let hi = (p >> 16) as u16;
            let lower = if hi == 0 { lo - 8 } else { hi - 1 };
            row.low_page[j] = T::flag(hi == 0);
            row.lower_slack[j] = T::integer(u32::from(lower));
            bytes.add_bit_range_check(lo, 14);
            bytes.add_bit_range_check(hi, 15);
            bytes.add_bit_range_check(lower, 15);
        }
        bytes.add_bit_range_check(slack(src + 28) as u16, 15);
        bytes.add_bit_range_check(slack(dst) as u16, 15);
        bytes.add_u16_range_check(remain as u16);
        if i == 0 {
            let ptr = event.arg1;
            row.descriptor = address(ptr);
            row.descriptor_carry = T::flag((ptr + 4) >> 16 != ptr >> 16);
            row.length = limbs(words[1]);
            row.upper_slack[2] = field(slack(ptr + 4));
            bytes.add_bit_range_check(slack(ptr + 4) as u16, 15);
            bytes.add_u16_range_check(words[1] as u16);
            bytes.add_bit_range_check((words[1] >> 16) as u16, 5);
        } else {
            row.incoming = [
                row.step[0],
                row.step[1],
                field(src / 4),
                field(dst / 4),
                field(remain),
                field(skip.into()),
            ];
        }
        row.skip[0] = field(skip.into());
        for (j, byte) in code.iter().flat_map(|w| w.to_le_bytes()).enumerate() {
            count(usize::from(skip) * 256 + usize::from(byte));
            let (next, bit) = jumpdest_transition(skip, byte);
            skip = next;
            row.code[j] = T::byte(byte);
            row.skip[j + 1] = T::byte(skip);
            row.bitmap[j] = T::flag(bit);
        }
        if remain > 1 {
            row.outgoing = [
                row.step[0],
                row.step[1],
                field(src / 4 + 8),
                field(dst / 4 + 1),
                field(remain - 1),
                field(skip.into()),
            ];
        }
    }
}

pub fn trace(counts: Vec<F>) -> CompressedMatrix<F> {
    CompressedMatrix::new(
        RowMajorMatrix::new(counts, 1),
        PaddingRow::Zero { width: 1 },
        DICTIONARY_ROWS,
    )
}

pub fn effects<E>(
    event: &Event,
    mut consume: impl FnMut(Effect) -> Result<(), E>,
) -> Result<(), E> {
    let words = event.words;
    let mut emit = |address, site, write_kind, before, after| {
        consume(Effect { address, step: event.step, site, write_kind, before, after })
    };
    emit(event.arg1, 0, WriteKind::Read, words[0], words[0])?;
    emit(event.arg1 + 4, 1, WriteKind::Read, words[1], words[1])?;
    for (i, &code) in words[2..].iter().enumerate() {
        emit(event.arg0 + 4 * i as u32, 2, WriteKind::Read, code, code)?;
    }
    let mut skip = 0;
    for (i, code) in words[2..].chunks_exact(8).enumerate() {
        emit(
            words[0] + 4 * i as u32,
            3,
            WriteKind::FullOverwrite,
            0,
            jumpdest_bitmap(code, &mut skip),
        )?;
    }
    Ok(())
}
