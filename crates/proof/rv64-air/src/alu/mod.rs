//! Standalone external ALU chips receiving 15-field RV64 CPU effects.
//!
//! Constraint specification
//! Each active lane consumes an opcode and two operands from the CPU effect bus.
//! The effect tuple contains the original execution step and destination word.
//! Bitwise lanes evaluate one operation on each pair of input bytes.
//! Shift rows bind the one-hot shift amount and preserve the original right operand.
//! Multiply lanes certify the carry chain for low and high products.
//! Division rows bind quotient and remainder to their signed or unsigned operands.
//! Byte and bit lookups bound all decomposed operands and intermediate values.
//! Inactive lanes send no multiplicities into the lookup ledger.
//! CPU writeback uses the same certified destination limbs.

use core::{
    borrow::{Borrow, BorrowMut},
    mem::size_of,
};

use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use protocol::InteractionKind;
use prover_core::KoalaBear;
use prover_core::{
    engine::trace::{CompressedMatrix, PaddingRow},
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
};
use rv64::{
    byte::{ByteCounts, ByteLookupEvent, ByteRecord},
    ByteOpcode, Opcode,
};

use crate::cpu::{EFFECT_BITWISE, EFFECT_MULDIV, EFFECT_SHIFT};

type Val = KoalaBear;

fn step_limbs(step: u32) -> [Val; 2] {
    [Val::from_canonical_u16(step as u16), Val::from_canonical_u16((step >> 16) as u16)]
}

fn c<AB: NativeAirBuilder>(v: u32) -> AB::VarMaybeExt {
    AB::F::from_canonical_u32(v).into()
}

fn effect_kind_val<AB: NativeAirBuilder>(kind: u32) -> AB::VarMaybeExt {
    c::<AB>(kind)
}

fn byte_kind<AB: NativeAirBuilder>() -> AB::VarMaybeExt {
    c::<AB>(InteractionKind::Byte as u32)
}

fn limbs_from_bytes<AB: NativeAirBuilder>(bytes: &[AB::VarMaybeExt; 8]) -> [AB::VarMaybeExt; 4] {
    let base = c::<AB>(256);
    core::array::from_fn(|i| bytes[2 * i].clone() + base.clone() * bytes[2 * i + 1].clone())
}

pub mod bitwise;
pub mod byte_mem;
pub mod divrem;
pub mod mul;
pub mod shift;
pub mod wide_high;

fn fill_spans<F: Send, T: Sync>(
    counts: &mut rv64::byte::ByteCounts,
    main: &mut [F],
    spans: &[&[T]],
    records_per_row: usize,
    cols_per_row: usize,
    grain: usize,
    fill: impl Fn(&mut crate::bytes::ByteBatch<'_, '_>, &mut [F], &[T]) + Sync + Send,
) {
    use p3_maybe_rayon::prelude::*;
    let mut remaining = main;
    let mut batches = spans
        .iter()
        .flat_map(|span| span.chunks(grain))
        .map(|records| {
            let rows = remaining
                .split_off_mut(..(records.len() / records_per_row) * cols_per_row)
                .unwrap();
            (rows, records)
        })
        .collect::<Vec<_>>();
    if batches.len() == 1 {
        let (rows, records) = batches.pop().unwrap();
        fill(&mut crate::bytes::ByteBatch::Serial(counts), rows, records);
    } else {
        crate::bytes::fill_parallel(
            counts,
            batches.into_par_iter(),
            |bytes, _: &mut (), (rows, records)| fill(bytes, rows, records),
        );
    }
}
