//! Constraint specification
//! The chip kind fixes both the row layout and its arithmetic constraints.
//! Equality and addition use aligned blocks, multiplication checks the low
//! product, and shifts and division bind their own call and memory tuples.
//! Short and projected forms use the same dispatch for width and evaluation.

use super::*;
use crate::{
    numeric::{Kernel, NumericAir},
    precompiles::direct::fixed256::aligned,
};
use abi::syscalls::Aligned256;
use prover_core::ir::air::AirSchema;
include!("fixed_writer.rs");
pub fn aligned_widths(kind: Kind) -> Option<Vec<u8>> {
    matches!(kind, Kind::EqIsZero256 | Kind::AddSubCmp256).then(|| aligned::storage_widths(kind))
}
pub(super) fn width(kind: Kind) -> Option<usize> {
    Some(match kind {
        Kind::EqIsZero256 | Kind::AddSubCmp256 => aligned::width(kind),
        Kind::ShortMulLo | Kind::Uint256MulLo => mul_lo::width(kind),
        Kind::Shift256 | Kind::ShortShift | Kind::Uint256DivRem | Kind::ProjectedDivRem => {
            shift_div::width(kind)
        }
        _ => return None,
    })
}
pub(super) fn build<AB: NativeAirBuilder<F = F>>(b: &mut AB, kind: Kind) {
    match kind {
        Kind::EqIsZero256 | Kind::AddSubCmp256 => aligned::build(b, kind),
        Kind::ShortMulLo | Kind::Uint256MulLo => mul_lo::build(b, kind),
        Kind::Shift256 | Kind::ShortShift | Kind::Uint256DivRem | Kind::ProjectedDivRem => {
            shift_div::build(b, kind)
        }
        _ => unreachable!("non-fixed profile"),
    }
}
