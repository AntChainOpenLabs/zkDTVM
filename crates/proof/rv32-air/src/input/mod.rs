//! Native chronological Input calls. Queue preimages are proved by the same
//! packet's BLAKE provider; prefix/frame authorization uses the global ledger.
//!
//! Constraint specification
//! An active input row binds a chronological CPU call and its guest step.
//! The flags select the supported input, output, or termination operation.
//! The oracle is the only call that may prepend hint frames.
//! Queue transitions bind the rank, length, and digest of each frame.
//! Queue hashes are published by the BLAKE3 event provider.
//! Prefix and frame rows authenticate the origin of each hinted memory word.
//! Word rows range-check bytes and zero the unused tail of the final word.
//! The HALT call binds the exit code and committed output digest.
//! Cuts carry the ordered queue and statement state between packets.

use crate::{
    gadgets::{field::lt_u16::FieldLtU16, is_zero_op_gate_constraints, IsZeroOperation},
    precompiles::ram::{precompute_pointer_high, record_pointer_high},
};
use core::{
    borrow::{Borrow, BorrowMut},
    mem::size_of,
};
use curves::params::Length;
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use prover_core::{
    engine::trace::{CompressedMatrix, PaddingRow},
    ir::air::{NativeAir, NativeAirBuilder, RowColumn},
    protocol::Val as F,
    schema::{
        input::{queue_empty, queue_node_words, CallState},
        manifest::tree::{Digest, NativeHasher},
    },
    InteractionKind, Word,
};
use rv32::{byte::ByteRecord, ByteOpcode};

mod calls;
pub use calls::*;
mod prefix;
pub use prefix::*;
mod frame;
pub use frame::*;
mod words;
pub use words::*;

fn c<AB: NativeAirBuilder>(value: u32) -> AB::VarMaybeExt {
    AB::F::from_canonical_u32(value).into()
}
fn scalar<T: AbstractField>(pair: &[T; 2]) -> T {
    pair[0].clone() + pair[1].clone() * T::from_canonical_u32(65536)
}
fn limbs(value: u32) -> [F; 2] {
    [F::from_canonical_u16(value as u16), F::from_canonical_u16((value >> 16) as u16)]
}
