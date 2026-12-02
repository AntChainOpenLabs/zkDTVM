//! STARK-based primitives for proof generation and verification over AIRs.

#![allow(clippy::field_reassign_with_default)]

extern crate self as prover_core;

pub mod engine;
pub mod ir;
pub mod protocol;
pub mod schema;

pub use ::protocol::{interaction::InteractionKind, pins::PROOF_MAX_NUM_PVS};
pub use engine::{framework::*, lookup::*};
pub use ir::word::*;
pub use pcs::koalabear::KoalaBear;
pub use protocol::traits::{Challenge, Challenger, ProofProtocol, Val, ZeroCommitment};

/// Check before collecting detailed proof diagnostics.
#[inline]
pub fn diag_enabled() -> bool {
    tracing::enabled!(target: "zkdtvm::diagnostics", tracing::Level::DEBUG)
}
