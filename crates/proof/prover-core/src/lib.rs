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

/// Check whether witness timing is enabled. The first check with debug diagnostics
/// active caches the presence of `ZKDTVM_WITNESS_TIMING`.
pub fn witness_diagnostics() -> bool {
    static WITNESS_TIMING: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

    diag_enabled()
        && *WITNESS_TIMING.get_or_init(|| std::env::var_os("ZKDTVM_WITNESS_TIMING").is_some())
}
