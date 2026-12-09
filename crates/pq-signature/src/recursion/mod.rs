//! Signature-specific single-GPU recursive proving stack
//! (`Direct`, `LeafSeal{Single,Pair,Quad}`, `LeafFold(1..=8) -> TreeFold(2..=4)* -> FoldSeal(1..=2)`).

pub(crate) mod circuits;
pub(crate) mod compact_reader;
pub(crate) mod engine;

pub use engine::{
    cpu_backend, default_working_set, PqBackend, PqCert, PqCertKind, PqEngine, PqSeal,
};
