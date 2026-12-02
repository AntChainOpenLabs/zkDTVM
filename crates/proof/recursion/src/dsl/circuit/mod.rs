//! Fixed arithmetic programs for verifier replay. Only compile-time constants
//! may remove operations; private values never choose a gate or source identity.

mod compile;
mod ir;
mod replay;

pub use compile::compile;
pub use ir::{Binding, BindingKind, Gate, Input, Operation, Program, Witness};
pub(crate) use replay::with_replayed_values;
pub use replay::{
    bind, bind_public, bind_transcript, bind_when, bind_whole, execute, execute_recording,
    ExecutionPlan, ReplayTape, Variable,
};
