pub mod batch_eq;
pub mod coefficient;
pub(crate) mod common;
pub mod compact;
pub mod group;
pub mod input;
pub mod layout;
pub mod merkle;
pub mod prefix;
pub mod prelude;
pub mod query;
pub mod round;
pub mod terminal;
pub mod twiddle;

pub use twiddle::WhirTwiddleTableAir;

/// Original PCS roots and transcript tapes within one verifier. A logical
/// child may own several roots; this is independent of reduction-node arity.
pub const CORE_SOURCE_CONTEXT_CAPACITY: usize = 31;
