//! Fixed proof parameters and the suites that consume them.
pub mod authority;
pub mod blake3;
pub mod canonical;
mod config;
pub mod hash;
pub mod spec;
pub mod staged;
mod suite;
pub mod traits;
pub mod transcript;
pub use config::*;
pub use suite::*;

pub type CoreHash = hash::Blake3_256;
pub type HartSuite = CompactProtocol<CoreStage, false>;
pub type NativeRecursiveSuite = CompactProtocol<RecursiveStage, false>;
pub type NativeCompositeApexSuite = CompactProtocol<CompositeApexStage, false>;
pub type TerminalSuite = SealSuite;

pub mod statement;

pub use ::protocol::pins::SEAL_COLUMN_ALIGNMENT;
