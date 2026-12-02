//! Recursion configuration boundary.

use prover_core::protocol::{self, traits::OpeningProof, SealSuite};

pub use prover_core::protocol::NativeRecursiveSuite;
/// The BLAKE3 stacked config for the final Seal proof.
pub type TerminalSuite = SealSuite;
pub type F = prover_core::Val;
pub type EF = prover_core::Challenge;

pub type ChildOpeningProof = OpeningProof<NativeRecursiveSuite>;

/// Active KoalaBear challenge extension dimension.
pub use ::protocol::pins::CHALLENGE_EXTENSION_DEGREE as D_EF;

// Compile-time pin ensuring prover-core Seal PCS parameters never drift from whir-verify.
const _: () = {
    use ::protocol::pins::SEAL_COLUMN_ALIGNMENT;
    use prover_core::protocol::{SEAL_MAX_ORIGINAL_LOG_HEIGHT, SEAL_STACK_LOG_HEIGHT};
    assert!(SEAL_STACK_LOG_HEIGHT == whir_verify::STACK_LOG_HEIGHT);
    assert!(SEAL_COLUMN_ALIGNMENT == whir_verify::COLUMN_ALIGNMENT);
    assert!(SEAL_MAX_ORIGINAL_LOG_HEIGHT == whir_verify::MAX_ORIGINAL_LOG_HEIGHT as usize);
    assert!(whir_verify::FINAL_POLY_LOG_HEIGHT == 8);
    assert!(whir_verify::NUM_ROUNDS == 3);
    assert!(whir_verify::OOD_SAMPLES == 2);
    assert!(whir_verify::QUERY_COUNTS[0] == 63);
    assert!(whir_verify::QUERY_COUNTS[1] == 35);
    assert!(whir_verify::QUERY_COUNTS[2] == 24);
    assert!(whir_verify::CODEWORD_LOG_HEIGHT as usize == SEAL_STACK_LOG_HEIGHT + 4);
    assert!(whir_verify::BATCH_WORK == 25);
    assert!(whir_verify::FOLD_WORK == 22);
    assert!(whir_verify::QUERY_WORK == 20);
    assert!(whir_verify::MAX_PHYSICAL_WIDTH == 1200);
};

/// Configuration of the child being verified. Bridge and Fold proofs both use Recursive;
/// this is distinct from the four pipeline stages and the terminal Seal output config.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ChildVerifierConfig {
    Core,
    Recursive,
    Apex,
}
impl ChildVerifierConfig {
    pub(crate) const fn class(self) -> protocol::ConfigClass {
        match self {
            Self::Core => protocol::ConfigClass::Hart,
            Self::Recursive => protocol::ConfigClass::Recursive,
            Self::Apex => protocol::ConfigClass::Apex,
        }
    }
    pub const fn compact_geometry(self) -> pcs::whir::paired::CompactGeometry {
        self.class().compact_geometry()
    }
}
