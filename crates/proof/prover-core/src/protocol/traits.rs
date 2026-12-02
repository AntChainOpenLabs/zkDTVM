use p3_matrix::Dimensions;
use pcs::whir::{
    mlpcs::{MlCommitOptions, MlPCS},
    transcript::{CanObserve, CanSample, CanSampleBits, FieldChallenger, GrindingChallenger},
    PairedBatchKind,
};
use serde::{de::DeserializeOwned, Serialize};

pub use crate::protocol::{Challenge, Val};

// PCS-related types
pub type Challenger<S> = <S as ProofProtocol>::Challenger;
pub type Commitment<S> = <<S as ProofProtocol>::Pcs as MlPCS>::Commitment;
pub type OpeningProof<S> = <<S as ProofProtocol>::Pcs as MlPCS>::BatchProof;
pub type ProverData<S> = <<S as ProofProtocol>::Pcs as MlPCS>::ProverData;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcsLayoutPolicy {
    Compact,
    GenericStacked,
}

#[doc(hidden)]
pub mod sealed {
    pub trait Sealed {}
}

/// Binds the base and challenge fields, PCS, and Fiat-Shamir transcript.
pub trait ProofProtocol:
    sealed::Sealed + 'static + Send + Sync + Serialize + DeserializeOwned + Clone
{
    /// Commitment and opening implementation bound to this suite's fields and challenger.
    type Pcs: MlPCS<
            Field = Val,
            ExtensionField = Challenge,
            ProverData = Self::ProverData,
            Challenger = Self::Challenger,
        > + Sync
        + ZeroCommitment<Self>;

    /// PCS-owned commitment data retained by the prover until opening is complete.
    type ProverData: Clone;

    /// Suite-specific transcript state; sampling/observation order is owned by the driver.
    type Challenger: FieldChallenger<Val>
        + CanObserve<<Self::Pcs as MlPCS>::Commitment>
        + CanSample<Challenge>
        + CanSampleBits<usize>
        + GrindingChallenger<Witness = Val>
        + Clone;

    /// Get the PCS used by this configuration.
    fn pcs(&self) -> &Self::Pcs;
    fn commit_preprocessing_root(
        &self,
        matrices: Vec<&p3_matrix::compressed::CompressedMatrix<Val>>,
        options: MlCommitOptions,
    ) -> Commitment<Self>;
    fn share_cpu_twiddles(
        &mut self,
        _bank: std::sync::Arc<pcs::whir::EvalsTwiddles<crate::protocol::Val>>,
    ) {
    }

    /// The trusted BLAKE3 Seal suite owns the GKR proof format.
    const SEAL_TERMINAL_GKR: bool = false;

    /// Largest trace domain supported by the configured PCS, before its blowup.
    fn max_trace_log_height(&self) -> usize;

    /// Validate the immutable preprocessing and admitted Main/P widths before commitment.
    fn validate_compact_inventory(
        &self,
        _prep: &[(crate::ir::air::ChipIdentity, Dimensions)],
        _main_perm: &[(usize, usize)],
    ) -> Result<(), &'static str> {
        Ok(())
    }

    fn compact_source_log_height() -> usize {
        23
    }
    fn compact_geometry() -> pcs::whir::paired::CompactGeometry {
        pcs::whir::paired::CompactGeometry::CORE
    }

    /// Transcript metadata for the trusted compact key class.
    fn compact_key_metadata(pc_start: Val, digest: &[Val; 16]) -> Vec<Val> {
        let _ = pc_start;
        digest.to_vec()
    }

    /// Commit options for each multilinear PCS commit call.
    fn commit_options(&self) -> MlCommitOptions {
        MlCommitOptions::default()
    }

    fn pcs_layout_policy(&self) -> PcsLayoutPolicy {
        if self.commit_options().stacking.is_some() {
            PcsLayoutPolicy::GenericStacked
        } else {
            PcsLayoutPolicy::Compact
        }
    }

    fn batch_commit_options(
        &self,
        kind: PairedBatchKind,
        stack_height: Option<usize>,
    ) -> MlCommitOptions {
        if self.pcs_layout_policy() == PcsLayoutPolicy::Compact {
            MlCommitOptions::paired_with_geometry(kind, Self::compact_geometry())
        } else {
            self.commit_options_for_stack_log_height(stack_height)
        }
    }

    /// Optional circuit-level PCS stacking height hint.
    ///
    /// This is mainly needed for setup-time preprocessed commitments: those are fixed in the
    /// proving/verifying key before shard-specific main traces are known. Returning
    /// `Some(h)` forces every stacked commit for this circuit to use at least `2^h` rows.
    fn stack_log_height_hint(&self) -> Option<usize> {
        None
    }

    /// Resolve the stack height for one PCS commit batch.
    fn target_stack_log_height(&self, batch_max_log_height: Option<usize>) -> Option<usize> {
        match (self.stack_log_height_hint(), batch_max_log_height) {
            (Some(hint), Some(batch_max)) => Some(hint.max(batch_max)),
            (Some(hint), None) => Some(hint),
            (None, batch_max) => batch_max,
        }
    }

    /// Commit options using a resolved stack height when this PCS configuration enables stacking.
    fn commit_options_for_stack_log_height(
        &self,
        stack_log_height: Option<usize>,
    ) -> MlCommitOptions {
        if self.commit_options().stacking.is_none() {
            return MlCommitOptions::default();
        }

        stack_log_height
            .map_or_else(MlCommitOptions::auto_stacking, MlCommitOptions::stacking_log_height)
    }

    /// Initialize a new challenger.
    fn challenger(&self) -> Self::Challenger;

    /// Canonical commitment fields for VK hashing and transcript adapters.
    fn commitment_fields(commitment: &Commitment<Self>) -> Vec<Val>;

    /// Identity of raw keys and proofs. The trusted suite supplies this value.
    fn suite_identity() -> [u8; 32];

    fn vk_identity_fields() -> Vec<Val> {
        Vec::new()
    }

    fn observe_iopp_root(challenger: &mut Self::Challenger, root: Commitment<Self>) {
        challenger.observe(root);
    }
}

/// Canonical all-zero commitment representation used when a commitment is absent.
/// This sentinel is not a claim that committing to a zero matrix yields this digest.
pub trait ZeroCommitment<S: ProofProtocol> {
    fn zero_commitment(&self) -> Commitment<S>;
}

/// A typed wire guard: decoding cannot reinterpret a key/proof under another suite.
#[derive(Clone, Debug)]
pub struct SuiteIdentity<S>(std::marker::PhantomData<S>);
impl<S> Default for SuiteIdentity<S> {
    fn default() -> Self {
        Self(std::marker::PhantomData)
    }
}
impl<S: ProofProtocol> Serialize for SuiteIdentity<S> {
    fn serialize<T: serde::Serializer>(&self, serializer: T) -> Result<T::Ok, T::Error> {
        S::suite_identity().serialize(serializer)
    }
}
impl<'de, S: ProofProtocol> serde::Deserialize<'de> for SuiteIdentity<S> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let identity = <[u8; 32] as serde::Deserialize>::deserialize(deserializer)?;
        if identity != S::suite_identity() {
            return Err(serde::de::Error::custom(
                "PCS suite identity mismatch (obsolete or different algorithm)",
            ));
        }
        Ok(Self::default())
    }
}
