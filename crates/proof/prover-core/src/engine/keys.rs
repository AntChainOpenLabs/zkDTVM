//! Proving and verifying key types for the sumcheck-based STARK.
//!
//! - [`ProvingKey`]: per-STARK proving key holding preprocessed compressed traces.
//! - [`VerifyingKey`]: per-STARK verifying key with chip metadata and commitments.

use crate::ir::air::ChipIdentity;
use core::fmt::{Debug, Formatter};

use hashbrown::HashMap;
use p3_field::AbstractField;
use p3_matrix::Dimensions;
use pcs::whir::transcript::CanObserve;
use serde::{de::DeserializeOwned, Deserialize, Serialize};

use crate::{
    engine::trace::CompressedMatrix,
    protocol::{
        authority::{NATIVE_TAG, NATIVE_VERSION},
        traits::{Commitment, ProofProtocol, ProverData, Val},
    },
};
/// Immutable setup facts shared by host and device payload producers. The full
/// preprocessing inventory belongs to the key, never to an active shard.
pub struct SetupMetadata {
    pub permutation: Vec<usize>,
    pub chip_information: Vec<(ChipIdentity, Dimensions)>,
    pub chip_ordering: HashMap<ChipIdentity, usize>,
    pub pc_start: Val,
    pub prep_layout_digest: Option<[Val; 16]>,
    pub preprocessed_pcs_stack_log_height: Option<usize>,
    pub preprocessing_layout: Option<pcs::whir::PairedBatchLayout>,
}

impl SetupMetadata {
    /// Move real payloads into the admitted canonical key order.
    pub fn order_payloads<T>(&self, payloads: Vec<T>) -> Vec<T> {
        assert_eq!(payloads.len(), self.permutation.len());
        let mut payloads = payloads.into_iter().map(Some).collect::<Vec<_>>();
        self.permutation.iter().map(|&i| payloads[i].take().unwrap()).collect()
    }

    /// Only the selected PCS backend supplies the root.
    pub fn verifying_key<S: ProofProtocol>(&self, commit: Commitment<S>) -> VerifyingKey<S> {
        VerifyingKey {
            suite_identity: Default::default(),
            commit,
            pc_start: self.pc_start,
            prep_layout_digest: self.prep_layout_digest,
            chip_information: self.chip_information.clone(),
            chip_ordering: self.chip_ordering.clone(),
        }
    }
}

/// Per-STARK proving key for the sumcheck protocol.
///
/// Stores preprocessed compressed traces and PCS commitment data needed by the prover.
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "Commitment<S>: Serialize, Val: Serialize, ProverData<S>: Serialize, CompressedMatrix<Val, Val>: Serialize"
))]
#[serde(bound(
    deserialize = "Commitment<S>: DeserializeOwned, Val: DeserializeOwned, ProverData<S>: DeserializeOwned, CompressedMatrix<Val, Val>: DeserializeOwned"
))]
pub struct ProvingKey<S: ProofProtocol> {
    pub suite_identity: crate::protocol::traits::SuiteIdentity<S>,
    /// PCS commitment to the preprocessed traces.
    #[serde(deserialize_with = "crate::protocol::canonical::deserialize::<Val, _, _>")]
    pub commit: Commitment<S>,
    /// Program counter start value.
    #[serde(deserialize_with = "crate::protocol::canonical::deserialize::<Val, _, _>")]
    pub pc_start: Val,
    #[serde(deserialize_with = "crate::protocol::canonical::deserialize::<Val, _, _>")]
    pub prep_layout_digest: Option<[Val; 16]>,
    /// Compressed preprocessed traces, one per chip.
    #[serde(deserialize_with = "crate::protocol::canonical::deserialize::<Val, _, _>")]
    pub traces: Vec<crate::engine::backend::OriginalMatrix>,
    /// PCS prover data for the preprocessed commitment.
    #[serde(deserialize_with = "crate::protocol::canonical::deserialize::<Val, _, _>")]
    pub data: ProverData<S>,
    /// Stack height used by the preprocessed PCS commitment, when commit-time stacking is enabled.
    #[serde(default)]
    pub preprocessed_pcs_stack_log_height: Option<usize>,
    /// Map from chip name to its index in the ordering.
    pub chip_ordering: HashMap<ChipIdentity, usize>,
    #[serde(skip)]
    pub host_allocation: Option<std::sync::Arc<crate::engine::working_set::Lease>>,
}

impl<S: ProofProtocol> ProvingKey<S> {
    pub fn observe_into(&self, challenger: &mut S::Challenger) {
        observe_key_identity::<S>(
            challenger,
            self.commit.clone(),
            self.pc_start,
            self.prep_layout_digest.as_ref(),
        );
    }
}

/// Per-STARK verifying key for the sumcheck protocol.
///
/// Contains the preprocessing commitment and chip inventory needed by the verifier.
#[derive(Clone, Serialize, Deserialize)]
#[serde(bound(serialize = "Commitment<S>: Serialize"))]
#[serde(bound(deserialize = "Commitment<S>: DeserializeOwned"))]
pub struct VerifyingKey<S: ProofProtocol> {
    pub suite_identity: crate::protocol::traits::SuiteIdentity<S>,
    /// PCS commitment to the preprocessed traces.
    #[serde(deserialize_with = "crate::protocol::canonical::deserialize::<Val, _, _>")]
    pub commit: Commitment<S>,
    /// Program counter start value.
    #[serde(deserialize_with = "crate::protocol::canonical::deserialize::<Val, _, _>")]
    pub pc_start: Val,
    #[serde(deserialize_with = "crate::protocol::canonical::deserialize::<Val, _, _>")]
    pub prep_layout_digest: Option<[Val; 16]>,
    /// Per-chip name and dimensions (width × height).
    pub chip_information: Vec<(ChipIdentity, Dimensions)>,
    /// Map from chip name to its index in the ordering.
    pub chip_ordering: HashMap<ChipIdentity, usize>,
}

impl<S: ProofProtocol> Debug for VerifyingKey<S> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VerifyingKey").finish()
    }
}

impl<S: ProofProtocol> VerifyingKey<S> {
    pub fn paired_preprocessing_layout(
        &self,
    ) -> Result<pcs::whir::PairedBatchLayout, &'static str> {
        if self.chip_information.iter().any(|(_, d)| {
            !d.height.is_power_of_two()
                || d.height.ilog2() as usize > S::compact_source_log_height()
        }) {
            return Err("preprocessing exceeds original role admission");
        }
        let digest = crate::protocol::statement::prep_layout_digest(
            &self
                .chip_information
                .iter()
                .map(|(chip, dims)| (chip.name(), *dims))
                .collect::<Vec<_>>(),
        )?;
        if self.prep_layout_digest != Some(crate::protocol::hash::digest_limbs(&digest)) {
            return Err("compact preprocessing layout digest mismatch");
        }
        if self.chip_ordering.len() != self.chip_information.len()
            || self
                .chip_information
                .iter()
                .enumerate()
                .any(|(i, (name, _))| self.chip_ordering.get(name) != Some(&i))
        {
            return Err("compact preprocessing index mismatch");
        }
        pcs::whir::PairedBatchLayout::with_geometry(
            pcs::whir::PairedBatchKind::Preprocessed,
            &self.chip_information.iter().map(|(_, d)| *d).collect::<Vec<_>>(),
            S::compact_geometry(),
        )
        .map_err(|_| "invalid compact preprocessing layout")
    }

    /// Versioned, length-delimited identity of every key metadata owner.
    /// Chip ordering is encoded by ascending name.
    pub fn canonical_hash_bytes(&self) -> Vec<u8>
    where
        Val: p3_field::PrimeField32,
    {
        use p3_field::PrimeField32;
        let fields = self.canonical_hash_inputs();
        let mut bytes = Vec::new();
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(S::suite_identity());
        bytes.extend((fields.len() as u64).to_le_bytes());
        bytes.extend(fields.iter().flat_map(|x| x.as_canonical_u32().to_le_bytes()));
        let mut entries =
            self.chip_ordering.iter().map(|(chip, index)| (chip.name(), index)).collect::<Vec<_>>();
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        bytes.extend((entries.len() as u64).to_le_bytes());
        for (name, index) in entries {
            bytes.extend((name.len() as u64).to_le_bytes());
            bytes.extend(name.as_bytes());
            bytes.extend((*index as u64).to_le_bytes());
        }
        bytes
    }

    /// Observe the verifying key into the Fiat-Shamir challenger.
    pub fn observe_into(&self, challenger: &mut S::Challenger) {
        observe_key_identity::<S>(
            challenger,
            self.commit.clone(),
            self.pc_start,
            self.prep_layout_digest.as_ref(),
        );
    }

    /// Canonical host fields. The recursive child statement has its own shorter
    /// preimage; it must not replace the full metadata identity above.
    pub fn canonical_hash_inputs(&self) -> Vec<Val>
    where
        Val: p3_field::PrimeField32,
    {
        let mut inputs = Vec::new();
        inputs.push(Val::from_canonical_u32(protocol::VK_TAG));
        inputs.push(Val::from_canonical_u16(1));
        inputs.extend(S::commitment_fields(&self.commit));
        inputs.extend(S::vk_identity_fields());
        inputs.push(self.pc_start);
        inputs
            .extend([Val::from_canonical_u16(NATIVE_TAG), Val::from_canonical_u16(NATIVE_VERSION)]);
        if let Some(digest) = self.prep_layout_digest {
            inputs.extend(digest);
        }
        for (chip, dimensions) in &self.chip_information {
            let name = chip.name();
            inputs.push(Val::from_canonical_usize(dimensions.width));
            inputs.push(Val::from_canonical_usize(dimensions.height));
            inputs.push(Val::from_canonical_usize(name.len()));
            inputs.extend(name.bytes().map(Val::from_canonical_u8));
        }
        inputs
    }
}

/// Observe admitted immutable key identity in the native transcript order.
pub fn observe_key_identity<S: ProofProtocol>(
    challenger: &mut S::Challenger,
    commit: Commitment<S>,
    pc_start: Val,
    prep_layout_digest: Option<&[Val; 16]>,
) {
    challenger.observe(Val::from_canonical_u32(protocol::VK_TAG));
    challenger.observe(Val::from_canonical_u16(1));
    challenger.observe(commit);
    if let Some(digest) = prep_layout_digest {
        challenger.observe_slice(&S::compact_key_metadata(pc_start, digest));
    } else {
        challenger.observe(pc_start);
    }
}

#[cfg(test)]
mod identity_tests {
    use super::*;
    use crate::protocol::{
        transcript::TranscriptAction, ByteHashStage, CompactProtocol, CompositeApexStage,
        CoreStage, RecursiveStage,
    };
    use p3_field::PrimeField32;

    fn check<T: ByteHashStage>(core: bool) {
        type R<T> = CompactProtocol<T, true>;
        let config = R::<T>::default();
        let mut challenger = config.challenger();
        let start = challenger.record().events.len();
        let root = std::array::from_fn::<_, 32, _>(|i| (i * 7 + 128) as u8);
        let digest = std::array::from_fn(|i| Val::from_canonical_usize(i + 31));
        observe_key_identity::<R<T>>(
            &mut challenger,
            root.into(),
            Val::from_canonical_u32(17),
            Some(&digest),
        );
        // Independently specified framing: key tag/version, byte commitment tag/version/count,
        // sixteen little-endian u16 digest limbs, then the role's exact metadata fields.
        let mut expected = vec![::protocol::VK_TAG, 1, ::protocol::PCS_COMMITMENT_TAG, 1, 16];
        expected.extend(
            root.chunks_exact(2).map(|pair| u32::from(u16::from_le_bytes([pair[0], pair[1]]))),
        );
        if core {
            expected.push(17);
        }
        expected.extend(31..47);
        let observed = challenger.record().events[start..]
            .iter()
            .map(|event| match event.action {
                TranscriptAction::Observe(value) => value,
                _ => panic!("key observation must not sample"),
            })
            .collect::<Vec<_>>();
        assert_eq!(observed, expected);
        assert_eq!(
            R::<T>::compact_key_metadata(Val::from_canonical_u32(17), &digest).len(),
            if core { 17 } else { 16 }
        );
        assert_eq!(digest[0].as_canonical_u32(), 31);
    }

    #[test]
    fn native_key_roles_match_independent_observation_sequence() {
        check::<CoreStage>(true);
        check::<RecursiveStage>(false);
        check::<CompositeApexStage>(false);
    }
}
