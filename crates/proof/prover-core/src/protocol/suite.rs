use crate::protocol::{
    protocol_config,
    traits::{Commitment, ProofProtocol, ZeroCommitment},
    ConfigClass,
};
use p3_field::{extension::QuinticTrinomialExtensionField, AbstractField};
use pcs::merkle::ExtensionMmcs;

use crate::KoalaBear;
use pcs::{
    merkle::FieldMerkleTreeMmcs,
    whir::{
        mlpcs::{MlCommitOptions, MlPCS},
        whir_types::WhirIoppConfig,
        WhirConfig, WhirPcs,
    },
};
use serde::{Deserialize, Serialize};

pub type Val = KoalaBear;
pub type Challenge = QuinticTrinomialExtensionField<Val>;

pub(crate) fn check_compact_batching_bound(blocks: usize) -> Result<(), &'static str> {
    if blocks > pcs::whir::paired::COMPACT_BATCH_BLOCKS {
        return Err("compact inventory exceeds the EQ batching domain");
    }
    Ok(())
}

/// Compact native/recursive suites use the same BLAKE3 opening representation.
pub fn compact_opening_owned_bytes(
    proof: &crate::protocol::traits::OpeningProof<crate::protocol::HartSuite>,
) -> usize {
    use pcs::whir::whir_types::vector_owned_bytes as vec_bytes;
    fn pruned<W, const D: usize>(proof: &pcs::merkle::PrunedBatchProof<W, D>) -> usize {
        vec_bytes(&proof.sorted_indices, |_| 0)
            + vec_bytes(&proof.siblings, |_| 0)
            + vec_bytes(&proof.layer_widths, |_| 0)
    }
    proof.owned_bytes(|input| input.owned_bytes(pruned), pruned, |_| 0)
}

pub type ByteValMmcs = FieldMerkleTreeMmcs<
    crate::protocol::hash::NativeFieldPack,
    crate::protocol::hash::PackedByte,
    crate::protocol::hash::FieldLeafHasher,
    crate::protocol::hash::NodeCompressor,
    32,
>;
pub type ByteChallengeMmcs = ExtensionMmcs<Val, Challenge, ByteValMmcs>;

pub type SealValMmcs = ByteValMmcs;
pub type SealChallengeMmcs = ByteChallengeMmcs;

pub type SealChallenger = pcs::whir::transcript::Blake3FieldChallenger<Val>;
pub type SealMlpcs = WhirPcs<Val, SealValMmcs, SealChallengeMmcs, Challenge, SealChallenger>;

fn whir_config_from_fri<M>(fri_config: WhirIoppConfig<M>, class: ConfigClass) -> WhirConfig<M> {
    let cfg = protocol_config().stage(class);
    let whir = WhirConfig::new(fri_config);
    if let Some(stacking) = &cfg.stacking {
        whir.with_stacked_column_alignment(::protocol::pins::SEAL_COLUMN_ALIGNMENT)
            .with_round_query_counts(stacking.round_query_counts.to_vec())
            .with_round_ood_samples(stacking.ood_samples)
    } else {
        whir
    }
}

fn build_fri_config_with_mmcs<M>(class: ConfigClass, mmcs: M) -> WhirIoppConfig<M> {
    let cfg = protocol_config().stage(class);
    WhirIoppConfig {
        log_blowup: cfg.log_blowup,
        num_queries: cfg.num_queries,
        grinding_bits_query: cfg.grinding_bits_query,
        grinding_bits_batching: cfg.grinding_bits_batching,
        grinding_bits_folding: cfg.grinding_bits_folding,
        log_final_poly_len: cfg.log_final_poly_len,
        cross_round_log_foldings: Vec::new(),
        num_committed_groups: Some(cfg.num_committed_groups),
        mmcs,
    }
}

pub struct SealSuite {
    pcs: SealMlpcs,
}

impl SealSuite {
    #[must_use]
    pub fn seal() -> Self {
        Self::build()
    }

    fn build() -> Self {
        let val_mmcs = SealValMmcs::new(Default::default(), Default::default());
        let fri =
            build_fri_config_with_mmcs(ConfigClass::Seal, SealChallengeMmcs::new(val_mmcs.clone()));
        let pcs = SealMlpcs::from_config(val_mmcs, whir_config_from_fri(fri, ConfigClass::Seal));
        Self { pcs }
    }

    /// Whether Seal commits via the WHIR stacking path.
    pub fn whir_stack_log_height_hint(&self) -> Option<usize> {
        protocol_config()
            .stage(ConfigClass::Seal)
            .stacking
            .as_ref()
            .map(|stacking| stacking.log_height)
    }
}

impl Clone for SealSuite {
    fn clone(&self) -> Self {
        let mut config = Self::build();
        if let Some(bank) = self.pcs.cpu_twiddles() {
            config.pcs.set_cpu_twiddles(bank);
        }
        config
    }
}

impl Default for SealSuite {
    fn default() -> Self {
        Self::seal()
    }
}

impl Serialize for SealSuite {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        Self::suite_identity().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SealSuite {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let identity = <[u8; 32]>::deserialize(deserializer)?;
        if identity != Self::suite_identity() {
            return Err(serde::de::Error::custom("Seal suite identity mismatch"));
        }
        Ok(Self::seal())
    }
}

impl crate::protocol::traits::sealed::Sealed for SealSuite {}

impl ProofProtocol for SealSuite {
    const SEAL_TERMINAL_GKR: bool = true;

    type Pcs = SealMlpcs;
    type ProverData = <SealMlpcs as MlPCS>::ProverData;
    type Challenger = <SealMlpcs as MlPCS>::Challenger;

    fn pcs(&self) -> &Self::Pcs {
        &self.pcs
    }
    fn commit_preprocessing_root(
        &self,
        matrices: Vec<&p3_matrix::compressed::CompressedMatrix<Val>>,
        options: MlCommitOptions,
    ) -> Commitment<Self> {
        self.pcs.commit_root::<crate::protocol::hash::NativeFieldPack, crate::protocol::hash::PackedByte, _, _>(
            matrices,
            options,
            &crate::protocol::hash::FieldLeafHasher,
            &crate::protocol::hash::NodeCompressor,
        )
    }
    fn share_cpu_twiddles(&mut self, bank: std::sync::Arc<pcs::whir::EvalsTwiddles<Val>>) {
        self.pcs.set_cpu_twiddles(bank);
    }

    fn max_trace_log_height(&self) -> usize {
        <Val as p3_field::TwoAdicField>::TWO_ADICITY - self.pcs.device_commit_log_blowup()
    }

    fn commit_options(&self) -> MlCommitOptions {
        MlCommitOptions::auto_stacking()
    }

    fn stack_log_height_hint(&self) -> Option<usize> {
        self.whir_stack_log_height_hint()
    }

    fn challenger(&self) -> Self::Challenger {
        SealChallenger::new()
    }

    fn commitment_fields(commitment: &Commitment<Self>) -> Vec<Val> {
        crate::protocol::hash::commitment_fields(commitment).to_vec()
    }
    fn suite_identity() -> [u8; 32] {
        crate::protocol::blake3::descriptor(
            b"zkdtvm/seal-suite",
            [
                crate::protocol::config::parameter_digest().as_slice(),
                &crate::protocol::blake3::inner_profile_id(),
                &::protocol::revision::WHIR_PROTOCOL_VERSION.to_le_bytes(),
                &::protocol::revision::RECURSION_AIR_REGISTRY_VERSION.to_le_bytes(),
            ],
        )
    }
}

impl ZeroCommitment<SealSuite> for SealMlpcs {
    fn zero_commitment(&self) -> Commitment<SealSuite> {
        crate::protocol::hash::ByteDigest::from([0u8; 32])
    }
}

#[cfg(test)]
mod fixed_parameter_tests {
    use super::*;
    use crate::protocol::*;

    #[test]
    fn suites_preserve_resolved_whir_parameters() {
        let queries = crate::protocol::COMPACT_NUM_QUERIES;
        let pow = crate::protocol::COMPACT_QUERY_POW_BITS;
        let expected = [
            (ConfigClass::Hart, (2, queries, pow, 22, 18, 6, Some(4))),
            (ConfigClass::Recursive, (2, queries, pow, 22, 18, 6, Some(4))),
            (ConfigClass::Apex, (2, queries, pow, 22, 18, 6, Some(4))),
            (ConfigClass::Seal, (4, 57, 20, 25, 22, 8, Some(3))),
        ];
        for (class, parameters) in expected {
            let fri = build_fri_config_with_mmcs(class, ());
            assert_eq!(
                (
                    fri.log_blowup,
                    fri.num_queries,
                    fri.grinding_bits_query,
                    fri.grinding_bits_batching,
                    fri.grinding_bits_folding,
                    fri.log_final_poly_len,
                    fri.num_committed_groups
                ),
                parameters,
            );
            assert!(fri.cross_round_log_foldings.is_empty());
            let stage = protocol_config().stage(class);
            if class == ConfigClass::Seal {
                let stacking = stage.stacking.as_ref().unwrap();
                assert_eq!(stacking.log_height, crate::protocol::SEAL_STACK_LOG_HEIGHT);
                assert_eq!(stacking.round_query_counts, [63, 35, 24]);
                assert_eq!(stacking.ood_samples, 2);
            } else {
                assert!(stage.stacking.is_none());
            }
        }
        let core = HartSuite::default();
        assert_eq!(core.max_trace_log_height(), 23);
    }
}

pub type BytePcs<const RECORD: bool = false> = WhirPcs<
    Val,
    ByteValMmcs,
    ByteChallengeMmcs,
    Challenge,
    crate::protocol::transcript::BlakeChallenger<RECORD>,
>;

mod stage_sealed {
    pub trait Sealed {}
}

/// Closed set of byte-hash stages. The type owns both parameters and identity.
pub trait ByteHashStage: stage_sealed::Sealed + Send + Sync + 'static {
    const CLASS: ConfigClass;
    const COMPOSITE_APEX: bool = false;
}
#[derive(Clone, Copy, Debug)]
pub struct CoreStage;
#[derive(Clone, Copy, Debug)]
pub struct RecursiveStage;
#[derive(Clone, Copy, Debug)]
pub struct CompositeApexStage;
impl stage_sealed::Sealed for CoreStage {}
impl stage_sealed::Sealed for RecursiveStage {}
impl stage_sealed::Sealed for CompositeApexStage {}
impl ByteHashStage for CoreStage {
    const CLASS: ConfigClass = ConfigClass::Hart;
}
impl ByteHashStage for RecursiveStage {
    const CLASS: ConfigClass = ConfigClass::Recursive;
}
impl ByteHashStage for CompositeApexStage {
    const CLASS: ConfigClass = ConfigClass::Apex;
    const COMPOSITE_APEX: bool = true;
}

/// Native byte PCS and BLAKE3 transcript with statically matched stage parameters.
pub struct CompactProtocol<S: ByteHashStage, const RECORD: bool = false> {
    pcs: BytePcs<RECORD>,
    stage: std::marker::PhantomData<S>,
}
impl<S: ByteHashStage, const RECORD: bool> Default for CompactProtocol<S, RECORD> {
    fn default() -> Self {
        let mmcs = ByteValMmcs::new(Default::default(), Default::default());
        let fri = build_fri_config_with_mmcs(S::CLASS, ByteChallengeMmcs::new(mmcs.clone()));
        Self {
            pcs: BytePcs::<RECORD>::from_config(mmcs, whir_config_from_fri(fri, S::CLASS)),
            stage: std::marker::PhantomData,
        }
    }
}
impl<S: ByteHashStage, const RECORD: bool> Clone for CompactProtocol<S, RECORD> {
    fn clone(&self) -> Self {
        let mut config = Self::default();
        if let Some(bank) = self.pcs.cpu_twiddles() {
            config.pcs.set_cpu_twiddles(bank);
        }
        config
    }
}
impl<S: ByteHashStage, const RECORD: bool> Serialize for CompactProtocol<S, RECORD> {
    fn serialize<Ser: serde::Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
        Self::suite_identity().serialize(serializer)
    }
}
impl<'de, S: ByteHashStage, const RECORD: bool> Deserialize<'de> for CompactProtocol<S, RECORD> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let identity = <[u8; 32]>::deserialize(deserializer)?;
        if identity != Self::suite_identity() {
            return Err(serde::de::Error::custom("byte PCS stage/suite identity mismatch"));
        }
        Ok(Self::default())
    }
}
impl<S: ByteHashStage, const RECORD: bool> crate::protocol::traits::sealed::Sealed
    for CompactProtocol<S, RECORD>
{
}
impl<S: ByteHashStage, const RECORD: bool> ProofProtocol for CompactProtocol<S, RECORD> {
    type Pcs = BytePcs<RECORD>;
    type ProverData = <BytePcs<RECORD> as MlPCS>::ProverData;
    type Challenger = crate::protocol::transcript::BlakeChallenger<RECORD>;
    fn pcs(&self) -> &Self::Pcs {
        &self.pcs
    }
    fn commit_preprocessing_root(
        &self,
        matrices: Vec<&p3_matrix::compressed::CompressedMatrix<Val>>,
        options: MlCommitOptions,
    ) -> Commitment<Self> {
        self.pcs.commit_root::<crate::protocol::hash::NativeFieldPack, crate::protocol::hash::PackedByte, _, _>(
            matrices,
            options,
            &crate::protocol::hash::FieldLeafHasher,
            &crate::protocol::hash::NodeCompressor,
        )
    }
    fn share_cpu_twiddles(&mut self, bank: std::sync::Arc<pcs::whir::EvalsTwiddles<Val>>) {
        self.pcs.set_cpu_twiddles(bank);
    }
    fn max_trace_log_height(&self) -> usize {
        S::CLASS.max_original_log_height()
    }
    fn pcs_layout_policy(&self) -> crate::protocol::traits::PcsLayoutPolicy {
        crate::protocol::traits::PcsLayoutPolicy::Compact
    }
    fn validate_compact_inventory(
        &self,
        prep: &[(crate::ir::air::ChipIdentity, p3_matrix::Dimensions)],
        main_perm: &[(usize, usize)],
    ) -> Result<(), &'static str> {
        let max = S::CLASS.max_original_log_height();
        let geometry = Self::compact_geometry();
        let mut blocks = 0usize;
        for &(_, d) in prep {
            if !d.height.is_power_of_two() || d.height.ilog2() as usize > max {
                return Err("compact preprocessing exceeds original role admission");
            }
            blocks += d.width.div_ceil(geometry.lanes());
        }
        for &(main, perm) in main_perm {
            for width in [main, perm] {
                blocks += width.div_ceil(geometry.lanes());
            }
        }
        check_compact_batching_bound(blocks)
    }
    fn compact_source_log_height() -> usize {
        S::CLASS.max_original_log_height()
    }
    fn compact_geometry() -> pcs::whir::paired::CompactGeometry {
        if S::COMPOSITE_APEX {
            pcs::whir::paired::CompactGeometry::RECURSIVE
        } else {
            S::CLASS.compact_geometry()
        }
    }
    fn compact_key_metadata(pc_start: Val, digest: &[Val; 16]) -> Vec<Val> {
        if S::CLASS == ConfigClass::Hart {
            core::iter::once(pc_start).chain(digest.iter().copied()).collect()
        } else {
            digest.to_vec()
        }
    }
    fn commit_options(&self) -> MlCommitOptions {
        MlCommitOptions::no_stacking()
    }
    fn challenger(&self) -> Self::Challenger {
        crate::protocol::transcript::BlakeChallenger::<RECORD>::from_suite_identity(
            Self::suite_identity(),
        )
    }
    fn commitment_fields(commitment: &Commitment<Self>) -> Vec<Val> {
        crate::protocol::hash::commitment_fields(commitment).to_vec()
    }
    fn suite_identity() -> [u8; 32] {
        let prior = crate::protocol::hash::authority_suite_identity(S::CLASS);
        if S::COMPOSITE_APEX {
            crate::protocol::blake3::descriptor(b"zkdtvm/composite-apex", [prior.as_slice()])
        } else {
            prior
        }
    }
    fn vk_identity_fields() -> Vec<Val> {
        Self::suite_identity().map(Val::from_canonical_u8).to_vec()
    }
}
impl<S: ByteHashStage, const RECORD: bool> ZeroCommitment<CompactProtocol<S, RECORD>>
    for BytePcs<RECORD>
{
    fn zero_commitment(&self) -> Commitment<CompactProtocol<S, RECORD>> {
        crate::protocol::hash::ByteDigest::from([0; 32])
    }
}
