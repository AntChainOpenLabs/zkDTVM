//! Native AIR chips for XMSS-128 and SLH-DSA-128s batch verification.
//!
//! Design invariants:
//! - Strictly single-row local AIRs (zero `next-row` openings); every lookup tuple element and
//!   multiplicity is strictly row-affine (degree `<= 1`).
//! - Zero free identifier columns: every cross-chip bus is anchored by a collision-resistant
//!   digest (`out_pk`, `fors_pk`, `target_root`, `pk_root`) or strictly increasing subtree counts.
//! - All signature-logic chips are generic over `H: PqHashCircuit`; BLAKE3 compression and the
//!   byte table reuse their `StaticChip` identities so CUDA witness fast paths apply unchanged.
//! - Every business chip is `<= 96` columns (CUDA boolean-basis fast path).

pub mod batch_agg;
pub mod merkle;
pub mod multi_leaf;
pub mod node_range;
pub mod slh_sig;
pub mod witness;
pub mod wots_chain;
pub mod wots_digest;
pub mod xmss_sig;

use blake3_air::{
    blake3::{CompressionAir, WIDTH as BLAKE3_COMPRESS_WIDTH},
    byte::{XorByteTableAir, XOR_TABLE_PREP_WIDTH, XOR_TABLE_WIDTH},
};
use p3_air::BaseAir;
use p3_field::{Field, PrimeField32};
use protocol::chip::{BindingChip, ChipIdentity, StaticChip};
use prover_core::ir::air::{AirSchema, NativeAir, NativeAirBuilder};

use crate::{
    hash::{
        blake3::{blake3_xor_buses, Blake3Hash, BLAKE3_COMPRESS_SCHEMA},
        PqHashSpec,
    },
    spec::Scheme,
};

use batch_agg::{BatchAggAir, BatchPublicLayout};
use merkle::MerkleStepAir;
use multi_leaf::Blake3MultiLeafAir;
use node_range::NodeRangeAir;
use slh_sig::{ForsLeafAir, HtLayerAir, SlhForsDigestAir, SlhSigAir, SlhTreeDigestAir};
use wots_chain::WotsChainAir;
use wots_digest::WotsThirdAir;
use xmss_sig::XmssSigAir;

/// Interaction kind reserved exclusively for `pq-signature` native leaf chips.
pub const PQ_BUS_KIND: u32 = 90;

/// Schema IDs under `PQ_BUS_KIND`.
pub const SCHEMA_NODE_U16: u32 = 1;
pub const SCHEMA_WOTS_THIRD: u32 = 2;
pub const SCHEMA_WOTS_DIGIT: u32 = 3;
pub const SCHEMA_MULTI_LEAF_SUMMARY: u32 = 4;
pub const SCHEMA_MULTI_LEAF_START: u32 = 5;
pub const SCHEMA_MULTI_LEAF_STATE: u32 = 6;
pub const SCHEMA_MULTI_LEAF_CHUNK_CV: u32 = 7;
pub const SCHEMA_MULTI_LEAF: u32 = 8;
pub const SCHEMA_MERKLE_VERIFY: u32 = 9;
pub const SCHEMA_MERKLE_STEP: u32 = 10;
pub const SCHEMA_SLH_TREE_DIGEST: u32 = 11;
pub const SCHEMA_SLH_FORS_DIGEST: u32 = 12;
pub const SCHEMA_SLH_FORS_CTX: u32 = 13;
pub const SCHEMA_FORS_TASK: u32 = 14;
pub const SCHEMA_HT_LAYER: u32 = 15;
pub const SCHEMA_BATCH_ENTRY: u32 = 16;
pub const SCHEMA_BATCH_NODE: u32 = 17;

/// Isolated `ChipIdentity::Binding` schema IDs (far above recursion's small schema IDs).
pub const PQ_CHIP_SCOPE: u8 = 200;
pub const PQ_CHIP_NODE_RANGE: u32 = 10_001;
pub const PQ_CHIP_XMSS_SIG: u32 = 10_002;
pub const PQ_CHIP_SLH_SIG: u32 = 10_003;
pub const PQ_CHIP_SLH_TREE_DIGEST: u32 = 10_004;
pub const PQ_CHIP_SLH_FORS_DIGEST: u32 = 10_005;
pub const PQ_CHIP_FORS_LEAF: u32 = 10_006;
pub const PQ_CHIP_HT_LAYER: u32 = 10_007;
pub const PQ_CHIP_WOTS_THIRD: u32 = 10_008;
pub const PQ_CHIP_WOTS_CHAIN: u32 = 10_009;
pub const PQ_CHIP_WOTS_CHAIN_TAIL: u32 = 10_010;
pub const PQ_CHIP_SLH_WOTS_CHAIN: u32 = 10_011;
pub const PQ_CHIP_SLH_WOTS_CHAIN_TAIL: u32 = 10_012;
pub const PQ_CHIP_MERKLE_STEP_XMSS: u32 = 10_013;
pub const PQ_CHIP_MERKLE_STEP: u32 = 10_014;
pub const PQ_CHIP_MULTI_LEAF: u32 = 10_015;
pub const PQ_CHIP_BATCH_AGG: u32 = 10_016;
pub const PQ_CHIP_BATCH_AGG_REC: u32 = 10_017;

pub fn pq_chip_identity(id: u32) -> ChipIdentity {
    ChipIdentity::Binding {
        kind: BindingChip::Base,
        schemas: vec![id],
        slots: 0,
        scope: PQ_CHIP_SCOPE,
    }
}

/// Concrete BLAKE3 AIR enum for a PQ leaf proof unit.
///
/// Individual signature-structure AIRs (`XmssSigAir`, `SlhSigAir`, `WotsChainAir`,
/// `MerkleStepAir`, `ForsLeafAir`, `HtLayerAir`) remain generic over `H: PqHashCircuit`, while
/// this complete leaf machine is concrete over `Blake3Hash` so it cannot mix `Blake3MultiLeafAir`
/// and BLAKE3 compression chips with another hash backend.
#[derive(Clone, Debug)]
pub enum PqLeafAir {
    NodeRange(NodeRangeAir),
    XmssSig(XmssSigAir<Blake3Hash>),
    SlhSig(SlhSigAir<Blake3Hash>),
    SlhTreeDigest(SlhTreeDigestAir),
    SlhForsDigest(SlhForsDigestAir),
    ForsLeaf(ForsLeafAir<Blake3Hash>),
    HtLayer(HtLayerAir<Blake3Hash>),
    WotsThird(WotsThirdAir),
    XmssWotsChain(WotsChainAir<Blake3Hash, false>),
    XmssWotsChainTail(WotsChainAir<Blake3Hash, false>),
    SlhWotsChain(WotsChainAir<Blake3Hash, true>),
    SlhWotsChainTail(WotsChainAir<Blake3Hash, true>),
    XmssMerkleStep(MerkleStepAir<Blake3Hash, false>),
    SlhMerkleStep(MerkleStepAir<Blake3Hash, true>),
    MultiLeaf(Blake3MultiLeafAir),
    BatchAgg(BatchAggAir),
    Blake3CompressHead(CompressionAir),
    Blake3CompressTail(CompressionAir),
    Blake3CompressRemainder(CompressionAir),
    Blake3Xor(XorByteTableAir),
}

impl PqLeafAir {
    /// Complete chip inventory for proving a DirectSeal batch of `scheme` signatures.
    pub fn for_scheme(scheme: Scheme) -> Vec<Self> {
        Self::for_scheme_with_layout(scheme, BatchPublicLayout::Direct)
    }

    /// Complete chip inventory for proving a Compact recursive `PqLeaf` certificate.
    pub fn for_scheme_recursive(scheme: Scheme) -> Vec<Self> {
        Self::for_scheme_with_layout(scheme, BatchPublicLayout::Recursive)
    }

    pub fn for_scheme_with_layout(scheme: Scheme, layout: BatchPublicLayout) -> Vec<Self> {
        let xor = blake3_xor_buses();
        let compress = CompressionAir { xor, schema: BLAKE3_COMPRESS_SCHEMA };
        let mut chips = vec![
            Self::NodeRange(NodeRangeAir),
            Self::WotsThird(WotsThirdAir),
            Self::MultiLeaf(Blake3MultiLeafAir),
        ];
        match scheme {
            Scheme::Xmss128 { height } => {
                chips.push(Self::XmssSig(XmssSigAir::new(height)));
                chips.push(Self::XmssWotsChain(WotsChainAir::head()));
                chips.push(Self::XmssWotsChainTail(WotsChainAir::tail()));
                chips.push(Self::XmssMerkleStep(MerkleStepAir::new()));
            }
            Scheme::SlhDsa128s => {
                chips.push(Self::SlhSig(SlhSigAir::new()));
                chips.push(Self::SlhTreeDigest(SlhTreeDigestAir));
                chips.push(Self::SlhForsDigest(SlhForsDigestAir));
                chips.push(Self::ForsLeaf(ForsLeafAir::default()));
                chips.push(Self::HtLayer(HtLayerAir::default()));
                chips.push(Self::SlhWotsChain(WotsChainAir::head()));
                chips.push(Self::SlhWotsChainTail(WotsChainAir::tail()));
                chips.push(Self::SlhMerkleStep(MerkleStepAir::new()));
            }
        }
        chips.push(Self::BatchAgg(BatchAggAir::with_layout(
            scheme.tag(Blake3Hash::HASH_ID),
            layout,
        )));
        chips.push(Self::Blake3CompressHead(compress));
        chips.push(Self::Blake3CompressTail(compress));
        chips.push(Self::Blake3CompressRemainder(compress));
        chips.push(Self::Blake3Xor(XorByteTableAir { xor_buses: xor }));
        chips
    }

    /// Mandatory chip identities required in every valid proof for `scheme`.
    pub fn mandatory_identities(scheme: Scheme) -> Vec<ChipIdentity> {
        Self::mandatory_identities_with_layout(scheme, BatchPublicLayout::Direct)
    }

    pub fn mandatory_identities_with_layout(
        scheme: Scheme,
        layout: BatchPublicLayout,
    ) -> Vec<ChipIdentity> {
        let batch_chip = match layout {
            BatchPublicLayout::Direct => pq_chip_identity(PQ_CHIP_BATCH_AGG),
            BatchPublicLayout::Recursive => pq_chip_identity(PQ_CHIP_BATCH_AGG_REC),
        };
        let mut req = vec![
            batch_chip,
            pq_chip_identity(PQ_CHIP_NODE_RANGE),
            pq_chip_identity(PQ_CHIP_WOTS_THIRD),
            pq_chip_identity(PQ_CHIP_MULTI_LEAF),
            ChipIdentity::Static(StaticChip::Blake3CompressHead),
            ChipIdentity::Static(StaticChip::Blake3Xor),
        ];
        match scheme {
            Scheme::Xmss128 { .. } => {
                req.push(pq_chip_identity(PQ_CHIP_XMSS_SIG));
                req.push(pq_chip_identity(PQ_CHIP_WOTS_CHAIN));
                req.push(pq_chip_identity(PQ_CHIP_MERKLE_STEP_XMSS));
            }
            Scheme::SlhDsa128s => {
                req.push(pq_chip_identity(PQ_CHIP_SLH_SIG));
                req.push(pq_chip_identity(PQ_CHIP_SLH_TREE_DIGEST));
                req.push(pq_chip_identity(PQ_CHIP_SLH_FORS_DIGEST));
                req.push(pq_chip_identity(PQ_CHIP_FORS_LEAF));
                req.push(pq_chip_identity(PQ_CHIP_HT_LAYER));
                req.push(pq_chip_identity(PQ_CHIP_SLH_WOTS_CHAIN));
                req.push(pq_chip_identity(PQ_CHIP_MERKLE_STEP));
            }
        }
        req
    }
}

impl<F: Field> BaseAir<F> for PqLeafAir {
    fn width(&self) -> usize {
        match self {
            Self::NodeRange(a) => BaseAir::<F>::width(a),
            Self::XmssSig(a) => BaseAir::<F>::width(a),
            Self::SlhSig(a) => BaseAir::<F>::width(a),
            Self::SlhTreeDigest(a) => BaseAir::<F>::width(a),
            Self::SlhForsDigest(a) => BaseAir::<F>::width(a),
            Self::ForsLeaf(a) => BaseAir::<F>::width(a),
            Self::HtLayer(a) => BaseAir::<F>::width(a),
            Self::WotsThird(a) => BaseAir::<F>::width(a),
            Self::XmssWotsChain(a) | Self::XmssWotsChainTail(a) => BaseAir::<F>::width(a),
            Self::SlhWotsChain(a) | Self::SlhWotsChainTail(a) => BaseAir::<F>::width(a),
            Self::XmssMerkleStep(a) => BaseAir::<F>::width(a),
            Self::SlhMerkleStep(a) => BaseAir::<F>::width(a),
            Self::MultiLeaf(a) => BaseAir::<F>::width(a),
            Self::BatchAgg(a) => BaseAir::<F>::width(a),
            Self::Blake3CompressHead(_)
            | Self::Blake3CompressTail(_)
            | Self::Blake3CompressRemainder(_) => BLAKE3_COMPRESS_WIDTH,
            Self::Blake3Xor(_) => XOR_TABLE_WIDTH,
        }
    }
}

impl<F: Field> AirSchema<F> for PqLeafAir {
    fn identity(&self) -> ChipIdentity {
        match self {
            Self::NodeRange(a) => AirSchema::<F>::identity(a),
            Self::XmssSig(a) => AirSchema::<F>::identity(a),
            Self::SlhSig(a) => AirSchema::<F>::identity(a),
            Self::SlhTreeDigest(a) => AirSchema::<F>::identity(a),
            Self::SlhForsDigest(a) => AirSchema::<F>::identity(a),
            Self::ForsLeaf(a) => AirSchema::<F>::identity(a),
            Self::HtLayer(a) => AirSchema::<F>::identity(a),
            Self::WotsThird(a) => AirSchema::<F>::identity(a),
            Self::XmssWotsChain(a) | Self::XmssWotsChainTail(a) => AirSchema::<F>::identity(a),
            Self::SlhWotsChain(a) | Self::SlhWotsChainTail(a) => AirSchema::<F>::identity(a),
            Self::XmssMerkleStep(a) => AirSchema::<F>::identity(a),
            Self::SlhMerkleStep(a) => AirSchema::<F>::identity(a),
            Self::MultiLeaf(a) => AirSchema::<F>::identity(a),
            Self::BatchAgg(a) => AirSchema::<F>::identity(a),
            Self::Blake3CompressHead(_) => ChipIdentity::Static(StaticChip::Blake3CompressHead),
            Self::Blake3CompressTail(_) => ChipIdentity::Static(StaticChip::Blake3CompressTail),
            Self::Blake3CompressRemainder(_) => {
                ChipIdentity::Static(StaticChip::Blake3CompressRemainder)
            }
            Self::Blake3Xor(_) => ChipIdentity::Static(StaticChip::Blake3Xor),
        }
    }

    fn max_trace_log_height(&self) -> usize {
        match self {
            Self::NodeRange(a) => AirSchema::<F>::max_trace_log_height(a),
            Self::XmssSig(a) => AirSchema::<F>::max_trace_log_height(a),
            Self::SlhSig(a) => AirSchema::<F>::max_trace_log_height(a),
            Self::SlhTreeDigest(a) => AirSchema::<F>::max_trace_log_height(a),
            Self::SlhForsDigest(a) => AirSchema::<F>::max_trace_log_height(a),
            Self::ForsLeaf(a) => AirSchema::<F>::max_trace_log_height(a),
            Self::HtLayer(a) => AirSchema::<F>::max_trace_log_height(a),
            Self::WotsThird(a) => AirSchema::<F>::max_trace_log_height(a),
            Self::XmssWotsChain(a) | Self::XmssWotsChainTail(a) => {
                AirSchema::<F>::max_trace_log_height(a)
            }
            Self::SlhWotsChain(a) | Self::SlhWotsChainTail(a) => {
                AirSchema::<F>::max_trace_log_height(a)
            }
            Self::XmssMerkleStep(a) => AirSchema::<F>::max_trace_log_height(a),
            Self::SlhMerkleStep(a) => AirSchema::<F>::max_trace_log_height(a),
            Self::MultiLeaf(a) => AirSchema::<F>::max_trace_log_height(a),
            Self::BatchAgg(a) => AirSchema::<F>::max_trace_log_height(a),
            Self::Blake3Xor(_) => 13,
            Self::Blake3CompressHead(_)
            | Self::Blake3CompressTail(_)
            | Self::Blake3CompressRemainder(_) => prover_core::schema::compression::MAX_LOG_HEIGHT,
        }
    }

    fn preprocessed_width(&self) -> usize {
        match self {
            Self::Blake3Xor(_) => XOR_TABLE_PREP_WIDTH,
            _ => 0,
        }
    }

    fn padding_row(&self) -> Vec<F> {
        match self {
            Self::Blake3CompressHead(_)
            | Self::Blake3CompressTail(_)
            | Self::Blake3CompressRemainder(_) => {
                let dummy = blake3_air::blake3::CompressionInput {
                    cv: [0; 8],
                    block: [0; 16],
                    counter: 0,
                    block_len: 0,
                    flags: 0,
                };
                let mut row = vec![F::zero(); BLAKE3_COMPRESS_WIDTH];
                blake3_air::blake3::populate(
                    core::borrow::BorrowMut::borrow_mut(row.as_mut_slice()),
                    &dummy,
                    F::zero(),
                    |_, _, _| {},
                );
                row
            }
            _ => vec![F::zero(); BaseAir::<F>::width(self)],
        }
    }
}

impl<AB: NativeAirBuilder> NativeAir<AB> for PqLeafAir
where
    AB::F: PrimeField32,
{
    fn finite_lookup_provider(&self) -> Option<prover_core::ir::air::FiniteLookupProvider> {
        match self {
            Self::Blake3Xor(a) => NativeAir::<AB>::finite_lookup_provider(a),
            _ => None,
        }
    }

    fn width(&self) -> usize {
        BaseAir::<AB::F>::width(self)
    }

    fn num_public_values(&self) -> usize {
        match self {
            Self::BatchAgg(a) => NativeAir::<AB>::num_public_values(a),
            _ => 0,
        }
    }

    fn required_max_beta_power(&self) -> usize {
        match self {
            Self::NodeRange(a) => NativeAir::<AB>::required_max_beta_power(a),
            Self::XmssSig(a) => NativeAir::<AB>::required_max_beta_power(a),
            Self::SlhSig(a) => NativeAir::<AB>::required_max_beta_power(a),
            Self::SlhTreeDigest(a) => NativeAir::<AB>::required_max_beta_power(a),
            Self::SlhForsDigest(a) => NativeAir::<AB>::required_max_beta_power(a),
            Self::ForsLeaf(a) => NativeAir::<AB>::required_max_beta_power(a),
            Self::HtLayer(a) => NativeAir::<AB>::required_max_beta_power(a),
            Self::WotsThird(a) => NativeAir::<AB>::required_max_beta_power(a),
            Self::XmssWotsChain(a) | Self::XmssWotsChainTail(a) => {
                NativeAir::<AB>::required_max_beta_power(a)
            }
            Self::SlhWotsChain(a) | Self::SlhWotsChainTail(a) => {
                NativeAir::<AB>::required_max_beta_power(a)
            }
            Self::XmssMerkleStep(a) => NativeAir::<AB>::required_max_beta_power(a),
            Self::SlhMerkleStep(a) => NativeAir::<AB>::required_max_beta_power(a),
            Self::MultiLeaf(a) => NativeAir::<AB>::required_max_beta_power(a),
            Self::BatchAgg(a) => NativeAir::<AB>::required_max_beta_power(a),
            Self::Blake3CompressHead(a)
            | Self::Blake3CompressTail(a)
            | Self::Blake3CompressRemainder(a) => NativeAir::<AB>::required_max_beta_power(a),
            Self::Blake3Xor(a) => NativeAir::<AB>::required_max_beta_power(a),
        }
    }

    fn build(&self, builder: &mut AB) {
        match self {
            Self::NodeRange(a) => a.build(builder),
            Self::XmssSig(a) => a.build(builder),
            Self::SlhSig(a) => a.build(builder),
            Self::SlhTreeDigest(a) => a.build(builder),
            Self::SlhForsDigest(a) => a.build(builder),
            Self::ForsLeaf(a) => a.build(builder),
            Self::HtLayer(a) => a.build(builder),
            Self::WotsThird(a) => a.build(builder),
            Self::XmssWotsChain(a) | Self::XmssWotsChainTail(a) => a.build(builder),
            Self::SlhWotsChain(a) | Self::SlhWotsChainTail(a) => a.build(builder),
            Self::XmssMerkleStep(a) => a.build(builder),
            Self::SlhMerkleStep(a) => a.build(builder),
            Self::MultiLeaf(a) => a.build(builder),
            Self::BatchAgg(a) => a.build(builder),
            Self::Blake3CompressHead(a)
            | Self::Blake3CompressTail(a)
            | Self::Blake3CompressRemainder(a) => a.build(builder),
            Self::Blake3Xor(a) => a.build(builder),
        }
    }
}
