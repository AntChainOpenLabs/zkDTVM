use crate::chips::interaction::{RecursionInteractionIdx, RecursionInteractionIndexSpace};

pub const PER_PROOF_RECURSION_INTERACTION_IDX_START: usize = 1000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RecursionInteractionSchema {
    pub name: &'static str,
    pub interaction_idx: RecursionInteractionIdx,
    pub index_space: RecursionInteractionIndexSpace,
    pub payload_arity: usize,
}

impl RecursionInteractionSchema {
    pub const fn global(name: &'static str, interaction_idx: usize, payload_arity: usize) -> Self {
        assert!(interaction_idx < PER_PROOF_RECURSION_INTERACTION_IDX_START);
        Self {
            name,
            interaction_idx: RecursionInteractionIdx(interaction_idx),
            index_space: RecursionInteractionIndexSpace::Global,
            payload_arity,
        }
    }

    pub const fn per_proof(
        name: &'static str,
        interaction_idx: usize,
        payload_arity: usize,
    ) -> Self {
        assert!(interaction_idx >= PER_PROOF_RECURSION_INTERACTION_IDX_START);
        Self {
            name,
            interaction_idx: RecursionInteractionIdx(interaction_idx),
            index_space: RecursionInteractionIndexSpace::PerProof,
            payload_arity,
        }
    }

    pub const fn proof_idx_arity(&self) -> usize {
        match self.index_space {
            RecursionInteractionIndexSpace::Global => 0,
            RecursionInteractionIndexSpace::PerProof => 1,
        }
    }

    pub const fn denominator_value_count(&self) -> usize {
        1 + self.proof_idx_arity() + self.payload_arity
    }

    pub const fn required_max_beta_power_floor(&self) -> usize {
        let values_width = self.denominator_value_count();
        if values_width > 13 {
            values_width
        } else {
            13
        }
    }
}

// Reserved schema identifiers remain unassigned.
// 3, 6, 7, 8, 9, 12, 13, 15, 1008, 1010, 1011, 1012, 1013, 1014, 1018, 1019,
// 1023, 1024, 1025, 1026, 1027, 1028, 1030, 1032, 1033, 1034, 1035, 1036, 1038,
// 1040, 1042, 1044, 1048, 1050, 1111, 1112
pub const RANGE_CHECKER_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("RangeChecker", 1, 2);
// Bus ids 2 (PowerChecker) and 24 (BlakeStateChain) are reserved.
// Note: keep reserved bus IDs unassigned.
pub const MERKLE_DIGEST_CHAIN_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("MerkleDigestChain", 1000, 21);
// Reserved protocol buses: 0, 11, 1001, 1006, 1007, 1039, 1043, 1045..=1047, 1056.
// Never reuse these IDs. The BLAKE stream owns their replacement protocols.
pub const MERKLE_COMMITMENT_ROOT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("MerkleCommitmentRoot", 1002, 17);
// Bus 1003 is reserved.
pub const MERKLE_LEAF_BLOCK_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("MerkleLeafBlock", 1004, 13);
pub const PROOF_SHAPE_BATCH_DIM_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("ProofShapeBatchDim", 1009, 6);
pub const BATCH_OPENING_POINT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("BatchOpeningPoint", 1017, 6);
/// Interaction key shared by producers and terminal consumers.
pub const PROOF_SHAPE_SUMMARY_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("ProofShapeSummary", 1022, 4);
pub const WHIR_TWIDDLE_POW_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("WhirTwiddlePow", 4, 3);
pub const WHIR_OPENED_EVAL_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("WhirOpenedEval", 1031, 9);

pub const BLAKE_XOR8_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("BlakeXor8", 16, 3);
pub const BLAKE_XOR4_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("BlakeXorSplit4", 17, 4);
pub const BLAKE_XOR7_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("BlakeXorSplit7", 18, 4);
pub const BLAKE_COMPRESSION_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("Blake3Compression", 25, 68);
pub const BLAKE_CONTEXT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("Blake3Context", 26, 17);
pub const BLAKE_POWER_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("Blake3Power", 27, 2);
pub const BLAKE_MASK_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("Blake3Mask", 21, 4);
pub const BLAKE_BLOCK_CHAIN_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3BlockChain", 1127, 26);
pub const BLAKE_BLOCK_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3Block", 1128, 43);
pub const BLAKE_RESULT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3RootResult", 1129, 25);
pub const BLAKE_BLOCK_RESET_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3BlockReset", 1130, 10);
pub const BLAKE_CV_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3Cv", 1131, 26);
pub const BLAKE_COMPLETION_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3Completion", 1132, 10);
pub const BLAKE_TRANSCRIPT_STATE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3TranscriptState", 1054, 22);
pub const BLAKE_TRANSCRIPT_EVENT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("BlakeTranscriptEvent", 1055, 4);
pub const BLAKE_FLUSH_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3Flush", 1133, 36);
pub const BLAKE_INPUT_CHAIN_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3InputChain", 1134, 39);
pub const BLAKE_INPUT_RESET_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3InputReset", 1135, 23);
pub const BLAKE_INPUT_ENDPOINT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3InputEndpoint", 1136, 28);

pub const BLAKE_MERKLE_INPUT_CHAIN_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3MerkleChain", 1137, 27);
pub const BLAKE_MERKLE_RESET_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3MerkleReset", 1138, 11);
pub const BLAKE_MERKLE_ENDPOINT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("Blake3MerkleEndpoint", 1139, 12);
// Global 19–20 and per-proof 1051–1053 and 1057–1059 are reserved.

pub const CORE_PCS_GEOMETRY_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CorePcsGeometry", 1060, 3);
pub const CORE_ROUND_CHALLENGE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("OriginalRoundChallenge", 1061, 6);
pub const CORE_TERMINAL_VALUE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreTerminalValue", 1062, 8);
pub const CORE_GROUP_INFO_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreGroupInfo", 1063, 18);
pub const CORE_GROUP_VALUE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreGroupValue", 1064, 8);
pub const CORE_GROUP_OUTPUT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreGroupOutput", 1065, 7);
pub const CORE_STATEMENT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreStatement", 1066, 9);
pub const CORE_POINT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CorePoint", 1067, 6);
pub const CORE_ROUND_CHAIN_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("OriginalRoundChain", 1068, 12);
pub const CORE_QUERY_INFO_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreQueryInfo", 1069, 3);
pub const CORE_INPUT_VALUE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreInputValue", 1070, 6);
pub const CORE_BLOCK_WEIGHT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreBlockWeight", 1071, 11);
pub const CORE_TAIL_WEIGHT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreTailWeight", 1072, 7);
pub const CORE_COEFFICIENT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("WhirCoefficient", 1073, 8);
pub const CORE_LEAF_CHAIN_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreLeafChain", 1074, 10);
pub const CORE_UNIT_RESULT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreUnitResult", 1075, 9);
pub const CORE_UNIT_VALUE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreUnitValue", 1076, 9);
pub const CORE_INPUT_REQUEST_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreInputRequest", 1077, 2);
pub const CORE_INPUT_CHAIN_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreInputChain", 1078, 9);
pub const CORE_INPUT_CATALOG_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreInputCatalog", 1079, 4);
pub const CORE_LAYOUT_INFO_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreLayoutInfo", 1080, 11);
pub const CORE_ORIGINAL_POINT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreOriginalPoint", 1081, 6);
pub const CORE_SELECTOR_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreSelector", 1082, 6);
// Bus 1083 (CoreBeta) is reserved.
pub const CORE_BATCH_EQ_OFFSET_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreBatchEqOffset", 1119, 1);
pub const CORE_BATCH_EQ_NODE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreBatchEqNode", 1117, 8);
pub const CORE_BATCH_EQ_LEAF_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreBatchEqLeaf", 1118, 7);
pub const CORE_BATCH_EQ_CHALLENGE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreBatchEqChallenge", 1120, 7);
pub const CORE_CLAIMS_CURSOR_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreClaimsCursor", 1084, 3);
pub const CORE_PREFIX_SUM_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CorePrefixSum", 1085, 0);
pub const CORE_GLOBAL_POOL_CHAIN_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreGlobalPoolChain", 1086, 3);
pub const CORE_UNIT_WIDTH_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreUnitWidth", 1087, 3);
pub const CORE_CATALOG_CHAIN_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreCatalogChain", 1088, 5);
pub const CORE_PEAK_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CorePeak", 1089, 1);
pub const CORE_MERKLE_SHAPE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreMerkleShape", 1090, 3);
pub const CORE_POOL_INFO_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CorePoolInfo", 1091, 9);
pub const CORE_GLOBAL_BLOCK_BASE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreGlobalBlockBase", 1092, 3);
pub const CORE_ORIGINAL_COLUMN_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreOriginalColumn", 1093, 8);
pub const CORE_BLOCK_CURSOR_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreBlockCursor", 1094, 3);
pub const CORE_PREP_WORD_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CorePrepWord", 1095, 3);

pub const CORE_SOURCE_INFO_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreSourceInfo", 1096, 12);
pub const CORE_SOURCE_COLUMN_CURSOR_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreSourceColumnCursor", 1097, 3);
pub const CORE_ACTIVE_CHIP_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreActiveChip", 1098, 3);
pub const CORE_PREP_PRESENCE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CorePrepPresence", 1099, 7);
pub const CORE_POOL_SPAN_CHAIN_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CorePoolSpanChain", 1100, 5);
pub const CORE_POOL_ORDER_CHAIN_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CorePoolOrderChain", 1101, 6);
// Bus 1102 (CorePoolGlobalToken) is retired; WhirPool owns both orders.

pub const CORE_SOURCE_POOL_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreSourcePool", 1103, 4);

pub const MERKLE_ROOT_SHAPE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("MerkleRootShape", 1104, 3);
pub const MERKLE_LEAF_ROUTE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("MerkleLeafRoute", 1105, 6);
pub const CORE_LEAF_GEOMETRY_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreLeafGeometry", 1106, 5);

pub const MERKLE_INJECT_LEVEL_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("MerkleInjectLevel", 1140, 2);

pub const CORE_DIRECTORY_BATCH_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreDirectoryBatch", 1107, 3);
pub const CORE_DIRECTORY_LENGTH_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreDirectoryLength", 1108, 2);
pub const CORE_TERMINAL_GEOMETRY_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("CoreTerminalGeometry", 22, 18);
pub const CORE_TERMINAL_SIZE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("CoreTerminalSize", 23, 2);
pub const CORE_TERMINAL_COVERAGE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CoreTerminalCoverage", 1109, 4);
pub const CORE_PREFIX_PARTIAL_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CorePrefixPartial", 1110, 18);
pub const VERIFIER_WIRE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("CircuitWire", 95, 6);
pub const PUBLIC_VALUE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("PublicValue", 96, 2);
pub const REGION_PORT_PUBLISH: RecursionInteractionSchema =
    RecursionInteractionSchema::global("RegionPortPublish", 97, 3);
pub const REGION_PORT_READ: RecursionInteractionSchema =
    RecursionInteractionSchema::global("RegionPortRead", 98, 3);
pub const REGION_REQUEST_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("RegionRequest", 100, 2);
pub const COMPOSITE_PREP_SOURCE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CompositePrepSource", 1113, 8);
pub const COMPOSITE_POOL_COUNT_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CompositePoolCount", 1114, 2);
pub const COMPOSITE_PROJECTION_SOURCE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CompositeProjectionSource", 1115, 10);
pub const COMPOSITE_PROJECTION_COLUMN_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::per_proof("CompositeProjectionColumn", 1116, 8);
pub const COMPOSITE_SOURCE_CATALOGUE_SCHEMA: RecursionInteractionSchema =
    RecursionInteractionSchema::global("CompositeSourceCatalog", 99, 5);

pub const RECURSION_SCHEMAS: &[RecursionInteractionSchema] = &[
    COMPOSITE_SOURCE_CATALOGUE_SCHEMA,
    COMPOSITE_PROJECTION_SOURCE_SCHEMA,
    COMPOSITE_PROJECTION_COLUMN_SCHEMA,
    COMPOSITE_PREP_SOURCE_SCHEMA,
    COMPOSITE_POOL_COUNT_SCHEMA,
    VERIFIER_WIRE_SCHEMA,
    PUBLIC_VALUE_SCHEMA,
    REGION_PORT_PUBLISH,
    REGION_PORT_READ,
    REGION_REQUEST_SCHEMA,
    CORE_DIRECTORY_BATCH_SCHEMA,
    CORE_DIRECTORY_LENGTH_SCHEMA,
    CORE_TERMINAL_GEOMETRY_SCHEMA,
    CORE_TERMINAL_SIZE_SCHEMA,
    CORE_TERMINAL_COVERAGE_SCHEMA,
    CORE_PCS_GEOMETRY_SCHEMA,
    CORE_ROUND_CHALLENGE_SCHEMA,
    CORE_TERMINAL_VALUE_SCHEMA,
    CORE_GROUP_INFO_SCHEMA,
    CORE_GROUP_VALUE_SCHEMA,
    CORE_GROUP_OUTPUT_SCHEMA,
    CORE_STATEMENT_SCHEMA,
    CORE_POINT_SCHEMA,
    CORE_ROUND_CHAIN_SCHEMA,
    CORE_QUERY_INFO_SCHEMA,
    CORE_INPUT_VALUE_SCHEMA,
    CORE_BLOCK_WEIGHT_SCHEMA,
    CORE_TAIL_WEIGHT_SCHEMA,
    CORE_COEFFICIENT_SCHEMA,
    CORE_LEAF_CHAIN_SCHEMA,
    CORE_UNIT_RESULT_SCHEMA,
    CORE_UNIT_VALUE_SCHEMA,
    CORE_INPUT_REQUEST_SCHEMA,
    CORE_INPUT_CHAIN_SCHEMA,
    CORE_INPUT_CATALOG_SCHEMA,
    CORE_LAYOUT_INFO_SCHEMA,
    CORE_SOURCE_INFO_SCHEMA,
    CORE_SOURCE_POOL_SCHEMA,
    MERKLE_ROOT_SHAPE_SCHEMA,
    MERKLE_INJECT_LEVEL_SCHEMA,
    MERKLE_LEAF_ROUTE_SCHEMA,
    CORE_LEAF_GEOMETRY_SCHEMA,
    CORE_SOURCE_COLUMN_CURSOR_SCHEMA,
    CORE_ACTIVE_CHIP_SCHEMA,
    CORE_PREP_PRESENCE_SCHEMA,
    CORE_POOL_SPAN_CHAIN_SCHEMA,
    CORE_POOL_ORDER_CHAIN_SCHEMA,
    CORE_ORIGINAL_POINT_SCHEMA,
    CORE_SELECTOR_SCHEMA,
    CORE_BATCH_EQ_OFFSET_SCHEMA,
    CORE_BATCH_EQ_NODE_SCHEMA,
    CORE_BATCH_EQ_LEAF_SCHEMA,
    CORE_BATCH_EQ_CHALLENGE_SCHEMA,
    CORE_CLAIMS_CURSOR_SCHEMA,
    CORE_PREFIX_SUM_SCHEMA,
    CORE_PREFIX_PARTIAL_SCHEMA,
    CORE_GLOBAL_POOL_CHAIN_SCHEMA,
    CORE_UNIT_WIDTH_SCHEMA,
    CORE_CATALOG_CHAIN_SCHEMA,
    CORE_PEAK_SCHEMA,
    CORE_MERKLE_SHAPE_SCHEMA,
    CORE_POOL_INFO_SCHEMA,
    CORE_GLOBAL_BLOCK_BASE_SCHEMA,
    CORE_ORIGINAL_COLUMN_SCHEMA,
    CORE_BLOCK_CURSOR_SCHEMA,
    CORE_PREP_WORD_SCHEMA,
    BLAKE_XOR8_SCHEMA,
    BLAKE_XOR4_SCHEMA,
    BLAKE_XOR7_SCHEMA,
    BLAKE_COMPRESSION_SCHEMA,
    BLAKE_CONTEXT_SCHEMA,
    BLAKE_POWER_SCHEMA,
    BLAKE_CV_SCHEMA,
    BLAKE_COMPLETION_SCHEMA,
    BLAKE_BLOCK_RESET_SCHEMA,
    BLAKE_INPUT_RESET_SCHEMA,
    BLAKE_INPUT_ENDPOINT_SCHEMA,
    BLAKE_MERKLE_RESET_SCHEMA,
    BLAKE_MERKLE_ENDPOINT_SCHEMA,
    BLAKE_MASK_SCHEMA,
    BLAKE_BLOCK_CHAIN_SCHEMA,
    BLAKE_BLOCK_SCHEMA,
    BLAKE_RESULT_SCHEMA,
    BLAKE_TRANSCRIPT_STATE_SCHEMA,
    BLAKE_TRANSCRIPT_EVENT_SCHEMA,
    BLAKE_FLUSH_SCHEMA,
    BLAKE_INPUT_CHAIN_SCHEMA,
    BLAKE_MERKLE_INPUT_CHAIN_SCHEMA,
    RANGE_CHECKER_SCHEMA,
    MERKLE_DIGEST_CHAIN_SCHEMA,
    MERKLE_COMMITMENT_ROOT_SCHEMA,
    MERKLE_LEAF_BLOCK_SCHEMA,
    PROOF_SHAPE_BATCH_DIM_SCHEMA,
    BATCH_OPENING_POINT_SCHEMA,
    PROOF_SHAPE_SUMMARY_SCHEMA,
    WHIR_TWIDDLE_POW_SCHEMA,
    WHIR_OPENED_EVAL_SCHEMA,
];

// All schema entries are constants. Check their unique identities once at compile time.
const _: () = {
    use p3_field::PrimeField32;
    use prover_core::{ir::air::PRIVATE_LOOKUP_SCHEMA_STRIDE, schema::composite::MAX_PARTS};
    assert!(
        (MAX_PARTS as u32 + 1) * PRIVATE_LOOKUP_SCHEMA_STRIDE
            < <crate::seal::config::F as PrimeField32>::ORDER_U32
    );
    let mut i = 0;
    while i < RECURSION_SCHEMAS.len() {
        assert!(RECURSION_SCHEMAS[i].interaction_idx.0 < PRIVATE_LOOKUP_SCHEMA_STRIDE as usize);
        let mut j = i + 1;
        while j < RECURSION_SCHEMAS.len() {
            assert!(
                RECURSION_SCHEMAS[i].interaction_idx.0 != RECURSION_SCHEMAS[j].interaction_idx.0,
                "duplicate recursion interaction index"
            );
            j += 1;
        }
        i += 1;
    }
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merkle_leaf_block_registry_slot_and_beta_floor_are_exact() {
        assert_eq!(MERKLE_LEAF_BLOCK_SCHEMA.interaction_idx.0, 1004);
        assert_eq!(MERKLE_LEAF_BLOCK_SCHEMA.index_space, RecursionInteractionIndexSpace::PerProof);
        assert_eq!(MERKLE_LEAF_BLOCK_SCHEMA.payload_arity, 13);
        assert_eq!(MERKLE_LEAF_BLOCK_SCHEMA.required_max_beta_power_floor(), 15);
    }
}
