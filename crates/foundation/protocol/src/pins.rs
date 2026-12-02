//! Proof-side constants whose values are part of circuit compatibility.

pub const CHALLENGE_EXTENSION_DEGREE: usize = 5;
pub const SEAL_COLUMN_ALIGNMENT: usize = 1;
pub const PROOF_MAX_NUM_PVS: usize = 161;
pub const RECURSION_NUM_PV_ELTS: usize = 159;
pub const LOCAL_LOOKUP_POW_BITS: usize = 20;

/// Shared verifying-key transcript prefix (GKV1 in little-endian ASCII).
pub const VK_TAG: u32 = 0x3156_4b47;
/// Transcript domain for the verifier-derived active AIR inventory ("ASH1" LE).
pub const ACTIVE_SHAPE_TAG: u32 = 0x3148_5341;
/// Transcript domain for the terminal Seal LogUp-GKR algebraic phase ("GKR4" BE).
pub const SEAL_TRANSCRIPT_DOMAIN: u32 = 0x474b_5234;

const _: [(); 161] = [(); PROOF_MAX_NUM_PVS];

/// Native byte PCS transcript framing, distinct from the statement registry.
pub const PCS_COMMITMENT_TAG: u32 = 0x3153_4350;
pub const PCS_SUITE_TAG: u32 = 0x3153_5550;
