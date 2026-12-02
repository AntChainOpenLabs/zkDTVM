//! Ethereum recovery input, output and native replay layout.

pub const INPUT_WORDS: usize = 24;
pub const OUTPUT_WORDS: usize = 17;
pub const INPUT_BYTES: usize = 4 * INPUT_WORDS;
pub const OUTPUT_BYTES: usize = 4 * OUTPUT_WORDS;

/// Message and signature for Ethereum secp256k1 public key recovery.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryInput {
    /// Big-endian message digest.
    pub digest: [u8; 32],
    /// Little-endian signature scalar.
    pub r: [u8; 32],
    /// Little-endian signature scalar.
    pub s: [u8; 32],
}

/// The machine writes the first 68 bytes of this 72-byte aligned structure.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryOutput {
    /// Uncompressed affine coordinates `x || y`, each 32 bytes in big-endian order.
    /// Both coordinates are zero on failure.
    pub point: [u8; 64],
    /// One on success, zero on failure.
    pub success: u32,
}

const _: () = {
    assert!(size_of::<RecoveryInput>() == INPUT_BYTES);
    assert!(align_of::<RecoveryInput>() == 8);
    assert!(core::mem::offset_of!(RecoveryOutput, success) == 64);
    assert!(size_of::<RecoveryOutput>() == 72);
    assert!(align_of::<RecoveryOutput>() == 8);
};

/// Replay saves the canonical root (or the nonresidue certificate) after the RAM image.
pub const ROOT_WORDS: usize = 8;
pub const EVENT_WORDS: usize = INPUT_WORDS + OUTPUT_WORDS + ROOT_WORDS + 1;

/// Both spans have an aligned, non-overlapping ABI. The machine checks their word bounds.
pub fn separated(output: u32, input: u32) -> bool {
    output.is_multiple_of(8)
        && input.is_multiple_of(8)
        && (output.checked_add(OUTPUT_BYTES as u32).is_some_and(|end| end <= input)
            || input.checked_add(INPUT_BYTES as u32).is_some_and(|end| end <= output))
}
