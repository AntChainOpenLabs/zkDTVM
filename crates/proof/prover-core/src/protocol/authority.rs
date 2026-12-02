//! Backend-owned protocol authority identity.

pub const NATIVE_VERSION: u16 = 2;
pub const NATIVE_TAG: u16 = 0x4e41;

/// Canonical native protocol identity bound into statements and keys.
pub fn native_identity() -> [u8; 32] {
    crate::protocol::blake3::descriptor(
        b"zkdtvm/native-authority",
        [
            crate::protocol::blake3::inner_profile_id().as_slice(),
            &NATIVE_VERSION.to_le_bytes(),
            &::protocol::revision::WHIR_PROTOCOL_VERSION.to_le_bytes(),
            &::protocol::revision::RECURSION_AIR_REGISTRY_VERSION.to_le_bytes(),
        ],
    )
}
