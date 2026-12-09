//! Portable Seal verification against a trusted application key and the AIR catalog.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

#[cfg(any(feature = "catalog", test))]
mod algebra;
mod catalog;
#[cfg(all(feature = "catalog", feature = "std"))]
#[doc(hidden)]
pub mod files;
mod key;
mod program;
mod receipt;
mod seal;
mod statement;
mod verifier;

pub use key::{InvalidSealKey, SealKey};
#[doc(hidden)]
pub use statement::{limbs as digest_limbs, StatementSlots};
#[cfg(feature = "catalog")]
pub use verifier::Verifier;
pub use verifier::VerifyError;

#[doc(hidden)]
pub mod air {
    #[cfg(feature = "catalog")]
    pub use crate::algebra::{verify_algebra, ActiveChip, AlgebraClaims, PreparedChip};
    pub use crate::{
        catalog::{BakedCatalog, BakedChip},
        program::{Chip, Known, Lookup, Node, Operation, Source},
    };
}

#[cfg(feature = "catalog")]
use receipt::SealReceiptRef;
pub use receipt::{Receipt, MAX_PUBLIC_BYTES, MAX_SEAL_RECEIPT_BYTES, RECEIPT_MAGIC};
#[doc(hidden)]
pub use seal::{
    admit_seal_payload, derive_seal_key, encode_header, header_bytes, mode_pin, SealModeVk,
    ROOT_CONTEXT,
};
pub use seal::{OutputHash, PublicOutputHasher, SealMode, VerifiedSeal, MAX_SEAL_BYTES};

#[doc(hidden)]
pub use seal::SealStatement;

/// Canonically compressed static verifier programs for all supported Seal machines.
#[cfg(feature = "catalog")]
pub static STATIC_SEAL_TABLE: &[u8] = include_bytes!("../seal-air.deflate");
