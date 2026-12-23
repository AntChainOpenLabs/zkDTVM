use core::fmt;

#[cfg(feature = "catalog")]
use crate::{air::BakedCatalog, Receipt, SealKey, VerifiedSeal};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VerifyError {
    SealKeyMismatch,
    PublicOutputMismatch,
    NonZeroExitCode(u32),
    ReceiptFormat,
    Catalog(whir_verify::VerifyError),
    Proof(whir_verify::VerifyError),
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SealKeyMismatch => f.write_str("Seal key does not match the proof"),
            Self::PublicOutputMismatch => f.write_str("public output does not match the proof"),
            Self::NonZeroExitCode(code) => write!(f, "guest exited with code {code}"),
            Self::ReceiptFormat => f.write_str("invalid Seal receipt"),
            Self::Catalog(error) => write!(f, "invalid Seal AIR catalog: {error}"),
            Self::Proof(error) => write!(f, "invalid Seal proof: {error}"),
        }
    }
}

impl core::error::Error for VerifyError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Catalog(error) | Self::Proof(error) => Some(error),
            _ => None,
        }
    }
}

impl From<whir_verify::VerifyError> for VerifyError {
    fn from(error: whir_verify::VerifyError) -> Self {
        Self::Proof(error)
    }
}

/// Authenticates Seals against the embedded AIR catalog and an independently trusted key.
#[cfg(feature = "catalog")]
pub struct Verifier {
    #[cfg(feature = "std")]
    catalog: &'static BakedCatalog,
    #[cfg(not(feature = "std"))]
    catalog: BakedCatalog,
}

#[cfg(feature = "catalog")]
impl core::fmt::Debug for Verifier {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Verifier").finish_non_exhaustive()
    }
}

#[cfg(feature = "catalog")]
impl Verifier {
    pub fn new() -> Result<Self, VerifyError> {
        let decode = || {
            BakedCatalog::decode_compressed(crate::STATIC_SEAL_TABLE).map_err(VerifyError::Catalog)
        };
        #[cfg(feature = "std")]
        let catalog = {
            static CATALOG: std::sync::OnceLock<Result<BakedCatalog, VerifyError>> =
                std::sync::OnceLock::new();
            CATALOG.get_or_init(decode).as_ref().map_err(|error| *error)?
        };
        #[cfg(not(feature = "std"))]
        let catalog = decode()?;
        Ok(Self { catalog })
    }

    #[cfg(feature = "std")]
    #[doc(hidden)]
    pub fn into_catalog(self) -> &'static BakedCatalog {
        self.catalog
    }

    /// Authenticate a bare Seal. Supply the public output to check its digest as well.
    pub fn verify_seal(
        &self,
        key: &SealKey,
        seal: &[u8],
        public: Option<&[u8]>,
    ) -> Result<VerifiedSeal, VerifyError> {
        self.catalog.verify_bare(key, seal, public)
    }

    /// Authenticate a decoded receipt and its public output against an independent key.
    pub fn verify_receipt(
        &self,
        key: &SealKey,
        receipt: &Receipt,
    ) -> Result<VerifiedSeal, VerifyError> {
        self.catalog.verify_receipt(key, receipt.borrowed(), None)
    }

    /// Require a receipt and authenticate its Seal and borrowed public output.
    pub fn verify_receipt_bytes<'a>(
        &self,
        key: &SealKey,
        bytes: &'a [u8],
    ) -> Result<(VerifiedSeal, &'a [u8]), VerifyError> {
        let (receipt, _) = crate::SealReceiptRef::checked(bytes)?;
        let public = receipt.public;
        let seal = self.catalog.verify_receipt(key, receipt, None)?;
        Ok((seal, public))
    }

    /// Authenticate either a bare Seal or a receipt, including any public output in the receipt.
    pub fn verify_statement(
        &self,
        key: &SealKey,
        proof: &[u8],
    ) -> Result<VerifiedSeal, VerifyError> {
        self.verify_with_public(key, proof, None)
    }

    /// Authenticate a bare Seal or receipt and optionally check supplied public bytes.
    pub fn verify_with_public(
        &self,
        key: &SealKey,
        proof: &[u8],
        public: Option<&[u8]>,
    ) -> Result<VerifiedSeal, VerifyError> {
        if proof.starts_with(&crate::RECEIPT_MAGIC) {
            let receipt =
                crate::SealReceiptRef::decode(proof).map_err(|_| VerifyError::ReceiptFormat)?;
            self.catalog.verify_receipt(key, receipt, public)
        } else {
            self.verify_seal(key, proof, public)
        }
    }
}
