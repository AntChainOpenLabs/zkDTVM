//! Shared receipt envelope and borrowed Seal payload admission.

use alloc::vec::Vec;
use whir_verify::VerifyError;

#[cfg(feature = "catalog")]
use crate::admit_seal_payload;
use crate::{
    seal::{receipt_statement, VerifiedSeal},
    SealKey, SealMode, MAX_SEAL_BYTES,
};

pub const RECEIPT_MAGIC: [u8; 8] = *b"DT_RCPT\0";
pub const RECEIPT_SCHEMA: u16 = 1;
pub const RECEIPT_HEADER_BYTES: usize = 99;
pub const MAX_PUBLIC_BYTES: usize = 1 << 30;
pub const MAX_SEAL_RECEIPT_BYTES: usize = RECEIPT_HEADER_BYTES + MAX_PUBLIC_BYTES + MAX_SEAL_BYTES;
const SEAL_PAYLOAD: u8 = 1;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ReceiptHeader {
    pub program: [u8; 32],
    pub key: [u8; 32],
    pub cycles: Option<u64>,
    pub public_len: u64,
    pub proof_len: u64,
}

impl ReceiptHeader {
    pub fn encode(&self) -> [u8; RECEIPT_HEADER_BYTES] {
        let mut bytes = [0; RECEIPT_HEADER_BYTES];
        bytes[..8].copy_from_slice(&RECEIPT_MAGIC);
        bytes[8..10].copy_from_slice(&RECEIPT_SCHEMA.to_le_bytes());
        bytes[10] = SEAL_PAYLOAD;
        bytes[11..43].copy_from_slice(&self.program);
        bytes[43..75].copy_from_slice(&self.key);
        bytes[75..83].copy_from_slice(&self.cycles.unwrap_or(u64::MAX).to_le_bytes());
        bytes[83..91].copy_from_slice(&self.public_len.to_le_bytes());
        bytes[91..].copy_from_slice(&self.proof_len.to_le_bytes());
        bytes
    }

    pub fn decode(bytes: &[u8; RECEIPT_HEADER_BYTES]) -> Result<Self, VerifyError> {
        if bytes[..8] != RECEIPT_MAGIC
            || bytes[8..10] != RECEIPT_SCHEMA.to_le_bytes()
            || bytes[10] != SEAL_PAYLOAD
        {
            return Err(VerifyError::Encoding);
        }
        let cycles = u64::from_le_bytes(bytes[75..83].try_into().unwrap());
        Ok(Self {
            program: bytes[11..43].try_into().unwrap(),
            key: bytes[43..75].try_into().unwrap(),
            cycles: (cycles != u64::MAX).then_some(cycles),
            public_len: u64::from_le_bytes(bytes[83..91].try_into().unwrap()),
            proof_len: u64::from_le_bytes(bytes[91..].try_into().unwrap()),
        })
    }

    pub fn admit_lengths(&self, file_len: u64, maximum_proof: u64) -> Result<(), VerifyError> {
        if self.public_len > MAX_PUBLIC_BYTES as u64
            || self.proof_len == 0
            || self.proof_len > maximum_proof
        {
            return Err(VerifyError::Shape);
        }
        let total = (RECEIPT_HEADER_BYTES as u64)
            .checked_add(self.public_len)
            .and_then(|len| len.checked_add(self.proof_len));
        if total != Some(file_len) {
            return Err(VerifyError::Encoding);
        }
        Ok(())
    }
}

pub(crate) struct SealReceiptRef<'a> {
    pub header: ReceiptHeader,
    pub public: &'a [u8],
    pub seal: &'a [u8],
}

impl<'a> SealReceiptRef<'a> {
    fn split(bytes: &'a [u8]) -> Result<Self, VerifyError> {
        let (header, payload) =
            bytes.split_first_chunk::<RECEIPT_HEADER_BYTES>().ok_or(VerifyError::Encoding)?;
        let header = ReceiptHeader::decode(header)?;
        header.admit_lengths(bytes.len() as u64, MAX_SEAL_BYTES as u64)?;
        let (public, seal) = payload.split_at(header.public_len as usize);
        Ok(Self { header, public, seal })
    }

    pub(crate) fn checked(bytes: &'a [u8]) -> Result<(Self, VerifiedSeal), crate::VerifyError> {
        let format = crate::VerifyError::ReceiptFormat;
        let receipt = Self::split(bytes).map_err(|_| format)?;
        let statement = receipt_statement(receipt.seal).map_err(|_| format)?;
        if receipt.header.program != statement.elf_sha256 {
            return Err(format);
        }
        Ok((receipt, statement))
    }

    #[cfg(feature = "catalog")]
    pub fn decode(bytes: &'a [u8]) -> Result<Self, VerifyError> {
        let receipt = Self::split(bytes)?;
        admit_seal_payload(receipt.seal)?;
        Ok(receipt)
    }
}

/// A bounded envelope containing a bare Seal and its public output.
///
/// Decode with [Self::from_bytes] and authenticate with a trusted key using the verifier.
/// Cycles are execution metadata and are outside the authenticated statement.
#[derive(Clone, Debug)]
pub struct Receipt {
    header: ReceiptHeader,
    public: Vec<u8>,
    seal: Vec<u8>,
    mode: SealMode,
    exit_code: u32,
}

impl Receipt {
    /// Decode the envelope. Authenticate the returned receipt with a trusted key.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, crate::VerifyError> {
        let (receipt, statement) = SealReceiptRef::checked(bytes)?;
        Ok(Self {
            header: receipt.header,
            public: receipt.public.to_vec(),
            seal: receipt.seal.to_vec(),
            mode: statement.mode,
            exit_code: statement.exit_code,
        })
    }

    #[doc(hidden)]
    pub fn from_parts(
        key: SealKey,
        seal: Vec<u8>,
        public: Vec<u8>,
        cycles: u64,
    ) -> Result<Self, crate::VerifyError> {
        let statement = receipt_statement(&seal)?;
        if public.len() > MAX_PUBLIC_BYTES || cycles == u64::MAX {
            return Err(crate::VerifyError::ReceiptFormat);
        }
        Ok(Self {
            header: ReceiptHeader {
                program: statement.elf_sha256,
                key: *key.as_bytes(),
                cycles: Some(cycles),
                public_len: public.len() as u64,
                proof_len: seal.len() as u64,
            },
            public,
            seal,
            mode: statement.mode,
            exit_code: statement.exit_code,
        })
    }

    /// Encode the envelope for storage or transport.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes =
            Vec::with_capacity(RECEIPT_HEADER_BYTES + self.public.len() + self.seal.len());
        bytes.extend(self.header.encode());
        bytes.extend_from_slice(&self.public);
        bytes.extend_from_slice(&self.seal);
        bytes
    }

    /// Write the same envelope as `to_bytes` without copying the payloads.
    #[cfg(feature = "std")]
    pub fn write_to(&self, mut writer: impl std::io::Write) -> std::io::Result<()> {
        writer.write_all(&self.header.encode())?;
        writer.write_all(&self.public)?;
        writer.write_all(&self.seal)
    }

    /// Borrow the bare Seal, independent of the receipt envelope.
    pub fn seal_bytes(&self) -> &[u8] {
        &self.seal
    }
    /// Borrow the public output. Receipt verification checks its digest.
    pub fn public_bytes(&self) -> &[u8] {
        &self.public
    }
    /// Return the prover's guest cycle count, if present. This field is unauthenticated.
    pub fn cycles(&self) -> Option<u64> {
        self.header.cycles
    }
    /// Return the exit code read from the Seal statement.
    pub fn exit_code(&self) -> u32 {
        self.exit_code
    }
    /// Return the terminal mode read from the Seal header.
    pub fn mode(&self) -> SealMode {
        self.mode
    }

    #[cfg(feature = "catalog")]
    pub(crate) fn borrowed(&self) -> SealReceiptRef<'_> {
        SealReceiptRef { header: self.header, public: &self.public, seal: &self.seal }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admits_exact_receipt_length() {
        let header = ReceiptHeader {
            program: [0; 32],
            key: [0; 32],
            cycles: Some(6026),
            public_len: 12,
            proof_len: 200_000,
        };
        let exact = RECEIPT_HEADER_BYTES as u64 + header.public_len + header.proof_len;
        assert!(header.admit_lengths(exact, MAX_SEAL_BYTES as u64).is_ok());
        assert_eq!(
            header.admit_lengths(exact + 1, MAX_SEAL_BYTES as u64),
            Err(VerifyError::Encoding)
        );
    }
}
