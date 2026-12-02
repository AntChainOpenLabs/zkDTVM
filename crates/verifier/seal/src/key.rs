use alloc::string::String;
use core::{fmt, str::FromStr};

/// The complete public key for verifying one prepared application.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
#[repr(transparent)]
pub struct SealKey([u8; 32]);

impl SealKey {
    /// Decode the 32-byte binary key representation.
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Return the binary form used by standalone verifiers.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Encode the key as a `zkdt:` URI with lowercase hexadecimal digits.
    pub fn to_uri(&self) -> String {
        alloc::format!("zkdt:{self}")
    }
}

impl fmt::Display for SealKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidSealKey;

impl fmt::Display for InvalidSealKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a Seal key must contain exactly 32 bytes of hexadecimal data")
    }
}

impl core::error::Error for InvalidSealKey {}

impl FromStr for SealKey {
    type Err = InvalidSealKey;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let hex = input.strip_prefix("zkdt:").or_else(|| input.strip_prefix("0x")).unwrap_or(input);
        if hex.len() != 64 {
            return Err(InvalidSealKey);
        }
        let digit = |b| match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(InvalidSealKey),
        };
        let mut bytes = [0; 32];
        for (byte, pair) in bytes.iter_mut().zip(hex.as_bytes().as_chunks::<2>().0) {
            *byte = (digit(pair[0])? << 4) | digit(pair[1])?;
        }
        Ok(Self(bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::SealKey;
    use alloc::format;

    #[test]
    fn key_wire_forms_agree() {
        let bytes = core::array::from_fn(|i| (7 * i) as u8);
        let key = SealKey::from_bytes(bytes);
        assert_eq!(key.as_bytes(), &bytes);
        for text in [format!("{key}"), format!("0x{key}"), key.to_uri()] {
            assert_eq!(text.parse::<SealKey>(), Ok(key));
        }
    }
}
