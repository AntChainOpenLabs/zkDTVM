//! Canonical manifest transcript encoding.
use crate::protocol::{
    hash::{digest_limbs, BlakePurpose},
    statement::hash_bytes,
    Val,
};
use p3_field::{AbstractField, PrimeField32};

pub const VERSION: u16 = 1;
pub type Digest<T = Val> = [T; 16];

pub fn integer<T: AbstractField>(value: u64) -> [T; 4] {
    core::array::from_fn(|i| T::from_canonical_u16((value >> (16 * i)) as u16))
}

/// Implementations register the actual hash blocks and bind all supplied
/// limbs. Native hashing alone is not recursive authentication.
pub trait Hasher<T> {
    fn hash(&mut self, purpose: BlakePurpose, words: &[T]) -> Result<Digest<T>, &'static str>;
}
pub struct NativeHasher;
impl Hasher<Val> for NativeHasher {
    fn hash(&mut self, purpose: BlakePurpose, words: &[Val]) -> Result<Digest, &'static str> {
        let mut bytes = Vec::with_capacity(2 * words.len());
        for word in words {
            let word =
                u16::try_from(word.as_canonical_u32()).map_err(|_| "manifest u16 encoding")?;
            bytes.extend(word.to_le_bytes());
        }
        Ok(digest_limbs(&hash_bytes(purpose, &bytes)))
    }
}

pub fn bind_member_tag<E: AbstractField + Copy>(
    context: &Digest<E>,
    role: u16,
    ordinal: &[E; 4],
    tape: &mut impl crate::engine::sumcheck::SumcheckTranscript<E>,
) {
    tape.observe(E::from_canonical_u32(0x34434d));
    tape.observe(E::from_canonical_u16(VERSION));
    for &limb in context {
        tape.observe(limb);
    }
    tape.observe(E::from_canonical_u16(role));
    for &limb in ordinal {
        tape.observe(limb);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_rejects_noncanonical_limbs() {
        assert!(NativeHasher
            .hash(BlakePurpose::ManifestLeaf, &[Val::from_canonical_u32(65536)])
            .is_err());
    }
}
