//! Lossless manifest hashing through the ordinary constrained BLAKE provider.
//! Each message limb is bound to the actual block input; each returned digest
//! consumes the authenticated final block, including its exact byte count.
use crate::{
    chips::{
        interaction_registry::{BLAKE_BLOCK_SCHEMA, BLAKE_RESULT_SCHEMA},
        machine::VerifierRecord,
        transcript::blake3::BlakeRecord,
    },
    dsl::{
        bounded::Prefix,
        circuit::{self, Input, Variable as V},
    },
    seal::config::{EF, F},
};
use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use prover_core::{
    protocol::hash::{digest_limbs, BlakePurpose},
    schema::manifest::tree::{Digest, Hasher},
};

pub struct HashRecorder {
    proof: usize,
    next: usize,
    materialize: bool,
    blocks: BlakeRecord,
}
impl HashRecorder {
    /// The proof namespace is allocated by the owning verifier template.
    pub fn new(proof: usize) -> Self {
        Self::for_reader(proof, true)
    }
    pub fn for_reader(proof: usize, materialize: bool) -> Self {
        Self { proof, next: 0, materialize, blocks: BlakeRecord::default() }
    }
    pub fn attach(self, mut record: VerifierRecord) -> VerifierRecord {
        record.blake.append(self.blocks);
        record
    }
    /// A fixed message capacity with an authenticated active prefix. Omitted
    /// blocks have zero multiplicity; an active empty message still hashes its
    /// actual empty first/final block. The prefix comes from proved geometry.
    pub fn hash_bounded(
        &mut self,
        purpose: BlakePurpose,
        active: V,
        words: &[V],
        prefix: &Prefix,
    ) -> Result<Digest<V>, &'static str> {
        if words.len() != prefix.enabled.len() {
            return Err("manifest hash capacity");
        }
        self.record(purpose, active, words, &prefix.enabled, prefix.length)
    }
    fn record(
        &mut self,
        purpose: BlakePurpose,
        active: V,
        words: &[V],
        flags: &[V],
        length: V,
    ) -> Result<Digest<V>, &'static str> {
        // The active prefix gives an exact byte count below the base modulus.
        // Encode both u16 limbs; production row fragments can exceed 64 KiB.
        if words.len() > (F::ORDER_U32 as usize - 1) / 2 {
            return Err("manifest hash message bound");
        }
        (active * (active - V::one())).assert_zero();
        let request = self.next;
        self.next += 1;
        let mut message = Vec::new();
        let materialize = self.materialize && !active.value().is_zero();
        if materialize {
            for (&word, &enabled) in words.iter().zip(flags) {
                if enabled.value().is_zero() {
                    continue;
                }
                let value = word.value();
                let limbs: &[F] = value.as_base_slice();
                if limbs[1..].iter().any(|x| *x != F::zero()) {
                    return Err("manifest non-base hash limb");
                }
                let word = u16::try_from(limbs[0].as_canonical_u32())
                    .map_err(|_| "manifest u16 hash limb")?;
                message.extend(word.to_le_bytes());
            }
        }
        let digest = if materialize {
            self.blocks.record_hash(self.proof, request, purpose, &message)
        } else {
            [0; 32]
        };
        let prefix = [
            V::from_canonical_usize(self.proof),
            V::from_canonical_u8(purpose as u8),
            V::two(),
            V::from_canonical_usize(request),
            V::zero(),
            V::zero(),
            V::zero(),
            V::zero(),
            V::zero(),
        ];
        for block in 0..words.len().div_ceil(32).max(1) {
            let start = 32 * block;
            let enabled = active * if block == 0 { V::one() } else { flags[start] };
            let end = (start + 32).min(words.len());
            let used = flags[start..end].iter().copied().sum::<V>() * V::two();
            let mut input = prefix.to_vec();
            input.extend([length * V::two(), V::from_canonical_usize(64 * block)]);
            input.push(used);
            for i in 0..32 {
                input.push(if start + i < words.len() {
                    words[start + i] * flags[start + i]
                } else {
                    V::zero()
                });
            }
            circuit::bind_when(BLAKE_BLOCK_SCHEMA, true, enabled, input);
        }
        let result = digest_limbs::<F>(&digest).map(|x| V::input(EF::from_base(x), Input::Private));
        let mut output = prefix.to_vec();
        output.push(length * V::two());
        output.extend(result);
        circuit::bind_when(BLAKE_RESULT_SCHEMA, false, active, output);
        for value in result {
            ((V::one() - active) * value).assert_zero();
        }
        Ok(result)
    }
}
impl Hasher<V> for HashRecorder {
    fn hash(&mut self, purpose: BlakePurpose, words: &[V]) -> Result<Digest<V>, &'static str> {
        self.record(
            purpose,
            V::one(),
            words,
            &vec![V::one(); words.len()],
            V::from_canonical_usize(words.len()),
        )
    }
}
