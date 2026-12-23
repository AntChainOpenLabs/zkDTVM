//! Application verification keys, catalog roots, and trusted Seal and Apex pins.

use super::{verify_bare_seal, OutputHash};
use crate::{
    alu::AluKeys,
    byte::ByteKeys,
    core::CpuKeys,
    hash::HashKeys,
    input::InputKeys,
    memory::SortedRamKeys,
    numeric::NumericKeys,
    packet::{ComputationKeys, Registry},
    packing,
    static_keys::StaticKeys,
};
use p3_field::AbstractField;
use prover_core::{
    engine::proof::VerifyingKey,
    protocol::{
        hash::{digest_limbs, BlakePurpose},
        HartSuite, Val as F,
    },
    schema::{
        manifest::{
            profile::{Profile, LOGICAL_COUNT},
            tree::{integer, Digest, Hasher, NativeHasher},
        },
        statement,
        static_provider::{CatalogAuthority, CatalogKind},
    },
};
use serde::{Deserialize, Serialize};

const APPLICATION_SCHEMA: u32 = 1;

#[derive(Serialize, Deserialize)]
#[serde(remote = "OutputHash")]
enum OutputHashWire {
    Sha256,
    Blake3,
}

pub fn native_profile<S>(vk: &VerifyingKey<S>) -> Digest
where
    S: prover_core::ProofProtocol,
    prover_core::protocol::traits::Commitment<S>: AsRef<[u8; 32]>,
{
    digest_limbs(&prover_core::protocol::statement::hash_bytes(
        BlakePurpose::VerifyingKey,
        &vk.canonical_hash_bytes(),
    ))
}

pub(crate) fn application_digest<'a>(
    program_identity: &[u8; 32],
    exec_log: usize,
    memory_log: usize,
    output_hash: OutputHash,
    keys: impl IntoIterator<Item = (Profile, &'a VerifyingKey<HartSuite>)>,
    catalogs: [&CatalogAuthority; 2],
) -> Result<Digest, &'static str> {
    let mut words = vec![F::from_canonical_u16(0x4e52), F::one()];
    words.extend(statement::protocol_identity());
    words.extend(digest_limbs::<F>(program_identity));
    words.push(F::from_canonical_u8(output_hash.tag()));
    words.extend(integer::<F>(exec_log as u64));
    words.extend(integer::<F>(memory_log as u64));
    for (profile, key) in keys {
        words.push(F::from_canonical_u8(profile as u8));
        words.extend(native_profile(key));
    }
    for catalog in catalogs {
        words.extend(catalog.root);
        words.extend(integer::<F>(catalog.count as u64));
    }
    NativeHasher.hash(BlakePurpose::ApplicationKey, &words)
}

#[derive(Clone, Serialize, Deserialize)]
struct ApplicationKeyRaw {
    schema: u32,
    protocol: Digest,
    program_identity: [u8; 32],
    #[serde(with = "OutputHashWire")]
    output_hash: OutputHash,
    application: Digest,
    exec_log: usize,
    memory_log: usize,
    native: Vec<VerifyingKey<HartSuite>>,
    catalogs: [CatalogAuthority; 2],
    seal_app_id: [u8; 32],
    apex_pin: [u32; 16],
}

impl ApplicationKeyRaw {
    fn validate(&self) -> Result<(), String> {
        if self.schema != APPLICATION_SCHEMA
            || self.protocol != statement::protocol_identity()
            || self.native.len() != LOGICAL_COUNT
            || !(2..=23).contains(&self.exec_log)
            || !(1..=23).contains(&self.memory_log)
            || self.catalogs[0].kind != CatalogKind::Program
            || self.catalogs[1].kind != CatalogKind::Image
        {
            return Err("CPU native authority schema/profile".into());
        }
        for key in &self.native {
            key.paired_preprocessing_layout()?;
        }
        if application_digest(
            &self.program_identity,
            self.exec_log,
            self.memory_log,
            self.output_hash,
            Profile::ALL.into_iter().zip(&self.native),
            self.catalogs.each_ref(),
        )? != self.application
        {
            return Err("CPU native application identity".into());
        }
        Ok(())
    }
}

/// Immutable, validated application verification authority.
///
/// Can only be constructed by trusted preparation or validated deserialization;
/// cloning preserves immutability and validity without re-hashing.
#[derive(Clone)]
pub struct ApplicationKey {
    inner: ApplicationKeyRaw,
}

impl Serialize for ApplicationKey {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.inner.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ApplicationKey {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = ApplicationKeyRaw::deserialize(deserializer)?;
        raw.validate().map_err(serde::de::Error::custom)?;
        Ok(Self { inner: raw })
    }
}

impl ApplicationKey {
    pub(crate) fn from_registry(
        registry: &Registry,
        program_identity: [u8; 32],
        output_hash: OutputHash,
    ) -> Self {
        Self {
            inner: ApplicationKeyRaw {
                schema: APPLICATION_SCHEMA,
                protocol: statement::protocol_identity(),
                program_identity,
                output_hash,
                application: registry.application,
                exec_log: registry.cpu.log_capacity,
                memory_log: registry.sorted_ram.log_capacity,
                native: Profile::ALL
                    .into_iter()
                    .map(|profile| registry.key(profile).clone())
                    .collect(),
                catalogs: registry.providers.each_ref().map(|provider| provider.authority.clone()),
                seal_app_id: [0; 32],
                apex_pin: [0; 16],
            },
        }
    }

    pub(super) fn set_recursive_keys(&mut self, seal: zkdtvm_verifier::SealKey, pin: [u32; 16]) {
        self.inner.seal_app_id = *seal.as_bytes();
        self.inner.apex_pin = pin;
    }

    pub fn program_identity(&self) -> [u8; 32] {
        self.inner.program_identity
    }

    pub fn output_hash(&self) -> OutputHash {
        self.inner.output_hash
    }

    pub fn application(&self) -> Digest {
        self.inner.application
    }

    pub fn seal_key(&self) -> zkdtvm_verifier::SealKey {
        zkdtvm_verifier::SealKey::from_bytes(self.inner.seal_app_id)
    }

    pub(crate) fn pc_start(&self) -> F {
        self.inner.native[0].pc_start
    }

    /// Rebuild the verification registry from keys stored in `Profile::ALL` order.
    pub fn registry(&self) -> Result<Registry<(), ()>, String> {
        let key = |profile: Profile| self.inner.native[profile as usize].clone();
        let computation = Profile::ALL
            .into_iter()
            .filter_map(|profile| {
                if let Some(kind) = packing::numeric_profile(profile) {
                    Some((
                        profile,
                        ComputationKeys::Numeric(NumericKeys::from_verifying(key(profile), kind)),
                    ))
                } else {
                    packing::hash_profile(profile).map(|kind| {
                        (
                            profile,
                            ComputationKeys::Hash(HashKeys::from_verifying(key(profile), kind)),
                        )
                    })
                }
            })
            .collect();
        Ok(Registry {
            facts: (),
            cpu: CpuKeys::from_verifying(key(Profile::Cpu), self.inner.exec_log),
            alu: AluKeys::from_verifying(
                key(Profile::WideHigh),
                key(Profile::ByteMem),
                key(Profile::Bitwise),
                key(Profile::Shift),
                key(Profile::Mul),
                key(Profile::DivRem),
            ),
            computation,
            sorted_ram: SortedRamKeys::from_verifying(
                key(Profile::SortedRam),
                self.inner.memory_log,
                false,
            ),
            ram_origin: SortedRamKeys::from_verifying(
                key(Profile::RamOrigin),
                self.inner.memory_log,
                true,
            ),
            input: Profile::INPUT.map(|profile| InputKeys::from_verifying(key(profile), profile)),
            providers: Profile::DICTIONARIES.map(|profile| {
                StaticKeys::from_verifying(
                    key(profile),
                    self.inner.catalogs[profile.dictionary().unwrap()].clone(),
                )
            }),
            byte: ByteKeys::from_verifying(key(Profile::Byte)),
            application: self.inner.application,
        })
    }

    fn check_output(&self, fields: &[F], public: &[u8]) -> Result<(), String> {
        let statement = statement::Statement::from_fields(fields)?;
        if statement.output != self.inner.output_hash.digest(public) {
            return Err("CPU exported output digest".into());
        }
        Ok(())
    }

    pub fn verify_seal(&self, proof: &recursion::SealProof, public: &[u8]) -> Result<(), String> {
        verify_bare_seal(&self.seal_key(), proof.as_bytes(), Some(public)).map(|_| ())
    }

    pub fn verify_apex(
        &self,
        proof: &recursion::seal::ladder::CompleteProof,
        public: &[u8],
        key: recursion::seal::ladder::CompleteKey,
    ) -> Result<(), String> {
        self.check_output(&proof.proof.statement, public)?;
        if key.pin() != self.inner.apex_pin {
            return Err("Apex key differs from trusted application pin".into());
        }
        key.verify(proof, self.inner.application).map_err(str::to_owned)
    }
}
