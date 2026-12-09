//! Self-contained PQ Seal verifier built directly on `whir-verify`.
//!
//! Authenticates bare `< 300 KB` PQ Seal proofs against a 32-byte `PqSealKey` and returns the
//! verified `PqStatement` (`scheme_tag`, `sig_count`, `batch_commitment`, `common_msg_*`).

pub(crate) mod codec;
pub(crate) mod program;

use protocol::pins::VK_TAG;
use whir_verify::{Challenger, Digest, FunctionalClaims, KoalaBear, Reader, VerifyError};
use zkdtvm_verifier::air::{verify_algebra, ActiveChip, Chip, PreparedChip};

use crate::verifier::program::{VerifierCatalog, VerifierChip};

use crate::spec::{
    bytes32_to_limbs, PqStatement, PQ_PROTOCOL_VERSION, PQ_PUBLIC_LEN, PV_BATCH_COMMITMENT,
    PV_COMMON_MSG_DIGEST, PV_COMMON_MSG_FLAG, PV_SCHEME_TAG, PV_SIG_COUNT, PV_VERSION,
};

pub const MAGIC: &[u8; 8] = b"PQ_SEAL\0";
pub const WIRE_VERSION: u16 = 1;
pub const MAX_PQ_SEAL_BYTES: usize = zkdtvm_verifier::MAX_SEAL_BYTES;
pub const TARGET_PQ_SEAL_BYTES: usize = recursion::seal::proof::TARGET_SEAL_PROOF_BYTES;
pub const MAX_CHIPS: usize = 64;
const VK_OBSERVE_VERSION: u32 = 1;
const MODE_CONTEXT: &str = "zkdtvm-pq/seal-mode-pin";
const KEY_CONTEXT: &str = "zkdtvm-pq/seal-key";

/// 32-byte trusted verification key binding the PQ scheme, AIR catalog, and all five terminal modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PqSealKey([u8; 32]);

impl PqSealKey {
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Terminal Seal mode unified under a single 32-byte `PqSealKey`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PqSealMode {
    /// 0-layer direct proving of `PqLeafAir` on `TerminalSuite`.
    Direct = 0,
    /// 1-leaf recursive seal (`1 x PqLeaf`, `LeafOnly` static reader).
    LeafSealSingle = 1,
    /// 2-leaf recursive seal (`2 x PqLeaf`, `LeafOnly` static reader).
    LeafSealPair = 2,
    /// 3..=4-leaf recursive seal (`3..=4 x PqLeaf`, `LeafOnly` static reader).
    LeafSealQuad = 3,
    /// Multi-level folded seal (`1..=2` `LeafFold`/`TreeFold` certificates).
    FoldSeal = 4,
}

impl PqSealMode {
    pub const COUNT: usize = 5;

    pub const fn index(self) -> usize {
        self as usize
    }

    pub fn decode(tag: u8) -> Result<Self, VerifyError> {
        match tag {
            0 => Ok(Self::Direct),
            1 => Ok(Self::LeafSealSingle),
            2 => Ok(Self::LeafSealPair),
            3 => Ok(Self::LeafSealQuad),
            4 => Ok(Self::FoldSeal),
            _ => Err(VerifyError::Encoding),
        }
    }
}

/// Mode-specific preprocessing authority embedded in the Seal header and pinned by `PqSealKey`.
#[derive(Clone, Debug)]
pub struct PqModeVk {
    pub mode: PqSealMode,
    pub commitment: Digest,
    pub allowed_chips: Vec<u8>,
    pub required_mask: u64,
    pub prep_chips: Vec<(u8, u8)>,
    pub width_limit: u16,
}

impl PqModeVk {
    pub fn encode(&self) -> Result<Vec<u8>, VerifyError> {
        if self.allowed_chips.len() > MAX_CHIPS || self.prep_chips.len() > MAX_CHIPS {
            return Err(VerifyError::Shape);
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&self.commitment);
        bytes.push(self.allowed_chips.len() as u8);
        bytes.extend_from_slice(&self.allowed_chips);
        bytes.extend_from_slice(&self.required_mask.to_le_bytes());
        bytes.push(self.prep_chips.len() as u8);
        for &(id, height) in &self.prep_chips {
            bytes.extend_from_slice(&[id, height]);
        }
        bytes.extend_from_slice(&self.width_limit.to_le_bytes());
        Ok(bytes)
    }

    pub fn decode(reader: &mut Reader<'_>, mode: PqSealMode) -> Result<Self, VerifyError> {
        let commitment = reader.digest()?;
        let allowed_count = chip_count(reader)?;
        let allowed_chips = reader.take(allowed_count)?.to_vec();
        let required_bytes: [u8; 8] =
            reader.take(8)?.try_into().map_err(|_| VerifyError::Encoding)?;
        let required_mask = u64::from_le_bytes(required_bytes);
        let prep_chips = chip_geometry(reader)?;
        let width_limit = reader.u16()?;
        Ok(Self { mode, commitment, allowed_chips, required_mask, prep_chips, width_limit })
    }
}

pub fn mode_pin(table_digest: &Digest, mode_vk: &PqModeVk) -> Result<Digest, VerifyError> {
    let mut h = blake3::Hasher::new_derive_key(MODE_CONTEXT);
    h.update(table_digest);
    h.update(&[mode_vk.mode as u8]);
    h.update(&mode_vk.encode()?);
    Ok(*h.finalize().as_bytes())
}

pub fn derive_pq_seal_key(
    protocol_id: &Digest,
    scheme_tag: u32,
    pins: &[Digest; PqSealMode::COUNT],
) -> PqSealKey {
    let mut h = blake3::Hasher::new_derive_key(KEY_CONTEXT);
    h.update(protocol_id);
    h.update(&scheme_tag.to_le_bytes());
    for pin in pins {
        h.update(pin);
    }
    PqSealKey::from_bytes(*h.finalize().as_bytes())
}

fn chip_count(reader: &mut Reader<'_>) -> Result<usize, VerifyError> {
    let count = usize::from(reader.u8()?);
    (count <= MAX_CHIPS).then_some(count).ok_or(VerifyError::Shape)
}

fn chip_geometry(reader: &mut Reader<'_>) -> Result<Vec<(u8, u8)>, VerifyError> {
    let count = chip_count(reader)?;
    reader.items(count, 2, |r| Ok((r.u8()?, r.u8()?)))
}

pub fn encode_statement_bytes(st: &PqStatement) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + 4 + 4 + 32 + 4 + 32);
    out.extend_from_slice(&st.version.to_le_bytes());
    out.extend_from_slice(&st.scheme_tag.to_le_bytes());
    out.extend_from_slice(&st.sig_count.to_le_bytes());
    out.extend_from_slice(&st.batch_commitment);
    out.extend_from_slice(&st.common_msg_flag.to_le_bytes());
    out.extend_from_slice(&st.common_msg_digest);
    out
}

pub fn decode_statement_bytes(reader: &mut Reader<'_>) -> Result<PqStatement, VerifyError> {
    let version = reader.u32()?;
    let scheme_tag = reader.u32()?;
    let sig_count = reader.u32()?;
    let batch_commitment = reader.digest()?;
    let common_msg_flag = reader.u32()?;
    let common_msg_digest = reader.digest()?;
    if version != PQ_PROTOCOL_VERSION
        || scheme_tag >= KoalaBear::ORDER
        || sig_count == 0
        || sig_count >= KoalaBear::ORDER
        || common_msg_flag > 1
        || (common_msg_flag == 0 && common_msg_digest != [0u8; 32])
    {
        return Err(VerifyError::Encoding);
    }
    Ok(PqStatement {
        version,
        scheme_tag,
        sig_count,
        batch_commitment,
        common_msg_flag,
        common_msg_digest,
    })
}

fn statement_to_verifier_fields(
    st: &PqStatement,
) -> Result<[KoalaBear; PQ_PUBLIC_LEN], VerifyError> {
    let mut out = [KoalaBear::ZERO; PQ_PUBLIC_LEN];
    out[PV_VERSION] = KoalaBear::from_canonical(st.version).ok_or(VerifyError::Encoding)?;
    out[PV_SCHEME_TAG] = KoalaBear::from_canonical(st.scheme_tag).ok_or(VerifyError::Encoding)?;
    out[PV_SIG_COUNT] = KoalaBear::from_canonical(st.sig_count).ok_or(VerifyError::Encoding)?;
    for (i, limb) in bytes32_to_limbs(&st.batch_commitment).into_iter().enumerate() {
        out[PV_BATCH_COMMITMENT + i] =
            KoalaBear::from_canonical(u32::from(limb)).ok_or(VerifyError::Encoding)?;
    }
    out[PV_COMMON_MSG_FLAG] =
        KoalaBear::from_canonical(st.common_msg_flag).ok_or(VerifyError::Encoding)?;
    for (i, limb) in bytes32_to_limbs(&st.common_msg_digest).into_iter().enumerate() {
        out[PV_COMMON_MSG_DIGEST + i] =
            KoalaBear::from_canonical(u32::from(limb)).ok_or(VerifyError::Encoding)?;
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PqVerifyError {
    Wire(VerifyError),
    SizeExceeded { actual: usize, limit: usize },
    SealKeyMismatch,
}

impl From<VerifyError> for PqVerifyError {
    fn from(err: VerifyError) -> Self {
        Self::Wire(err)
    }
}

impl core::fmt::Display for PqVerifyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Wire(err) => write!(f, "wire/proof verification error: {err:?}"),
            Self::SizeExceeded { actual, limit } => {
                write!(f, "PQ_SEAL size {actual} bytes exceeds hard limit {limit} bytes")
            }
            Self::SealKeyMismatch => write!(f, "PQ_SEAL does not match expected PqSealKey"),
        }
    }
}

impl std::error::Error for PqVerifyError {}

/// Authenticate a bare `< 300 KB` PQ Seal proof against a trusted `VerifierCatalog` and `PqSealKey`.
pub fn verify_pq_seal(
    catalog: &VerifierCatalog,
    expected_key: &PqSealKey,
    bare: &[u8],
) -> Result<(PqSealMode, PqStatement), PqVerifyError> {
    if bare.len() > MAX_PQ_SEAL_BYTES {
        return Err(PqVerifyError::SizeExceeded { actual: bare.len(), limit: MAX_PQ_SEAL_BYTES });
    }
    let mut reader = Reader::new(bare);
    if reader.take(MAGIC.len())? != MAGIC || reader.u16()? != WIRE_VERSION {
        return Err(VerifyError::Encoding.into());
    }
    let mode = PqSealMode::decode(reader.u8()?)?;
    let mode_vk = PqModeVk::decode(&mut reader, mode)?;
    let mut pins = [[0u8; 32]; PqSealMode::COUNT];
    pins[mode.index()] = mode_pin(&catalog.table_digest, &mode_vk)?;
    for idx in 0..PqSealMode::COUNT {
        if idx != mode.index() {
            pins[idx] = reader.digest()?;
        }
    }

    let statement = decode_statement_bytes(&mut reader)?;
    if derive_pq_seal_key(&catalog.protocol_id, statement.scheme_tag, &pins) != *expected_key {
        return Err(PqVerifyError::SealKeyMismatch);
    }

    let main_commit = reader.digest()?;
    let allowed = &mode_vk.allowed_chips;
    if allowed.windows(2).any(|pair| pair[0] >= pair[1])
        || allowed.iter().any(|&id| usize::from(id) >= catalog.chips.len())
    {
        return Err(VerifyError::Shape.into());
    }
    let seal_chips: Vec<Chip<'_>> = catalog.chips.iter().map(VerifierChip::as_seal_chip).collect();
    let authorize = |id: u8, mask: &mut u64| -> Result<&Chip<'_>, VerifyError> {
        let rank = allowed.binary_search(&id).map_err(|_| VerifyError::Shape)?;
        let bit = 1u64 << rank;
        if *mask & bit != 0 {
            return Err(VerifyError::Shape);
        }
        *mask |= bit;
        Ok(&seal_chips[usize::from(id)])
    };

    let mut mask = 0u64;
    let preprocessing = mode_vk
        .prep_chips
        .into_iter()
        .map(|(id, log_height)| Ok(PreparedChip { chip: authorize(id, &mut mask)?, log_height }))
        .collect::<Result<Vec<_>, VerifyError>>()?;

    mask = 0;
    let active = chip_geometry(&mut reader)?
        .into_iter()
        .map(|(id, log_height)| Ok(ActiveChip { chip: authorize(id, &mut mask)?, log_height }))
        .collect::<Result<Vec<_>, VerifyError>>()?;
    if mask & mode_vk.required_mask != mode_vk.required_mask {
        return Err(VerifyError::Shape.into());
    }

    let mut tape = Challenger::default();
    tape.observe_base(KoalaBear::from_canonical(VK_TAG).unwrap());
    tape.observe_base(KoalaBear::from_canonical(VK_OBSERVE_VERSION).unwrap());
    tape.observe_bytes(&mode_vk.commitment);
    tape.observe_base(KoalaBear::ZERO);

    let statement_fields = statement_to_verifier_fields(&statement)?;
    for value in statement_fields {
        tape.observe_base(value);
    }

    let algebra = verify_algebra(
        &active,
        &preprocessing,
        &statement_fields,
        &main_commit,
        &mut reader,
        &mut tape,
    )?;

    let batches = [algebra.preprocessing.as_slice(), algebra.main.as_slice()];
    let widths = batches.map(|batch| {
        whir_verify::place_columns(
            batch.iter().map(|(height, coefficients)| (coefficients.len(), 1 << height)),
            whir_verify::STACK_LOG_HEIGHT,
            whir_verify::COLUMN_ALIGNMENT,
            |_| {},
        )
        .map_err(|_| VerifyError::Shape)
    });
    let [prep_width, main_width] = [widths[0]?, widths[1]?];
    if prep_width + main_width > usize::from(mode_vk.width_limit) {
        return Err(VerifyError::Shape.into());
    }
    let geometry = whir_verify::OpeningGeometry::new([prep_width, main_width])?;
    whir_verify::verify_stacked_functional(
        &FunctionalClaims {
            commitments: [mode_vk.commitment, main_commit],
            batches,
            point: &algebra.point,
            target: algebra.target,
        },
        geometry,
        &mut reader,
        &mut tape,
    )?;
    reader.finish()?;
    Ok((mode, statement))
}
