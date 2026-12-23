use alloc::vec::Vec;
#[cfg(any(feature = "catalog", test))]
use protocol::pins::VK_TAG;
use protocol::sha256::Sha256;
#[cfg(any(feature = "catalog", test))]
use whir_verify::{Challenger, FunctionalClaims, KoalaBear};
use whir_verify::{Digest, Reader, VerifyError};

use crate::SealKey;
#[cfg(any(feature = "catalog", test))]
use crate::{
    algebra::{verify_algebra, ActiveChip, PreparedChip},
    program::Chip,
    StatementSlots,
};

const MAGIC: &[u8; 8] = b"DT_SEAL\0";
const VERSION: u16 = 2;
pub const MAX_SEAL_BYTES: usize = 300_000;
pub(crate) const MAX_CHIPS: usize = 64;
#[cfg(any(feature = "catalog", test))]
const STATEMENT_VERSION: u16 = 1;
const STATEMENT_BYTES: usize = 68;
#[cfg(any(feature = "catalog", test))]
const VK_OBSERVE_VERSION: u32 = 1;
const MODE_CONTEXT: &str = "zkdtvm/seal-mode-pin";
const APP_CONTEXT: &str = "zkdtvm/seal-app-id";
pub const ROOT_CONTEXT: &str = "zkDTVM proof-hash root-statement";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum OutputHash {
    #[default]
    Sha256 = 0,
    Blake3 = 1,
}

impl OutputHash {
    pub const fn tag(self) -> u8 {
        self as u8
    }

    fn decode(tag: u8) -> Result<Self, VerifyError> {
        match tag {
            0 => Ok(Self::Sha256),
            1 => Ok(Self::Blake3),
            _ => Err(VerifyError::Encoding),
        }
    }

    pub fn digest(self, bytes: &[u8]) -> Digest {
        match self {
            Self::Sha256 => Sha256::digest(bytes),
            Self::Blake3 => *blake3::hash(bytes).as_bytes(),
        }
    }

    pub fn hasher(self) -> PublicOutputHasher {
        match self {
            Self::Sha256 => PublicOutputHasher::Sha256(Sha256::new()),
            Self::Blake3 => PublicOutputHasher::Blake3(blake3::Hasher::new()),
        }
    }
}

/// Incremental hashing for callers that stream public output.
// Keep both streaming states inline so hashing public bytes needs no allocation.
pub enum PublicOutputHasher {
    Sha256(Sha256),
    Blake3(blake3::Hasher),
}

impl PublicOutputHasher {
    pub fn update(&mut self, bytes: &[u8]) {
        match self {
            Self::Sha256(hash) => hash.update(bytes),
            Self::Blake3(hash) => {
                hash.update(bytes);
            }
        }
    }

    pub fn finish(self) -> Digest {
        match self {
            Self::Sha256(hash) => hash.finalize(),
            Self::Blake3(hash) => *hash.finalize().as_bytes(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SealMode {
    Direct = 0,
    Single = 1,
    Pair = 2,
    Multi = 3,
}

impl SealMode {
    pub const COUNT: usize = 4;
    pub const ALL: [Self; Self::COUNT] = [Self::Direct, Self::Single, Self::Pair, Self::Multi];

    pub fn decode(tag: u8) -> Result<Self, VerifyError> {
        match tag {
            0 => Ok(Self::Direct),
            1 => Ok(Self::Single),
            2 => Ok(Self::Pair),
            3 => Ok(Self::Multi),
            _ => Err(VerifyError::Encoding),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Single => "single",
            Self::Pair => "pair",
            Self::Multi => "multi",
        }
    }

    pub const fn index(self) -> usize {
        match self {
            Self::Direct => 0,
            Self::Single => 1,
            Self::Pair => 2,
            Self::Multi => 3,
        }
    }

    pub const fn tag(self) -> u8 {
        self.index() as u8
    }

    pub const fn frontier_capacity(self) -> Option<usize> {
        match self {
            Self::Direct => None,
            Self::Single => Some(1),
            Self::Pair => Some(2),
            Self::Multi => Some(4),
        }
    }
}

#[derive(Clone)]
pub struct SealModeVk {
    pub mode: SealMode,
    pub commitment: Digest,
    pub allowed_chips: Vec<u8>,
    pub required_mask: u64,
    pub prep_chips: Vec<(u8, u8)>,
    pub width_limit: u16,
}

impl SealModeVk {
    pub fn encoded_len(&self) -> usize {
        32 + 1 + self.allowed_chips.len() + 8 + 1 + 2 * self.prep_chips.len() + 2
    }

    pub fn encode(&self) -> Result<Vec<u8>, VerifyError> {
        if self.allowed_chips.len() > MAX_CHIPS || self.prep_chips.len() > MAX_CHIPS {
            return Err(VerifyError::Shape);
        }
        let mut bytes = Vec::new();
        bytes.extend(self.commitment);
        bytes.push(self.allowed_chips.len() as u8);
        bytes.extend_from_slice(&self.allowed_chips);
        bytes.extend(self.required_mask.to_le_bytes());
        bytes.push(self.prep_chips.len() as u8);
        for &(id, height) in &self.prep_chips {
            bytes.extend([id, height]);
        }
        bytes.extend(self.width_limit.to_le_bytes());
        Ok(bytes)
    }

    fn decode(reader: &mut Reader<'_>, mode: SealMode) -> Result<Self, VerifyError> {
        Ok(Self {
            mode,
            commitment: reader.digest()?,
            allowed_chips: {
                let count = chip_count(reader)?;
                reader.take(count)?.to_vec()
            },
            required_mask: u64::from_le_bytes(reader.take(8)?.try_into().unwrap()),
            prep_chips: chip_geometry(reader)?,
            width_limit: reader.u16()?,
        })
    }
}

#[cfg(any(feature = "catalog", test))]
pub(crate) struct SealCatalog<'a> {
    pub protocol_id: Digest,
    pub table_digest: Digest,
    pub chips: &'a [crate::catalog::BakedChip],
}

/// Fields authenticated by successful Seal verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedSeal {
    pub mode: SealMode,
    pub elf_sha256: Digest,
    pub output_digest: Digest,
    pub output_hash: OutputHash,
    pub statement_application: Digest,
    pub exit_code: u32,
}

pub struct SealStatement {
    pub output_digest: Digest,
    pub application: Digest,
    pub exit_code: u32,
    pub output_hash: OutputHash,
}

pub fn header_bytes(vk: &SealModeVk, active_count: usize) -> usize {
    MAGIC.len()
        + 2
        + 2
        + 32
        + vk.encoded_len()
        + 3 * 32
        + STATEMENT_BYTES
        + 32
        + 1
        + 2 * active_count
}

/// Encode the public authority and active inventory preceding the terminal algebra.
pub fn encode_header(
    vk: &SealModeVk,
    pins: &[Digest; SealMode::COUNT],
    elf_sha256: &Digest,
    statement: &SealStatement,
    main: &Digest,
    active: &[(u8, u8)],
) -> Result<Vec<u8>, VerifyError> {
    if active.len() > MAX_CHIPS {
        return Err(VerifyError::Shape);
    }
    let mut bytes = Vec::with_capacity(header_bytes(vk, active.len()));
    bytes.extend(MAGIC);
    bytes.extend(VERSION.to_le_bytes());
    bytes.push(vk.mode.tag());
    bytes.push(statement.output_hash.tag());
    bytes.extend(elf_sha256);
    bytes.extend(vk.encode()?);
    for (index, pin) in pins.iter().enumerate() {
        if index != vk.mode.index() {
            bytes.extend(pin);
        }
    }
    bytes.extend(statement.output_digest);
    bytes.extend(statement.application);
    bytes.extend(statement.exit_code.to_le_bytes());
    bytes.extend(main);
    bytes.push(active.len() as u8);
    for &(id, height) in active {
        bytes.extend([id, height]);
    }
    Ok(bytes)
}

fn chip_count(reader: &mut Reader<'_>) -> Result<usize, VerifyError> {
    let count = usize::from(reader.u8()?);
    (count <= MAX_CHIPS).then_some(count).ok_or(VerifyError::Shape)
}

fn chip_geometry(reader: &mut Reader<'_>) -> Result<Vec<(u8, u8)>, VerifyError> {
    let count = chip_count(reader)?;
    reader.items(count, 2, |reader| Ok((reader.u8()?, reader.u8()?)))
}

pub fn mode_pin(table_digest: &Digest, mode: &SealModeVk) -> Result<Digest, VerifyError> {
    let mut h = blake3::Hasher::new_derive_key(MODE_CONTEXT);
    h.update(table_digest);
    h.update(&[mode.mode.tag()]);
    h.update(&mode.encode()?);
    Ok(*h.finalize().as_bytes())
}

pub fn derive_seal_key(
    protocol_id: &Digest,
    elf_sha256: &Digest,
    output_hash: OutputHash,
    application: &Digest,
    pins: &[Digest; 4],
) -> SealKey {
    let mut h = blake3::Hasher::new_derive_key(APP_CONTEXT);
    h.update(protocol_id);
    h.update(elf_sha256);
    h.update(&[output_hash.tag()]);
    h.update(application);
    for pin in pins {
        h.update(pin);
    }
    SealKey::from_bytes(*h.finalize().as_bytes())
}

#[cfg(any(feature = "catalog", test))]
fn fields(seal: &VerifiedSeal, protocol_id: &Digest) -> [KoalaBear; StatementSlots::WIDTH] {
    type Slots = StatementSlots<u8>;
    let mut statement = [KoalaBear::ZERO; Slots::WIDTH];
    let field = |word: u16| KoalaBear::from_canonical(u32::from(word)).unwrap();
    statement[Slots::OUTPUT..Slots::APPLICATION]
        .copy_from_slice(&crate::digest_limbs(&seal.output_digest).map(field));
    statement[Slots::APPLICATION..Slots::FOLD_KEY]
        .copy_from_slice(&crate::digest_limbs(&seal.statement_application).map(field));
    let metadata = [STATEMENT_VERSION, 3, 1, seal.exit_code as u16, (seal.exit_code >> 16) as u16];
    statement[Slots::VERSION..Slots::DIGEST].copy_from_slice(&metadata.map(field));
    let mut h = blake3::Hasher::new_derive_key(ROOT_CONTEXT);
    for word in [0x5356u16, STATEMENT_VERSION, 3, Slots::WIDTH as u16] {
        h.update(&word.to_le_bytes());
    }
    h.update(protocol_id);
    h.update(&seal.output_digest);
    h.update(&seal.statement_application);
    for word in metadata {
        h.update(&word.to_le_bytes());
    }
    statement[Slots::DIGEST..]
        .copy_from_slice(&crate::digest_limbs(h.finalize().as_bytes()).map(field));
    statement
}

fn seal_reader(bare: &[u8]) -> Result<(Reader<'_>, SealMode, OutputHash), VerifyError> {
    if !(44..=MAX_SEAL_BYTES).contains(&bare.len()) {
        return Err(VerifyError::Encoding);
    }
    let mut reader = Reader::new(bare);
    if reader.take(MAGIC.len())? != MAGIC || reader.u16()? != VERSION {
        return Err(VerifyError::Encoding);
    }
    let mode = SealMode::decode(reader.u8()?)?;
    let output_hash = OutputHash::decode(reader.u8()?)?;
    Ok((reader, mode, output_hash))
}

pub fn admit_seal_payload(bare: &[u8]) -> Result<(), VerifyError> {
    seal_reader(bare).map(|_| ())
}

fn read_statement(
    reader: &mut Reader<'_>,
    mode: SealMode,
    output_hash: OutputHash,
    elf_sha256: Digest,
) -> Result<VerifiedSeal, VerifyError> {
    let statement = reader.take(STATEMENT_BYTES)?;
    Ok(VerifiedSeal {
        mode,
        elf_sha256,
        output_hash,
        output_digest: statement[..32].try_into().unwrap(),
        statement_application: statement[32..64].try_into().unwrap(),
        exit_code: u32::from_le_bytes(statement[64..].try_into().unwrap()),
    })
}

pub(crate) fn receipt_statement(bare: &[u8]) -> Result<VerifiedSeal, VerifyError> {
    let (mut reader, mode, output_hash) = seal_reader(bare)?;
    let elf_sha256 = reader.digest()?;
    SealModeVk::decode(&mut reader, mode)?;
    reader.take(3 * 32)?;
    read_statement(&mut reader, mode, output_hash, elf_sha256)
}

/// Authenticate a bounded bare Seal against a trusted application identifier and AIR catalog.
#[cfg(any(feature = "catalog", test))]
pub(crate) fn verify_seal(
    catalog: &SealCatalog<'_>,
    expected: &SealKey,
    bare: &[u8],
    public_bytes: Option<&[u8]>,
) -> Result<VerifiedSeal, crate::VerifyError> {
    let (mut reader, mode, output_hash) = seal_reader(bare)?;
    let elf_sha256 = reader.digest()?;
    let mode_vk = SealModeVk::decode(&mut reader, mode)?;
    let mut pins = [[0; 32]; 4];
    for (i, pin) in pins.iter_mut().enumerate() {
        *pin = if i == mode.index() {
            mode_pin(&catalog.table_digest, &mode_vk)?
        } else {
            reader.digest()?
        };
    }
    let seal = read_statement(&mut reader, mode, output_hash, elf_sha256)?;
    if seal.exit_code != 0 {
        return Err(crate::VerifyError::NonZeroExitCode(seal.exit_code));
    }
    if derive_seal_key(
        &catalog.protocol_id,
        &seal.elf_sha256,
        output_hash,
        &seal.statement_application,
        &pins,
    ) != *expected
    {
        return Err(crate::VerifyError::SealKeyMismatch);
    }
    if public_bytes.is_some_and(|bytes| output_hash.digest(bytes) != seal.output_digest) {
        return Err(crate::VerifyError::PublicOutputMismatch);
    }
    let main_commit = reader.digest()?;
    let allowed = &mode_vk.allowed_chips;
    if allowed.windows(2).any(|pair| pair[0] >= pair[1])
        || allowed.iter().any(|&id| usize::from(id) >= catalog.chips.len())
    {
        return Err(VerifyError::Shape.into());
    }
    let authorize = |id: u8, mask: &mut u64| -> Result<Chip<'_>, VerifyError> {
        let rank = allowed.binary_search(&id).map_err(|_| VerifyError::Shape)?;
        let bit = 1u64 << rank;
        if *mask & bit != 0 {
            return Err(VerifyError::Shape);
        }
        *mask |= bit;
        Ok(catalog.chips[usize::from(id)].chip())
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
    let statement = fields(&seal, &catalog.protocol_id);
    for value in statement {
        tape.observe_base(value);
    }
    let algebra =
        verify_algebra(&active, &preprocessing, &statement, &main_commit, &mut reader, &mut tape)?;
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
    Ok(seal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifier_rejects_nonzero_guest_exit() {
        let zero = [0; 32];
        let catalog = SealCatalog { protocol_id: zero, table_digest: zero, chips: &[] };
        let vk = SealModeVk {
            mode: SealMode::Direct,
            commitment: zero,
            allowed_chips: Vec::new(),
            required_mask: 0,
            prep_chips: Vec::new(),
            width_limit: 1,
        };
        let statement = SealStatement {
            output_digest: zero,
            application: zero,
            exit_code: 1,
            output_hash: OutputHash::Sha256,
        };
        let header =
            encode_header(&vk, &[zero; SealMode::COUNT], &zero, &statement, &zero, &[]).unwrap();
        assert_eq!(
            verify_seal(&catalog, &SealKey::from_bytes(zero), &header, None),
            Err(crate::VerifyError::NonZeroExitCode(1)),
        );
    }
}
