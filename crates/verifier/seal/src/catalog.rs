#[cfg(feature = "bake")]
use alloc::collections::BTreeMap;
use alloc::{string::String, sync::Arc, vec::Vec};
#[cfg(feature = "bake")]
use whir_verify::KoalaBear;
use whir_verify::{Digest, Ext5, Reader, VerifyError};

use crate::program::{Chip, Known, Lookup, Node, Operation, Source};
#[cfg(feature = "catalog")]
use crate::{
    seal::{verify_seal, SealCatalog},
    SealKey, SealReceiptRef, VerifiedSeal,
};

const MAGIC: &[u8; 8] = b"DT_AIR\0\0";
const VERSION: u16 = 2;
const CATALOG_CONTEXT: &str = "zkdtvm/seal-catalog";
const MAX_PUBLIC_WIDTH: u8 = 101;

#[cfg(all(test, feature = "catalog"))]
#[test]
fn static_catalog_decodes() {
    let catalog = BakedCatalog::decode_compressed(crate::STATIC_SEAL_TABLE).unwrap();
    assert_ne!(catalog.protocol_id, [0; 32]);
    assert_ne!(catalog.table_digest, [0; 32]);
    assert!(!catalog.chips.is_empty());
}

#[derive(Clone, PartialEq, Eq)]
pub struct BakedChip {
    pub name: String,
    pub stable_id: u32,
    pub prep_width: u16,
    pub main_width: u16,
    pub public_width: u8,
    pub beta_power_count: u8,
    pub joint_degree: u8,
    pub nodes: Arc<[Node]>,
    pub gates: Arc<[u16]>,
    pub lookups: Arc<[Lookup]>,
}

impl BakedChip {
    pub fn chip(&self) -> Chip<'_> {
        Chip {
            name: &self.name,
            stable_id: self.stable_id,
            prep_width: self.prep_width,
            main_width: self.main_width,
            joint_degree: self.joint_degree,
            nodes: &self.nodes,
            gates: &self.gates,
            lookups: &self.lookups,
        }
    }

    #[cfg(feature = "bake")]
    fn encode_body(&self) -> Result<Vec<u8>, VerifyError> {
        if self.public_width > MAX_PUBLIC_WIDTH || self.nodes.len() > usize::from(u16::MAX) {
            return Err(VerifyError::Shape);
        }
        let mut bytes = Vec::new();
        bytes.extend(self.prep_width.to_le_bytes());
        bytes.extend(self.main_width.to_le_bytes());
        bytes.push(self.public_width);
        bytes.push(self.beta_power_count);
        bytes.push(self.joint_degree);
        bytes.extend((self.nodes.len() as u16).to_le_bytes());
        let mut tags = Vec::with_capacity(self.nodes.len());
        let mut arguments = Vec::new();
        let mut columns = Vec::new();
        let mut previous_main = 0;
        for (i, node) in self.nodes.iter().enumerate() {
            let tag = match node.operation {
                Operation::Source(Source::Main(column)) => {
                    write_delta(&mut columns, &mut previous_main, column);
                    1
                }
                operation => encode_operation(&mut arguments, i as u16, operation)?,
            };
            tags.push(tag);
        }
        bytes.extend(tags);
        bytes.extend((arguments.len() as u32).to_le_bytes());
        bytes.extend(arguments);
        bytes.extend((columns.len() as u32).to_le_bytes());
        bytes.extend(columns);

        let gates = u16::try_from(self.gates.len()).map_err(|_| VerifyError::Shape)?;
        bytes.extend(gates.to_le_bytes());
        let mut previous = 0;
        for &gate in self.gates.iter() {
            write_delta(&mut bytes, &mut previous, gate);
        }
        let lookups = u16::try_from(self.lookups.len()).map_err(|_| VerifyError::Shape)?;
        bytes.extend(lookups.to_le_bytes());
        for chunk in self.lookups.chunks(8) {
            let sends = chunk
                .iter()
                .enumerate()
                .fold(0u8, |mask, (i, lookup)| mask | (u8::from(lookup.send) << i));
            bytes.push(sends);
        }
        let (mut denominator, mut multiplicity) = (0, 0);
        for lookup in self.lookups.iter() {
            write_delta(&mut bytes, &mut denominator, lookup.denominator);
            write_delta(&mut bytes, &mut multiplicity, lookup.multiplicity);
        }
        Ok(bytes)
    }

    fn decode_body(reader: &mut Reader<'_>) -> Result<Self, VerifyError> {
        let prep_width = reader.u16()?;
        let main_width = reader.u16()?;
        let public_width = reader.u8()?;
        if public_width > MAX_PUBLIC_WIDTH {
            return Err(VerifyError::Shape);
        }
        let beta_power_count = reader.u8()?;
        let joint_degree = reader.u8()?;
        let count = usize::from(reader.u16()?);
        let tags = reader.take(count)?;
        let argument_bytes = reader.u32()? as usize;
        let mut arguments = Reader::new(reader.take(argument_bytes)?);
        let column_bytes = reader.u32()? as usize;
        let mut columns = Reader::new(reader.take(column_bytes)?);
        let mut previous_main = 0;
        let mut nodes = Vec::with_capacity(count);
        for (i, &tag) in tags.iter().enumerate() {
            let operation = if tag == 1 {
                Operation::Source(Source::Main(read_delta(&mut columns, &mut previous_main)?))
            } else {
                decode_operation(&mut arguments, i as u16, tag)?
            };
            match operation {
                Operation::Source(Source::Prep(col)) if col >= prep_width => {
                    return Err(VerifyError::Shape)
                }
                Operation::Source(Source::Main(col)) if col >= main_width => {
                    return Err(VerifyError::Shape)
                }
                Operation::Known(Known::Public(col)) if col >= public_width => {
                    return Err(VerifyError::Shape)
                }
                Operation::Known(Known::BetaPower(p)) if p >= u16::from(beta_power_count) => {
                    return Err(VerifyError::Shape);
                }
                _ => (),
            }
            nodes.push(node_info(operation, &nodes)?);
        }
        arguments.finish()?;
        columns.finish()?;
        let gate_count = usize::from(reader.u16()?);
        let mut previous = 0;
        let gates =
            reader.items(gate_count, 1, |reader| read_index(reader, &mut previous, count))?;
        let lookup_count = usize::from(reader.u16()?);
        let sends = reader.take(lookup_count.div_ceil(8))?;
        let (mut denominator, mut multiplicity) = (0, 0);
        let mut slot = 0;
        let lookups = reader.items(lookup_count, 2, |reader| {
            let send = sends[slot / 8] & (1 << (slot % 8)) != 0;
            slot += 1;
            Ok(Lookup {
                denominator: read_index(reader, &mut denominator, count)?,
                multiplicity: read_index(reader, &mut multiplicity, count)?,
                send,
            })
        })?;
        Ok(Self {
            name: String::new(),
            stable_id: 0,
            prep_width,
            main_width,
            public_width,
            beta_power_count,
            joint_degree,
            nodes: nodes.into(),
            gates: gates.into(),
            lookups: lookups.into(),
        })
    }
}

fn node_info(operation: Operation, previous: &[Node]) -> Result<Node, VerifyError> {
    let info = |id: u16| previous.get(usize::from(id)).ok_or(VerifyError::Shape);
    let add = |a: u8, b: u8| a.checked_add(b).ok_or(VerifyError::Shape);
    let (row_degree, witness_degree, multiplication_depth) = match operation {
        Operation::Source(_) => (1, 1, 0),
        Operation::Known(Known::First | Known::Last | Known::Index) => (1, 0, 0),
        Operation::Neg(a) => {
            let a = info(a)?;
            (a.row_degree, a.witness_degree, a.multiplication_depth)
        }
        Operation::Add(a, b) | Operation::Sub(a, b) => {
            let (a, b) = (info(a)?, info(b)?);
            (
                a.row_degree.max(b.row_degree),
                a.witness_degree.max(b.witness_degree),
                a.multiplication_depth.max(b.multiplication_depth),
            )
        }
        Operation::Mul(a, b) => {
            let (a, b) = (info(a)?, info(b)?);
            (
                add(a.row_degree, b.row_degree)?,
                add(a.witness_degree, b.witness_degree)?,
                add(
                    a.multiplication_depth.max(b.multiplication_depth),
                    u8::from(a.witness_degree != 0 && b.witness_degree != 0),
                )?,
            )
        }
        _ => (0, 0, 0),
    };
    Ok(Node { operation, row_degree, witness_degree, multiplication_depth })
}

#[cfg(feature = "bake")]
fn write_uleb128(bytes: &mut Vec<u8>, mut value: u16) {
    loop {
        let mut byte = (value & 0x7f) as u8;
        value >>= 7;
        if value != 0 {
            byte |= 0x80;
        }
        bytes.push(byte);
        if value == 0 {
            break;
        }
    }
}

fn read_uleb128(reader: &mut Reader<'_>) -> Result<u16, VerifyError> {
    let mut value = 0u16;
    let mut shift = 0u32;
    loop {
        let byte = reader.u8()?;
        let low = u16::from(byte & 0x7f);
        if shift >= 16 || (shift == 14 && low > 3) {
            return Err(VerifyError::Encoding);
        }
        value |= low << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
        shift += 7;
    }
}

fn read_index(
    reader: &mut Reader<'_>,
    previous: &mut u16,
    count: usize,
) -> Result<u16, VerifyError> {
    let index = read_delta(reader, previous)?;
    if usize::from(index) >= count {
        return Err(VerifyError::Shape);
    }
    Ok(index)
}

#[cfg(feature = "bake")]
fn write_delta(bytes: &mut Vec<u8>, previous: &mut u16, value: u16) {
    let delta = value.wrapping_sub(*previous) as i16;
    *previous = value;
    write_uleb128(bytes, ((delta << 1) ^ (delta >> 15)) as u16);
}

fn read_delta(reader: &mut Reader<'_>, previous: &mut u16) -> Result<u16, VerifyError> {
    let zigzag = read_uleb128(reader)?;
    let delta = (zigzag >> 1) as i16 ^ -((zigzag & 1) as i16);
    *previous = previous.wrapping_add_signed(delta);
    Ok(*previous)
}

#[cfg(feature = "bake")]
fn write_relative(bytes: &mut Vec<u8>, current: u16, operand: u16) -> Result<(), VerifyError> {
    let delta = current.checked_sub(operand).filter(|&d| d > 0).ok_or(VerifyError::Shape)?;
    write_uleb128(bytes, delta);
    Ok(())
}

fn read_relative(reader: &mut Reader<'_>, current: u16) -> Result<u16, VerifyError> {
    let delta = read_uleb128(reader)?;
    if delta == 0 {
        return Err(VerifyError::Shape);
    }
    current.checked_sub(delta).ok_or(VerifyError::Shape)
}

#[cfg(feature = "bake")]
fn encode_operation(
    bytes: &mut Vec<u8>,
    current: u16,
    operation: Operation,
) -> Result<u8, VerifyError> {
    Ok(match operation {
        Operation::Source(Source::Prep(i)) => {
            write_uleb128(bytes, i);
            0
        }
        Operation::Source(Source::Main(_)) => return Err(VerifyError::Shape),
        Operation::Known(known) => match known {
            Known::Public(i) => {
                bytes.push(i);
                2
            }
            Known::Alpha => 3,
            Known::BetaPower(i) => {
                write_uleb128(bytes, i);
                4
            }
            Known::First => 5,
            Known::Last => 6,
            Known::Index => 7,
        },
        Operation::Constant(value) => {
            let base = value.0[1..].iter().all(|&coefficient| coefficient == KoalaBear::ZERO);
            for coefficient in &value.0[..if base { 1 } else { 5 }] {
                bytes.extend(coefficient.canonical().to_le_bytes());
            }
            if base {
                9
            } else {
                8
            }
        }
        Operation::Add(a, b) | Operation::Sub(a, b) | Operation::Mul(a, b) => {
            write_relative(bytes, current, a)?;
            write_relative(bytes, current, b)?;
            match operation {
                Operation::Add(_, _) => 10,
                Operation::Sub(_, _) => 11,
                _ => 12,
            }
        }
        Operation::Neg(a) => {
            write_relative(bytes, current, a)?;
            13
        }
    })
}

fn decode_operation(
    reader: &mut Reader<'_>,
    current: u16,
    tag: u8,
) -> Result<Operation, VerifyError> {
    Ok(match tag {
        0 => Operation::Source(Source::Prep(read_uleb128(reader)?)),
        2 => Operation::Known(Known::Public(reader.u8()?)),
        3 => Operation::Known(Known::Alpha),
        4 => Operation::Known(Known::BetaPower(read_uleb128(reader)?)),
        5 => Operation::Known(Known::First),
        6 => Operation::Known(Known::Last),
        7 => Operation::Known(Known::Index),
        8 => Operation::Constant(reader.extension()?),
        9 => Operation::Constant(Ext5::from_base(reader.base()?)),
        10 => Operation::Add(read_relative(reader, current)?, read_relative(reader, current)?),
        11 => Operation::Sub(read_relative(reader, current)?, read_relative(reader, current)?),
        12 => Operation::Mul(read_relative(reader, current)?, read_relative(reader, current)?),
        13 => Operation::Neg(read_relative(reader, current)?),
        _ => return Err(VerifyError::Encoding),
    })
}

#[cfg(feature = "bake")]
fn chip_family(chip: &BakedChip) -> (u8, &str) {
    let name = chip.name.as_str();
    let family = if name.contains("Blake3") || name.contains("MerklePath") {
        0
    } else if name.contains("Whir") || name.contains("CoreTerminal") {
        1
    } else if name.contains("Arithmetic") || name.contains("Circuit") {
        2
    } else {
        3
    };
    (family, name)
}

pub struct BakedCatalog {
    pub protocol_id: Digest,
    pub table_digest: Digest,
    chips: Vec<BakedChip>,
}

/// Maximum uncompressed byte size of a baked Seal AIR catalog.
pub const MAX_CATALOG_BYTES: usize = 4 << 20;

impl BakedCatalog {
    /// Resolve an exact compiled program in the protocol catalog.
    pub fn program_id(&self, chip: &BakedChip) -> Result<u8, VerifyError> {
        let mut matches = self.chips.iter().enumerate().filter(|(_, candidate)| *candidate == chip);
        let (index, _) = matches.next().ok_or(VerifyError::Shape)?;
        if matches.next().is_some() {
            return Err(VerifyError::Shape);
        }
        u8::try_from(index).map_err(|_| VerifyError::Shape)
    }

    #[cfg(feature = "compression")]
    pub fn decode_compressed(bytes: &[u8]) -> Result<Self, VerifyError> {
        let raw = miniz_oxide::inflate::decompress_to_vec_with_limit(bytes, MAX_CATALOG_BYTES)
            .map_err(|_| VerifyError::Encoding)?;
        Self::decode(&raw)
    }

    #[cfg(feature = "bake")]
    pub fn encode(protocol_id: &Digest, chips: &[BakedChip]) -> Result<Vec<u8>, VerifyError> {
        if chips.len() > 256 {
            return Err(VerifyError::Shape);
        }
        let mut bodies = BTreeMap::<Vec<u8>, u16>::new();
        let mut inventory = Vec::with_capacity(chips.len());
        let mut sorted = chips.iter().collect::<Vec<_>>();
        sorted.sort_by(|a, b| chip_family(a).cmp(&chip_family(b)));
        for chip in sorted {
            let next = bodies.len() as u16;
            let id = *bodies.entry(chip.encode_body()?).or_insert(next);
            inventory.push((chip, id));
        }
        let mut bodies = bodies.into_iter().collect::<Vec<_>>();
        bodies.sort_unstable_by_key(|(_, id)| *id);
        let mut bytes = Vec::new();
        bytes.extend(MAGIC);
        bytes.extend(VERSION.to_le_bytes());
        bytes.extend(protocol_id);
        bytes.extend((bodies.len() as u16).to_le_bytes());
        for (body, _) in bodies {
            bytes.extend(body);
        }
        bytes.extend((chips.len() as u16).to_le_bytes());
        for (chip, id) in inventory {
            bytes.push(chip.name.len().try_into().map_err(|_| VerifyError::Shape)?);
            bytes.extend(chip.name.as_bytes());
            bytes.extend(chip.stable_id.to_le_bytes());
            bytes.extend(id.to_le_bytes());
        }
        if bytes.len() > MAX_CATALOG_BYTES {
            return Err(VerifyError::Encoding);
        }
        Ok(bytes)
    }

    /// Load the shipped catalog, generated by the host AIR compiler.
    pub fn decode(bytes: &[u8]) -> Result<Self, VerifyError> {
        if bytes.len() > MAX_CATALOG_BYTES {
            return Err(VerifyError::Encoding);
        }
        let mut reader = Reader::new(bytes);
        if reader.take(MAGIC.len())? != MAGIC || reader.u16()? != VERSION {
            return Err(VerifyError::Encoding);
        }
        let protocol_id = reader.digest()?;
        let body_count = usize::from(reader.u16()?);
        if body_count > 256 {
            return Err(VerifyError::Shape);
        }
        let bodies = reader.items(body_count, 19, BakedChip::decode_body)?;
        let count = usize::from(reader.u16()?);
        if count > 256 {
            return Err(VerifyError::Shape);
        }
        let chips = reader.items(count, 7, |reader| {
            let length = usize::from(reader.u8()?);
            let name =
                core::str::from_utf8(reader.take(length)?).map_err(|_| VerifyError::Encoding)?;
            let stable_id = reader.u32()?;
            let id = usize::from(reader.u16()?);
            let mut chip = bodies.get(id).ok_or(VerifyError::Shape)?.clone();
            chip.name = name.into();
            chip.stable_id = stable_id;
            Ok(chip)
        })?;
        reader.finish()?;
        let table_digest =
            *blake3::Hasher::new_derive_key(CATALOG_CONTEXT).update(bytes).finalize().as_bytes();
        Ok(Self { protocol_id, table_digest, chips })
    }

    #[cfg(feature = "catalog")]
    pub(crate) fn verify_bare(
        &self,
        expected: &SealKey,
        proof: &[u8],
        public_bytes: Option<&[u8]>,
    ) -> Result<VerifiedSeal, crate::VerifyError> {
        let chips = self.chips.iter().map(BakedChip::chip).collect::<Vec<_>>();
        let catalog = SealCatalog {
            protocol_id: self.protocol_id,
            table_digest: self.table_digest,
            chips: &chips,
        };
        verify_seal(&catalog, expected, proof, public_bytes)
    }

    #[cfg(feature = "catalog")]
    pub(crate) fn verify_receipt(
        &self,
        expected: &SealKey,
        receipt: SealReceiptRef<'_>,
        public_bytes: Option<&[u8]>,
    ) -> Result<VerifiedSeal, crate::VerifyError> {
        if receipt.header.key != *expected.as_bytes() {
            return Err(crate::VerifyError::SealKeyMismatch);
        }
        if public_bytes.is_some_and(|bytes| bytes != receipt.public) {
            return Err(crate::VerifyError::PublicOutputMismatch);
        }
        let seal = self.verify_bare(expected, receipt.seal, Some(receipt.public))?;
        if receipt.header.program != seal.elf_sha256 {
            return Err(crate::VerifyError::ReceiptFormat);
        }
        Ok(seal)
    }
}
