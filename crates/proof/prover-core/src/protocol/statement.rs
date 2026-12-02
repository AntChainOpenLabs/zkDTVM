//! Canonical byte preimages for protocol statements. The same byte schema is
//! consumed by native verification and the recursion input controllers.
use crate::protocol::{hash::BlakePurpose, ConfigClass, Val};
use p3_field::PrimeField32;

/// Full original preprocessing inventory, including zero-width descriptors.
/// The canonical stable AIR identity is shared with active-shape admission.
pub fn prep_layout_input(
    inventory: &[(impl AsRef<str>, p3_matrix::Dimensions)],
) -> Result<Vec<u8>, &'static str> {
    let mut descriptors = Vec::with_capacity(inventory.len());
    let mut ids = std::collections::HashSet::new();
    let mut previous: Option<(usize, &str)> = None;
    for (index, (name, dim)) in inventory.iter().enumerate() {
        let name = name.as_ref();
        if !dim.height.is_power_of_two() || dim.height.ilog2() > 23 {
            return Err("invalid preprocessing height");
        }
        if let Some((height, prev_name)) = previous {
            if dim.height > height || (dim.height == height && name <= prev_name) {
                return Err("noncanonical preprocessing order");
            }
        }
        previous = Some((dim.height, name));
        let stable_id = crate::ir::air::stable_air_id(name);
        if !ids.insert(stable_id) {
            return Err("duplicate preprocessing identity");
        }
        descriptors.push([
            u32::try_from(index).map_err(|_| "preprocessing index exceeds u32")?,
            stable_id,
            dim.height.ilog2(),
            u32::try_from(dim.width).map_err(|_| "preprocessing width exceeds u32")?,
        ]);
    }
    prep_layout_encode(&descriptors)
}

/// The recursion controller consumes these same four LE32 descriptor words.
pub fn prep_layout_encode(descriptors: &[[u32; 4]]) -> Result<Vec<u8>, &'static str> {
    let count = u32::try_from(descriptors.len()).map_err(|_| "preprocessing count exceeds u32")?;
    let mut bytes = Vec::with_capacity(8 + 16 * descriptors.len());
    bytes.extend(1u32.to_le_bytes());
    bytes.extend(count.to_le_bytes());
    for descriptor in descriptors {
        for word in descriptor {
            bytes.extend(word.to_le_bytes());
        }
    }
    Ok(bytes)
}

pub fn prep_layout_digest(
    inventory: &[(impl AsRef<str>, p3_matrix::Dimensions)],
) -> Result<[u8; 32], &'static str> {
    Ok(hash_bytes(BlakePurpose::CompactPrepLayout, &prep_layout_input(inventory)?))
}

pub const fn class_tag(class: ConfigClass) -> u32 {
    match class {
        ConfigClass::Hart => 0,
        ConfigClass::Recursive => 1,
        ConfigClass::Apex => 2,
        ConfigClass::Seal => 3,
    }
}
pub fn hash_bytes(purpose: BlakePurpose, bytes: &[u8]) -> [u8; 32] {
    crate::protocol::CoreHash::hash_purpose(purpose, bytes)
}
pub fn encode_fields(fields: &[Val]) -> Vec<u8> {
    fields.iter().flat_map(|f| f.as_canonical_u32().to_le_bytes()).collect()
}
pub fn digest_bytes(limbs: &[Val]) -> Result<[u8; 32], &'static str> {
    if limbs.len() != 16 {
        return Err("BLAKE digest must have 16 limbs");
    }
    let mut bytes = [0; 32];
    for (i, limb) in limbs.iter().enumerate() {
        let value =
            u16::try_from(limb.as_canonical_u32()).map_err(|_| "BLAKE digest limb exceeds u16")?;
        bytes[2 * i..2 * i + 2].copy_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

pub fn native_statement_prefix(class: ConfigClass) -> [u8; 40] {
    let mut bytes = [0; 40];
    bytes[..4].copy_from_slice(&1u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&class_tag(class).to_le_bytes());
    bytes[8..].copy_from_slice(&crate::protocol::hash::authority_suite_identity(class));
    bytes
}
