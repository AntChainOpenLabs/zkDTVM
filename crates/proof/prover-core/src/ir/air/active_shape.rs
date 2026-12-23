use std::cmp::Reverse;

/// Transcript domain for the verifier-derived active AIR inventory ("ASH1" LE).
pub use ::protocol::pins::ACTIVE_SHAPE_TAG;
pub const ACTIVE_SHAPE_VERSION: u32 = 1;
pub const MAX_ACTIVE_AIRS: usize = 256;

/// One verifier-derived AIR descriptor in descending log height, then ascending name order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ActiveShapeEntry {
    /// Domain-separated AIR name ID.
    pub stable_id: u32,
    /// Base-two logarithm of the padded row count.
    pub log_height: u32,
    /// Main trace width in base-field columns.
    pub main_width: u32,
    /// Zero-based position in the authenticated canonical chip ordering.
    pub derived_index: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ActiveShapeError {
    TooManyEntries(usize),
    EmptyName,
    DuplicateName(String),
    DuplicateStableId(u32),
    NonCanonicalOrder,
    IntegerOverflow,
    ZeroMainWidth(String),
}

/// Stable identity for an AIR name.
#[must_use]
pub fn stable_air_id(name: &str) -> u32 {
    let mut hash = 0x811c_9dc5u32;
    for byte in b"zkdtvm/active-air\0".iter().chain(name.as_bytes()) {
        hash ^= u32::from(*byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash | 0x8000_0000
}

/// Derive descriptors from `(name, main_width, log_height)` tuples authenticated
/// against the machine and PCS. Inputs must already be sorted by descending
/// log height then ascending name bytes; duplicate names/IDs and zero widths fail.
pub fn derive_active_shape(
    entries: impl IntoIterator<Item = (String, usize, usize)>,
) -> Result<Vec<ActiveShapeEntry>, ActiveShapeError> {
    derive_active_shape_from(entries)
}

pub(crate) fn derive_active_shape_from<N: AsRef<str>>(
    entries: impl IntoIterator<Item = (N, usize, usize)>,
) -> Result<Vec<ActiveShapeEntry>, ActiveShapeError> {
    let raw = entries.into_iter().collect::<Vec<_>>();
    if raw.len() > MAX_ACTIVE_AIRS {
        return Err(ActiveShapeError::TooManyEntries(raw.len()));
    }
    let mut names = std::collections::BTreeSet::new();
    let mut ids = std::collections::BTreeSet::new();
    let mut previous = None;
    let mut result = Vec::with_capacity(raw.len());
    for (index, &(ref name, main_width, log_height)) in raw.iter().enumerate() {
        let name = name.as_ref();
        if name.is_empty() {
            return Err(ActiveShapeError::EmptyName);
        }
        if main_width == 0 {
            return Err(ActiveShapeError::ZeroMainWidth(name.to_owned()));
        }
        if !names.insert(name) {
            return Err(ActiveShapeError::DuplicateName(name.to_owned()));
        }
        let stable_id = stable_air_id(name);
        if !ids.insert(stable_id) {
            return Err(ActiveShapeError::DuplicateStableId(stable_id));
        }
        let key = (Reverse(log_height), name.as_bytes());
        if previous.is_some_and(|prior| prior > key) {
            return Err(ActiveShapeError::NonCanonicalOrder);
        }
        previous = Some(key);
        result.push(ActiveShapeEntry {
            stable_id,
            log_height: u32::try_from(log_height).map_err(|_| ActiveShapeError::IntegerOverflow)?,
            main_width: u32::try_from(main_width).map_err(|_| ActiveShapeError::IntegerOverflow)?,
            derived_index: u32::try_from(index).map_err(|_| ActiveShapeError::IntegerOverflow)?,
        });
    }
    Ok(result)
}

/// Encode `[tag, version, count]` followed by five words per canonical entry:
/// stable-ID low/high 16-bit limbs, log height, main width, and derived index.
/// The caller must supply entries satisfying `derive_active_shape`'s contract.
#[must_use]
pub fn active_shape_transcript_words(entries: &[ActiveShapeEntry]) -> Vec<u32> {
    let mut words = Vec::with_capacity(3 + 5 * entries.len());
    words.push(ACTIVE_SHAPE_TAG);
    words.push(ACTIVE_SHAPE_VERSION);
    words.push(u32::try_from(entries.len()).expect("active AIR count is bounded by 256"));
    for entry in entries {
        words.push(entry.stable_id & 0xffff);
        words.push(entry.stable_id >> 16);
        words.push(entry.log_height);
        words.push(entry.main_width);
        words.push(entry.derived_index);
    }
    words
}

#[cfg(test)]
mod tests {
    use crate::ir::air::*;

    #[test]
    fn cpu_shape_has_frozen_identities_and_transcript_words() {
        let shape =
            derive_active_shape([("Cpu".to_string(), 80, 10), ("CpuFull".to_string(), 80, 4)])
                .unwrap();
        assert_eq!(
            active_shape_transcript_words(&shape),
            vec![
                ACTIVE_SHAPE_TAG,
                ACTIVE_SHAPE_VERSION,
                2,
                42245,
                59096,
                10,
                80,
                0,
                45724,
                59252,
                4,
                80,
                1,
            ]
        );
    }

    #[test]
    fn shape_derivation_rejects_noncanonical_order_and_duplicate_names() {
        let tied = [("Cpu", 80, 10), ("CpuFull", 80, 10)];
        let shape = derive_active_shape_from(tied).unwrap();
        assert_eq!(
            active_shape_transcript_words(&shape),
            [
                ACTIVE_SHAPE_TAG,
                ACTIVE_SHAPE_VERSION,
                2,
                42245,
                59096,
                10,
                80,
                0,
                45724,
                59252,
                10,
                80,
                1
            ]
        );
        assert_eq!(
            derive_active_shape_from(tied.into_iter().rev()),
            Err(ActiveShapeError::NonCanonicalOrder)
        );
        assert_eq!(
            derive_active_shape([("Cpu".to_string(), 80, 8), ("CpuFull".to_string(), 80, 10)]),
            Err(ActiveShapeError::NonCanonicalOrder)
        );
        assert_eq!(
            derive_active_shape([("Cpu".to_string(), 80, 10), ("Cpu".to_string(), 80, 8)]),
            Err(ActiveShapeError::DuplicateName("Cpu".to_string()))
        );
    }
}
