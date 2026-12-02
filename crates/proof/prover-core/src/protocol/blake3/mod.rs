//! Standard derive-key profile and native geometry, shared by proof-hash consumers.
//! Context keys are public protocol constants, independently checked against
//! BLAKE3 1.8.5's reference implementation. Messages have no domain prefix.
use ::blake3::hazmat::HasherExt;

mod batch;
pub use batch::{compress, hash_chunks, hash_messages};

pub const BLOCK_BYTES: usize = 64;
pub const CHUNK_BYTES: usize = 1024;
pub const CHUNK_START: u8 = 1;
pub const CHUNK_END: u8 = 2;
pub const PARENT: u8 = 4;
pub const ROOT: u8 = 8;
pub const DERIVE_KEY_MATERIAL: u8 = 64;
pub const CONSTANT_HEIGHT: usize = 32;
pub const CONSTANT_PREP_WIDTH: usize = 19;

/// Shared physical and analytic fixed-table recipe in MSB row order.
pub fn constant_row<F: p3_field::AbstractField>(row: usize) -> [F; CONSTANT_PREP_WIDTH] {
    let purpose = Purpose::ALL[if row < Purpose::ALL.len() { row } else { 0 }];
    let exponent = if row < 21 { row } else { 0 };
    core::array::from_fn(|col| match col {
        0 => F::from_canonical_u8(purpose as u8),
        1..=16 => {
            let i = 2 * (col - 1);
            F::from_canonical_u16(u16::from_le_bytes([purpose.key()[i], purpose.key()[i + 1]]))
        }
        17 => F::from_canonical_usize(exponent),
        18 => F::from_canonical_usize(1 << exponent),
        _ => unreachable!(),
    })
}
pub const PROFILE_MODE: &[u8] =
    b"BLAKE3/derive_key;out=32;context=UTF8;message=raw;root-output-counter=0";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum Purpose {
    Leaf = 0,
    Node = 1,
    Transcript = 2,
    VerifyingKey = 3,
    ApplicationKey = 4,
    ChildKey = 5,
    Statement = 6,
    Root = 7,
    SealKey = 8,
    CompactPrepLayout = 9,
    ManifestLeaf = 10,
    ManifestNode = 11,
    ManifestHeader = 12,
    ManifestEmpty = 13,
    RequestContext = 14,
    HintQueue = 15,
}

impl Purpose {
    pub const ALL: [Self; 16] = [
        Self::Leaf,
        Self::Node,
        Self::Transcript,
        Self::VerifyingKey,
        Self::ApplicationKey,
        Self::ChildKey,
        Self::Statement,
        Self::Root,
        Self::SealKey,
        Self::CompactPrepLayout,
        Self::ManifestLeaf,
        Self::ManifestNode,
        Self::ManifestHeader,
        Self::ManifestEmpty,
        Self::RequestContext,
        Self::HintQueue,
    ];
    pub const fn context(self) -> &'static str {
        CONTEXTS[self as usize]
    }
    pub fn key(self) -> &'static [u8; 32] {
        &context_keys()[self as usize]
    }
    pub fn key_words(self) -> [u32; 8] {
        words(self.key())
    }
    pub fn hasher(self) -> ::blake3::Hasher {
        ::blake3::Hasher::new_from_context_key(self.key())
    }
    pub fn hash(self, input: &[u8]) -> [u8; 32] {
        *self.hasher().update(input).finalize().as_bytes()
    }
}

pub const CONTEXTS: [&str; 16] = [
    whir_verify::LEAF_CONTEXT,
    whir_verify::NODE_CONTEXT,
    whir_verify::TRANSCRIPT_CONTEXT,
    "zkDTVM proof-hash verifying-key",
    "zkDTVM proof-hash application-key",
    "zkDTVM proof-hash child-key",
    "zkDTVM proof-hash self-statement",
    zkdtvm_verifier::ROOT_CONTEXT,
    "zkDTVM proof-hash seal-key",
    "zkDTVM proof-hash compact-prep-layout",
    "zkDTVM proof-hash manifest-leaf",
    "zkDTVM proof-hash manifest-node",
    "zkDTVM proof-hash manifest-header",
    "zkDTVM proof-hash manifest-empty",
    "zkDTVM proof-hash request-context",
    "zkDTVM proof-hash hint-queue",
];

fn context_keys() -> &'static [[u8; 32]; 16] {
    static KEYS: std::sync::OnceLock<[[u8; 32]; 16]> = std::sync::OnceLock::new();
    KEYS.get_or_init(|| CONTEXTS.map(::blake3::hazmat::hash_derive_key_context))
}

/// Integer source geometry; deduplication never changes source coverage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub data_blocks: usize,
    pub chunks: usize,
    pub parents: usize,
    pub compressions: usize,
}

/// Tree work is separate from data rows and outer Merkle nodes.
pub fn tree_work(leaves: impl IntoIterator<Item = (usize, usize)>) -> (usize, usize) {
    leaves.into_iter().fold((0, 0), |(parents, results), (bytes, count)| {
        let geometry = Geometry::new(bytes);
        (parents + count * geometry.parents, results + count * usize::from(geometry.parents != 0))
    })
}

pub fn writer_compressions(work: &pcs::whir::mlpcs::CpuPcsWork) -> usize {
    work.writer_nodes
        + work
            .writer_leaves
            .iter()
            .map(|&(bytes, count)| count * Geometry::new(bytes).compressions)
            .sum::<usize>()
}

impl Geometry {
    pub fn new(bytes: usize) -> Self {
        let data_blocks = bytes.div_ceil(BLOCK_BYTES).max(1);
        let chunks = bytes.div_ceil(CHUNK_BYTES).max(1);
        let parents = chunks - 1;
        Self { data_blocks, chunks, parents, compressions: data_blocks + parents }
    }

    pub fn frontier_levels(self) -> usize {
        (usize::BITS - self.parents.leading_zeros()) as usize
    }

    pub fn row_state_bytes(self) -> usize {
        96 + 32 * self.frontier_levels()
    }
}

/// Largest power of two strictly below a multi-chunk interval's length.
pub fn left_chunks(chunks: usize) -> usize {
    assert!(chunks > 1);
    1 << (usize::BITS - 1 - (chunks - 1).leading_zeros())
}

pub fn words(bytes: &[u8; 32]) -> [u32; 8] {
    core::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()))
}
pub fn bytes(words: [u32; 8]) -> [u8; 32] {
    let mut output = [0; 32];
    for (out, word) in output.chunks_exact_mut(4).zip(words) {
        out.copy_from_slice(&word.to_le_bytes());
    }
    output
}

/// BLAKE3 derive-key hash of F(label) || F(item_0) || ..., with F(x)=LE64(len(x)) || x.
pub fn descriptor(label: &[u8], items: impl IntoIterator<Item = impl AsRef<[u8]>>) -> [u8; 32] {
    let mut hash = ::blake3::Hasher::new_derive_key("zkDTVM proof-hash descriptor");
    hash.update(&(label.len() as u64).to_le_bytes());
    hash.update(label);
    for item in items {
        let item = item.as_ref();
        hash.update(&(item.len() as u64).to_le_bytes());
        hash.update(item);
    }
    *hash.finalize().as_bytes()
}
fn profile_id(label: &[u8], purposes: &[Purpose]) -> [u8; 32] {
    let entries = purposes.iter().map(|&purpose| {
        let context = purpose.context().as_bytes();
        let mut entry = Vec::with_capacity(12 + context.len() + 32);
        entry.extend_from_slice(&(purpose as u32).to_le_bytes());
        entry.extend_from_slice(&(context.len() as u64).to_le_bytes());
        entry.extend_from_slice(context);
        entry.extend_from_slice(purpose.key());
        entry
    });
    descriptor(label, core::iter::once(PROFILE_MODE.to_vec()).chain(entries))
}
pub fn inner_profile_id() -> [u8; 32] {
    profile_id(b"zkdtvm/inner-hash", &Purpose::ALL)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{
        hash::{FieldLeafHasher, NativeFieldPack, PackedByte, NATIVE_LANES},
        Val,
    };
    use p3_field::{AbstractField, PackedValue, PrimeField32};
    use pcs::merkle::CryptographicHasher;

    fn input(n: usize, salt: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 131 + (i >> 3) * 17 + salt * 29) as u8).collect()
    }

    #[test]
    fn profile_keys_and_standard_hashes() {
        for purpose in Purpose::ALL {
            assert_eq!(
                *purpose.key(),
                ::blake3::hazmat::hash_derive_key_context(purpose.context())
            );
            assert_eq!(
                purpose.hash(&input(64, purpose as usize)),
                ::blake3::derive_key(purpose.context(), &input(64, purpose as usize))
            );
        }
    }

    #[test]
    fn batch_tree_matches_independent_reference_vectors() {
        let cases = [
            (0, 1),
            (1, 1),
            (63, 1),
            (64, 1),
            (65, 2),
            (1023, 16),
            (1024, 16),
            (1025, 18),
            (2048, 33),
            (2049, 35),
            (4096, 67),
            (4097, 69),
        ];
        for (n, compressions) in cases {
            let messages: [Vec<u8>; 16] = core::array::from_fn(|lane| input(n, 91 + lane));
            let actual = hash_messages(Purpose::Leaf, messages.each_ref().map(|m| m.as_slice()));
            let expected = ::blake3::derive_key(Purpose::Leaf.context(), &messages[0]);
            assert_eq!(actual[0], expected, "length {n}");
            assert_eq!(Geometry::new(n).compressions, compressions);
            for (message, actual) in messages.iter().zip(actual) {
                assert_eq!(actual, ::blake3::derive_key(Purpose::Leaf.context(), message));
            }
            let mut split = Purpose::Leaf.hasher();
            for part in messages[0].chunks(71) {
                split.update(part);
            }
            assert_eq!(*split.finalize().as_bytes(), expected);
        }
        for purpose in [Purpose::Node, Purpose::HintQueue] {
            for n in [64, 84, 604] {
                let messages: [Vec<u8>; 16] = core::array::from_fn(|lane| input(n, lane));
                let actual = hash_messages(purpose, messages.each_ref().map(|m| m.as_slice()));
                for (message, actual) in messages.iter().zip(actual) {
                    assert_eq!(actual, ::blake3::derive_key(purpose.context(), message));
                }
            }
        }
    }

    #[test]
    fn packed_leaf_across_chunk_boundaries() {
        let leaf = FieldLeafHasher::default();
        for fields in [0, 151, 256, 257, 513, 1025] {
            let rows: [Vec<Val>; NATIVE_LANES] = core::array::from_fn(|lane| {
                (0..fields).map(|i| Val::from_canonical_usize(713 * i + 37 * lane)).collect()
            });
            let actual: [PackedByte; 32] =
                leaf.hash_iter((0..fields).map(|i| NativeFieldPack::from_fn(|lane| rows[lane][i])));
            for lane in 0..NATIVE_LANES {
                let canonical: Vec<u8> =
                    rows[lane].iter().flat_map(|v| v.as_canonical_u32().to_le_bytes()).collect();
                assert_eq!(
                    actual.map(|b| b.as_slice()[lane]),
                    ::blake3::derive_key(Purpose::Leaf.context(), &canonical)
                );
            }
        }
    }

    #[test]
    fn seal_protocol_constants_match_whir_verify() {
        let seal = crate::protocol::protocol_config().stage(crate::protocol::ConfigClass::Seal);
        assert_eq!(crate::protocol::SEAL_MAX_STACKED_WIDTH, whir_verify::MAX_PHYSICAL_WIDTH);
        assert_eq!(seal.grinding_bits_batching, usize::from(whir_verify::BATCH_WORK));
        assert_eq!(seal.grinding_bits_folding, usize::from(whir_verify::FOLD_WORK));
        assert_eq!(seal.grinding_bits_query, usize::from(whir_verify::QUERY_WORK));
    }
}
