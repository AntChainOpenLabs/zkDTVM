//! Native proof hashing, canonical encoding, and byte-hash Fiat-Shamir adapters.
use crate::protocol::suite::Val;
use p3_field::{AbstractField, Field, PackedValue, PrimeField32};
use pcs::merkle::{CryptographicHasher, Hash, PseudoCompressionFunction};

pub const FS_INIT_VERSION: u32 = 1;

pub use crate::protocol::blake3::Purpose as BlakePurpose;

pub const DIGEST_LIMBS: usize = 16;
pub type ByteDigest = Hash<Val, u8, 32>;

/// Match the existing MMCS field pack, including scalar targets. Digests remain
/// ordinary bytes in every retained tree layer and proof.
pub type NativeFieldPack = <Val as Field>::Packing;
pub const NATIVE_LANES: usize = <NativeFieldPack as PackedValue>::WIDTH;

#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct PackedByte([u8; NATIVE_LANES]);
impl From<u8> for PackedByte {
    fn from(value: u8) -> Self {
        Self([value; NATIVE_LANES])
    }
}
// SAFETY: the array representation has byte alignment and exactly the field
// pack's power-of-two lane count. It never implements Packable itself.
unsafe impl PackedValue for PackedByte {
    type Value = u8;
    const WIDTH: usize = NATIVE_LANES;
    fn from_slice(slice: &[u8]) -> &Self {
        assert_eq!(slice.len(), NATIVE_LANES);
        unsafe { &*slice.as_ptr().cast() }
    }
    fn from_slice_mut(slice: &mut [u8]) -> &mut Self {
        assert_eq!(slice.len(), NATIVE_LANES);
        unsafe { &mut *slice.as_mut_ptr().cast() }
    }
    fn from_fn<F: FnMut(usize) -> u8>(f: F) -> Self {
        Self(core::array::from_fn(f))
    }
    fn as_slice(&self) -> &[u8] {
        &self.0
    }
    fn as_slice_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

/// A lossless AIR view of a standard digest, never reduction modulo the field.
pub fn digest_limbs<F: AbstractField>(digest: &[u8; 32]) -> [F; DIGEST_LIMBS] {
    core::array::from_fn(|i| {
        F::from_canonical_u16(u16::from_le_bytes([digest[2 * i], digest[2 * i + 1]]))
    })
}

#[derive(Clone, Copy)]
pub enum MerkleDomain {
    Leaf,
    Node,
}
impl MerkleDomain {
    pub const fn purpose(self) -> BlakePurpose {
        match self {
            Self::Leaf => BlakePurpose::Leaf,
            Self::Node => BlakePurpose::Node,
        }
    }
}

/// The digest and transcript domains used by the shipped proof formats.
#[derive(Clone, Debug)]
pub struct Blake3_256;

impl Blake3_256 {
    fn start(domain: MerkleDomain) -> blake3::Hasher {
        domain.purpose().hasher()
    }

    pub fn hash_purpose(purpose: BlakePurpose, bytes: &[u8]) -> [u8; 32] {
        let mut state = purpose.hasher();
        state.update(bytes);
        *state.finalize().as_bytes()
    }
}

#[derive(Clone, Default)]
pub struct FieldLeafHasher;
impl CryptographicHasher<Val, [u8; 32]> for FieldLeafHasher {
    fn hash_iter<I: IntoIterator<Item = Val>>(&self, input: I) -> [u8; 32] {
        let mut state = Blake3_256::start(MerkleDomain::Leaf);
        let mut buffer = [0u8; 256];
        let mut used = 0;
        for value in input {
            buffer[used..used + 4].copy_from_slice(&value.as_canonical_u32().to_le_bytes());
            used += 4;
            if used == buffer.len() {
                state.update(&buffer);
                used = 0;
            }
        }
        state.update(&buffer[..used]);
        *state.finalize().as_bytes()
    }
}
impl CryptographicHasher<NativeFieldPack, [PackedByte; 32]> for FieldLeafHasher {
    // Keep the packed chunk scratch out of Rayon's recursive split frames.
    #[inline(never)]
    fn hash_iter<I: IntoIterator<Item = NativeFieldPack>>(&self, input: I) -> [PackedByte; 32] {
        let mut input = input.into_iter();
        // A packing step is one bounded chunk, independent of total row width.
        // The hash owner handles the true final length and SIMD finalization.
        let chunks = core::iter::from_fn(|| {
            let mut buffers = [[0u8; 1024]; NATIVE_LANES];
            let mut used = 0;
            for value in input.by_ref().take(256) {
                for (buffer, value) in buffers.iter_mut().zip(value.as_slice()) {
                    buffer[used..used + 4].copy_from_slice(&value.as_canonical_u32().to_le_bytes());
                }
                used += 4;
            }
            (used != 0).then_some((buffers, used))
        });
        let digests = crate::protocol::blake3::hash_chunks(BlakePurpose::Leaf, chunks);
        core::array::from_fn(|byte| PackedByte::from_fn(|lane| digests[lane][byte]))
    }
}
#[derive(Clone, Default)]
pub struct NodeCompressor;
impl PseudoCompressionFunction<[u8; 32], 2> for NodeCompressor {
    fn compress(&self, input: [[u8; 32]; 2]) -> [u8; 32] {
        let mut state = Blake3_256::start(MerkleDomain::Node);
        state.update(&input[0]);
        state.update(&input[1]);
        *state.finalize().as_bytes()
    }
}

impl PseudoCompressionFunction<[PackedByte; 32], 2> for NodeCompressor {
    fn compress(&self, input: [[PackedByte; 32]; 2]) -> [PackedByte; 32] {
        let mut messages = [[0u8; 64]; NATIVE_LANES];
        for (lane, message) in messages.iter_mut().enumerate() {
            for child in 0..2 {
                for byte in 0..32 {
                    message[32 * child + byte] = input[child][byte].as_slice()[lane];
                }
            }
        }
        let digests = crate::protocol::blake3::hash_messages(
            BlakePurpose::Node,
            messages.each_ref().map(|m| m.as_slice()),
        );
        core::array::from_fn(|byte| PackedByte::from_fn(|lane| digests[lane][byte]))
    }
}

/// Explicit framing shared by VK hashing and commitment observations.
pub fn commitment_fields(digest: &ByteDigest) -> [Val; 19] {
    let bytes: &[u8; 32] = digest.as_ref();
    let mut fields = [Val::zero(); 19];
    fields[..3]
        .copy_from_slice(&[protocol::PCS_COMMITMENT_TAG, 1, 16].map(Val::from_canonical_u32));
    for (field, pair) in fields[3..].iter_mut().zip(bytes.chunks_exact(2)) {
        *field = Val::from_canonical_u16(u16::from_le_bytes([pair[0], pair[1]]));
    }
    fields
}

/// The descriptor is length framed, byte ordered, and provider specific.
pub fn suite_identity() -> [u8; 32] {
    authority_suite_identity(crate::protocol::ConfigClass::Hart)
}

pub fn authority_suite_identity(class: crate::protocol::ConfigClass) -> [u8; 32] {
    let profile = crate::protocol::blake3::inner_profile_id();
    let class_bytes = crate::protocol::statement::class_tag(class).to_le_bytes();
    let commitment_tag = protocol::PCS_COMMITMENT_TAG.to_le_bytes();
    let suite_tag = protocol::PCS_SUITE_TAG.to_le_bytes();
    let params = crate::protocol::config::parameter_digest();
    let authority = crate::protocol::authority::native_identity();
    crate::protocol::blake3::descriptor(
        b"zkdtvm/native-byte-pcs",
        [
            class_bytes.as_slice(),
            &FS_INIT_VERSION.to_le_bytes(),
            &commitment_tag,
            &suite_tag,
            &params,
            &authority,
            &profile,
        ],
    )
}

#[cfg(test)]
mod packed_tests {
    use super::*;
    use crate::protocol::suite::{ByteValMmcs, Challenge};
    use p3_field::AbstractExtensionField;
    use p3_matrix::{dense::RowMajorMatrix, Matrix};
    use pcs::merkle::{ExtensionMmcs, FieldMerkleTreeMmcs, Mmcs};

    fn packed_hashes() {
        let leaf = FieldLeafHasher;
        for len in [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129] {
            let lanes: [Vec<Val>; NATIVE_LANES] = core::array::from_fn(|lane| {
                (0..len)
                    .map(|col| {
                        Val::from_canonical_u32(Val::ORDER_U32 - 1 - ((lane * 257 + col) as u32))
                    })
                    .collect()
            });
            let packed: [PackedByte; 32] = leaf
                .hash_iter((0..len).map(|col| NativeFieldPack::from_fn(|lane| lanes[lane][col])));
            for lane in 0..NATIVE_LANES {
                let scalar: [u8; 32] = leaf.hash_iter(lanes[lane].iter().copied());
                assert_eq!(packed.map(|b| b.as_slice()[lane]), scalar);
            }
        }
        let node = NodeCompressor;
        let input: [[PackedByte; 32]; 2] = core::array::from_fn(|child| {
            core::array::from_fn(|byte| {
                PackedByte::from_fn(|lane| (child * 131 + byte * 17 + lane * 31) as u8)
            })
        });
        let actual = node.compress(input);
        for lane in 0..NATIVE_LANES {
            assert_eq!(
                actual.map(|b| b.as_slice()[lane]),
                node.compress(input.map(|child| child.map(|b| b.as_slice()[lane])))
            );
        }
    }

    #[test]
    fn packed_hashes_preserve_all_byte_suites() {
        packed_hashes();
    }

    fn mixed_mmcs() {
        type Scalar = FieldMerkleTreeMmcs<Val, u8, FieldLeafHasher, NodeCompressor, 32>;
        let scalar = Scalar::new(Default::default(), Default::default());
        let packed = ByteValMmcs::new(Default::default(), Default::default());
        // Mixed non-power-of-two heights exercise scalar lane tails and height injection.
        let matrices: Vec<_> = [(19, 17), (9, 3), (3, 65)]
            .into_iter()
            .map(|(h, w)| {
                RowMajorMatrix::new(
                    (0..h * w)
                        .map(|i| Val::from_canonical_u32(Val::ORDER_U32 - 1 - i as u32))
                        .collect(),
                    w,
                )
            })
            .collect();
        let dimensions = matrices.iter().map(Matrix::dimensions).collect::<Vec<_>>();
        let (root, data) = packed.commit(matrices.clone());
        let (expected, scalar_data) = scalar.commit(matrices);
        assert_eq!(root, expected);
        for index in [0, 7, 8, 18, 31] {
            let (values, proof) = packed.open_batch(index, &data);
            assert_eq!((values.clone(), proof.clone()), scalar.open_batch(index, &scalar_data));
            packed.verify_batch(&root, &dimensions, index, &values, &proof).unwrap();
            scalar.verify_batch(&root, &dimensions, index, &values, &proof).unwrap();
        }
        let scalar = ExtensionMmcs::<Val, Challenge, _>::new(scalar);
        let packed = ExtensionMmcs::<Val, Challenge, _>::new(packed);
        let matrices: Vec<_> = [(17, 2), (5, 3)]
            .into_iter()
            .map(|(h, w)| {
                RowMajorMatrix::new(
                    (0..h * w)
                        .map(|i| {
                            Challenge::from_base_fn(|c| {
                                Val::from_canonical_u32(Val::ORDER_U32 - 1 - (5 * i + c) as u32)
                            })
                        })
                        .collect(),
                    w,
                )
            })
            .collect();
        let dimensions = matrices.iter().map(Matrix::dimensions).collect::<Vec<_>>();
        let (root, data) = packed.commit(matrices.clone());
        let (expected, scalar_data) = scalar.commit(matrices);
        assert_eq!(root, expected);
        for index in [0, 7, 16, 17, 31] {
            let (values, proof) = packed.open_batch(index, &data);
            assert_eq!((values.clone(), proof.clone()), scalar.open_batch(index, &scalar_data));
            packed.verify_batch(&root, &dimensions, index, &values, &proof).unwrap();
        }
    }

    #[test]
    fn packed_mixed_height_commitments_and_openings_match_scalar() {
        mixed_mmcs();
    }
}
