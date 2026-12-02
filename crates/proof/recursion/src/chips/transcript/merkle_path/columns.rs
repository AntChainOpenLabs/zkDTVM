use blake3_air::{blake3::chunk::ChunkCols, canonical::CanonicalBytesCols};
use derive::AlignedBorrow;
use p3_field::AbstractField;

#[repr(C)]
#[derive(AlignedBorrow, Debug, Clone)]
pub struct MerklePathCols<T> {
    pub proof_idx: T,
    pub active: T,
    pub result: T,
    pub absorb_low_cnt: T,
    pub leaf: T,
    pub inject: T,
    pub root: T,
    pub last: T,
    pub unit_key: T,
    pub commit_id: T,
    pub index_bytes: [T; 3],
    pub index_high_bit: T,
    pub left_index: T,
    pub level: T,
    pub injects: T,
    pub is_level_zero: T,
    pub level_inv: T,
    pub absorb_high_cnt: T,
    pub demand_inverse: T,
    pub edge_count_bits: [[T; 2]; 2],
    pub demand_counts: [T; 2],
    pub offset: CanonicalBytesCols<T>,
    pub end: CanonicalBytesCols<T>,
    pub fields: [CanonicalBytesCols<T>; 16],
    pub mask: [T; 16],
    pub before_h: [T; 16],
    pub length: CanonicalBytesCols<T>,
    pub position: ChunkCols<T>,
    pub output: [T; 16],
}
pub const NUM_MERKLE_PATH_COLS: usize = MerklePathCols::<u8>::width();
const _: () = assert!(NUM_MERKLE_PATH_COLS == 198);

impl<T: AbstractField> MerklePathCols<T> {
    pub(super) fn bits_value(bits: &[T]) -> T {
        bits.iter().enumerate().map(|(i, bit)| bit.clone() * T::from_canonical_usize(1 << i)).sum()
    }
    pub fn idx(&self) -> T {
        self.index_bytes[0].clone()
            + self.index_bytes[1].clone() * T::from_canonical_u32(1 << 8)
            + self.index_bytes[2].clone() * T::from_canonical_u32(1 << 16)
            + self.index_high_bit.clone() * T::from_canonical_u32(1 << 23)
    }
    pub fn left_idx(&self) -> T {
        self.left_index.clone()
    }
    pub fn block_idx(&self) -> T {
        self.offset.value() * T::from_canonical_u32(0x7d040001)
    }
    pub fn left_cnt(&self) -> T {
        Self::bits_value(&self.edge_count_bits[0])
    }
    pub fn right_cnt(&self) -> T {
        Self::bits_value(&self.edge_count_bits[1])
    }
    pub fn root_cnt(&self) -> T {
        self.demand_counts[0].clone()
    }
    pub fn absorb_cnt(&self) -> T {
        self.demand_counts[1].clone()
    }

    pub fn scope(&self) -> [T; 9] {
        [
            self.proof_idx.clone(),
            self.active.clone() - self.leaf.clone(),
            T::zero(), // Merkle source family.
            self.commit_id.clone(),
            self.unit_key.clone(),
            self.level.clone(),
            self.idx(),
            self.length.value() * T::from_canonical_u32(0x5f400001),
            self.injects.clone(),
        ]
    }

    /// Raw message limbs. Only leaf field values have canonical certificates;
    /// node bytes remain arbitrary digest bytes and must not be field-decoded.
    pub fn input(&self) -> [T; 32] {
        core::array::from_fn(|i| {
            let bytes = &self.fields[i / 2].bytes;
            bytes[2 * (i % 2)].clone() + bytes[2 * (i % 2) + 1].clone() * T::from_canonical_u16(256)
        })
    }
}
