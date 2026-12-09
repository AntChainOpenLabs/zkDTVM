//! Post-quantum hash-based signature specifications (`XMSS-128` & `SLH-DSA-128s` zk-oriented
//! BLAKE3 / target-sum WOTS+C variants) over the compact 16-byte `Adrs16` address format and
//! canonical batch aggregation semantics.
//!
//! These constructions are designed for efficient STARK/WHIR proving over BLAKE3 and are **not**
//! wire-interoperable with RFC 8391 (XMSS) or NIST FIPS 205 (SLH-DSA).

pub mod slh_dsa;
pub mod wots;
pub mod xmss;

/// Security parameter in bytes (128-bit security level).
pub const N: usize = 16;
/// Number of little-endian `u16` limbs per `N`-byte node.
pub const NODE_LIMBS: usize = N / 2;
/// Number of little-endian `u16` limbs per 32-byte digest.
pub const DIGEST_LIMBS: usize = 16;

/// WOTS+C Winternitz base (`2`-bit digits).
pub const WOTS_W: usize = 4;
/// Number of WOTS+C chains (message digits, no checksum chains).
pub const WOTS_LEN: usize = 71;
/// Bytes of the message digest consumed by WOTS+C (`71 x 2 bits = 142 bits = 9 u16 limbs`).
pub const WOTS_MSG_BYTES: usize = 18;
/// Number of `u16` limbs of `H_msg` consumed by WOTS+C.
pub const WOTS_MSG_LIMBS: usize = WOTS_MSG_BYTES / 2;
/// Exact number of `F` steps executed by every accepted WOTS+C verification (target sum `V`).
pub const WOTS_TARGET_STEPS: usize = 73;
/// Required digit sum `sum d_i = 3L - V`.
pub const WOTS_TARGET_DIGIT_SUM: usize = 3 * WOTS_LEN - WOTS_TARGET_STEPS;
/// Maximum signer grinding budget `4^L / |Omega(L, 4, V)| <= 2^14`.
pub const WOTS_MAX_GRIND_BITS: usize = 14;

/// SLH-DSA-128s-style structural parameters (`d = 6`, `h' = 11`, `h = 66`, `a = 12`, `k = 14`;
/// zk-oriented variant, not FIPS 205 Table 2).
pub const SLH_H: usize = 66;
pub const SLH_D: usize = 6;
pub const SLH_HP: usize = 11;
pub const SLH_A: usize = 12;
pub const SLH_K: usize = 14;
/// Bytes of `H_msg` consumed by SLH-DSA (`14 x 12` FORS bits + `55` tree bits + `11` leaf bits).
pub const SLH_M: usize = 30;
/// Bits of the Hypertree tree index (`(SLH_D - 1) * SLH_HP`).
pub const SLH_TREE_BITS: usize = (SLH_D - 1) * SLH_HP;
/// Bits of the Hypertree leaf index (`SLH_HP`).
pub const SLH_LEAF_BITS: usize = SLH_HP;
/// Number of 11-bit chunks carrying the Hypertree tree index.
pub const SLH_TREE_CHUNKS: usize = SLH_TREE_BITS / SLH_HP;
/// Public 4-byte message grinding counter carried per Hypertree layer.
pub const SLH_CTR_BYTES: usize = 4;

/// Supported XMSS-128 tree heights (`1..=24`, `24` is the `Adrs16` key-pair field width).
pub const MAX_XMSS_HEIGHT: u8 = 24;
pub const DEFAULT_XMSS_HEIGHT: u8 = 16;

/// `Adrs16` type codes (low nibble of byte 0; the high nibble is the protocol domain `0x1`).
pub const ADRS_WOTS_HASH: u8 = 0;
pub const ADRS_WOTS_PK: u8 = 1;
pub const ADRS_TREE: u8 = 2;
pub const ADRS_FORS_TREE: u8 = 3;
pub const ADRS_FORS_ROOTS: u8 = 4;
pub const ADRS_WOTS_PRF: u8 = 5;
pub const ADRS_FORS_PRF: u8 = 6;
pub const ADRS_HT_MSG: u8 = 7;
/// Fixed high nibble of `Adrs16` byte 0 (`domain_and_type`).
pub const ADRS_DOMAIN: u8 = 0x10;

/// Domain-separation context tag for PQ recursive `Statement::application`.
pub const PQ_APP_DOMAIN: &[u8] = b"zkdtvm-pq-sig-app-v1";

/// Derive the 32-byte (`16 x u16` limbs) `Statement::application` binding `(scheme, hash_id)`.
pub fn pq_application_id(scheme_tag: u32) -> [prover_core::Val; 16] {
    use prover_core::protocol::hash::{digest_limbs, BlakePurpose};
    let mut msg = Vec::with_capacity(PQ_APP_DOMAIN.len() + 4);
    msg.extend_from_slice(PQ_APP_DOMAIN);
    msg.extend_from_slice(&scheme_tag.to_le_bytes());
    let digest = BlakePurpose::ApplicationKey.hash(&msg);
    digest_limbs(&digest)
}

/// Construct a validated `prover_core::schema::statement::Statement` for internal
/// recursive PQ certificates (`PqLeaf` with `is_fold = false`, `PqFold` with `is_fold = true`).
pub fn build_recursive_statement(
    scheme_tag: u32,
    batch_commitment: [u8; 32],
    sig_count: u32,
    common_msg_flag: u32,
    common_msg_digest: [u8; 32],
    is_fold: bool,
    fold_key: [prover_core::Val; 16],
) -> Result<prover_core::schema::statement::Statement, &'static str> {
    use p3_field::AbstractField;
    use prover_core::protocol::hash::digest_limbs;
    use prover_core::schema::statement::{Stage, Statement};
    use prover_core::Val as F;

    if common_msg_flag > 1 {
        return Err("common_msg_flag must be boolean");
    }
    let context =
        if common_msg_flag == 1 { digest_limbs(&common_msg_digest) } else { [F::zero(); 16] };
    let mut node = [F::zero(); 16];
    node[0] = F::from_canonical_u32(common_msg_flag);
    node[1] = F::from_bool(is_fold);
    let mut st = Statement {
        output: batch_commitment,
        application: pq_application_id(scheme_tag),
        fold_key: if is_fold { fold_key } else { [F::zero(); 16] },
        context,
        node,
        stage: Stage::Fold,
        exit_code: sig_count,
        digest: [F::zero(); 16],
    };
    st.refresh_digest()?;
    Ok(st)
}

/// Protocol version bound into every PQ statement and seal key.
pub const PQ_PROTOCOL_VERSION: u32 = 1;

/// Signature scheme identifier (independent of the underlying hash backend).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scheme {
    /// Stateful XMSS-128 (`N = 16`, `w = 4` target-sum WOTS+C, `len = 71`, `T_71` compression).
    Xmss128 { height: u8 },
    /// Stateless SLH-DSA-128s (`N = 16`, `d = 6`, `h' = 11`, `a = 12`, `k = 14`, `w = 4`).
    SlhDsa128s,
}

impl Scheme {
    /// Compact 32-bit tag combining scheme, parameter, and hash backend ID.
    pub const fn tag(self, hash_id: u8) -> u32 {
        match self {
            Self::Xmss128 { height } => (1u32 << 24) | ((height as u32) << 8) | (hash_id as u32),
            Self::SlhDsa128s => (2u32 << 24) | (hash_id as u32),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Xmss128 { .. } => "xmss-128",
            Self::SlhDsa128s => "slh-dsa-128s",
        }
    }

    /// Validate that the scheme parameters are within the protocol's supported bounds.
    pub const fn validate(self) -> Result<(), &'static str> {
        match self {
            Self::Xmss128 { height } if height >= 1 && height <= MAX_XMSS_HEIGHT => Ok(()),
            Self::Xmss128 { .. } => Err("XMSS height must be in 1..=24"),
            Self::SlhDsa128s => Ok(()),
        }
    }
}

/// Public key shared by XMSS-128 and SLH-DSA-128s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PublicKey {
    pub seed: [u8; N],
    pub root: [u8; N],
}

/// One `(public key, 32-byte message digest)` entry authenticated by a batch proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BatchEntry {
    pub pk: PublicKey,
    pub msg_digest: [u8; 32],
}

/// Batch verification mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BatchMode {
    /// General blockchain aggregation: each signature may have a distinct public key and message.
    MultiMessage,
    /// Consensus multi-signature aggregation: all signatures sign the same 32-byte message digest.
    CommonMessage([u8; 32]),
}

impl BatchMode {
    pub const fn flag(&self) -> u32 {
        match self {
            Self::MultiMessage => 0,
            Self::CommonMessage(_) => 1,
        }
    }

    pub const fn digest(&self) -> [u8; 32] {
        match self {
            Self::MultiMessage => [0u8; 32],
            Self::CommonMessage(m) => *m,
        }
    }
}

/// Fixed public statement attested by every PQ signature proof (36 base-field elements).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PqStatement {
    pub version: u32,
    pub scheme_tag: u32,
    pub sig_count: u32,
    pub batch_commitment: [u8; 32],
    pub common_msg_flag: u32,
    pub common_msg_digest: [u8; 32],
}

/// Number of KoalaBear base-field elements in `PqStatement::to_fields`.
/// Layout:
/// - `[0]`: version
/// - `[1]`: scheme_tag
/// - `[2]`: sig_count (`u32 < p`)
/// - `[3..19]`: batch_commitment (16 x u16 LE limbs)
/// - `[19]`: common_msg_flag (0 or 1)
/// - `[20..36]`: common_msg_digest (16 x u16 LE limbs)
pub const PQ_PUBLIC_LEN: usize = 36;

pub const PV_VERSION: usize = 0;
pub const PV_SCHEME_TAG: usize = 1;
pub const PV_SIG_COUNT: usize = 2;
pub const PV_BATCH_COMMITMENT: usize = 3;
pub const PV_COMMON_MSG_FLAG: usize = 19;
pub const PV_COMMON_MSG_DIGEST: usize = 20;

impl PqStatement {
    pub fn to_fields<F: p3_field::AbstractField>(&self) -> [F; PQ_PUBLIC_LEN] {
        let mut out = core::array::from_fn(|_| F::zero());
        out[PV_VERSION] = F::from_canonical_u32(self.version);
        out[PV_SCHEME_TAG] = F::from_canonical_u32(self.scheme_tag);
        out[PV_SIG_COUNT] = F::from_canonical_u32(self.sig_count);
        for (i, limb) in bytes32_to_limbs(&self.batch_commitment).into_iter().enumerate() {
            out[PV_BATCH_COMMITMENT + i] = F::from_canonical_u16(limb);
        }
        out[PV_COMMON_MSG_FLAG] = F::from_canonical_u32(self.common_msg_flag);
        for (i, limb) in bytes32_to_limbs(&self.common_msg_digest).into_iter().enumerate() {
            out[PV_COMMON_MSG_DIGEST + i] = F::from_canonical_u16(limb);
        }
        out
    }

    pub fn from_fields<F: p3_field::PrimeField32>(fields: &[F]) -> Result<Self, &'static str> {
        if fields.len() != PQ_PUBLIC_LEN {
            return Err("invalid PQ statement field length");
        }
        let read_digest = |start: usize| -> Result<[u8; 32], &'static str> {
            let mut limbs = [0u16; 16];
            for i in 0..16 {
                let v = fields[start + i].as_canonical_u32();
                if v > u16::MAX as u32 {
                    return Err("statement digest limb exceeds u16");
                }
                limbs[i] = v as u16;
            }
            Ok(limbs_to_bytes32(&limbs))
        };
        let common_msg_flag = fields[PV_COMMON_MSG_FLAG].as_canonical_u32();
        if common_msg_flag > 1 {
            return Err("statement common_msg_flag not boolean");
        }
        Ok(Self {
            version: fields[PV_VERSION].as_canonical_u32(),
            scheme_tag: fields[PV_SCHEME_TAG].as_canonical_u32(),
            sig_count: fields[PV_SIG_COUNT].as_canonical_u32(),
            batch_commitment: read_digest(PV_BATCH_COMMITMENT)?,
            common_msg_flag,
            common_msg_digest: read_digest(PV_COMMON_MSG_DIGEST)?,
        })
    }
}

/// Compact 16-byte tweakable address (`8 x u16` LE limbs) placed in the key half of
/// `blake3::keyed_hash` next to `pk_seed`.
///
/// | Bytes  | Field            | Width | Content                                               |
/// | ------ | ---------------- | ----- | ----------------------------------------------------- |
/// | `0`    | domain_and_type  | 1 B   | high nibble `0x1`, low nibble `ADRS_*` type           |
/// | `1`    | layer            | 1 B   | Hypertree layer (`0` for XMSS)                        |
/// | `2..9` | tree_idx         | 7 B   | little-endian tree index (`0` for XMSS)               |
/// | `9..12`| kp_addr          | 3 B   | little-endian key-pair / leaf address                 |
/// | `12`   | word1            | 1 B   | `chain_idx` (WOTS_HASH) or `tree_height` (trees)       |
/// | `13..16`| word2           | 3 B   | `hash_step` (WOTS_HASH) or 24-bit `tree_index` (trees) |
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Adrs16 {
    pub bytes: [u8; 16],
}

impl Adrs16 {
    pub fn new(adrs_type: u8) -> Self {
        let mut bytes = [0u8; 16];
        bytes[0] = ADRS_DOMAIN | adrs_type;
        Self { bytes }
    }

    pub fn wots_hash(layer: u8, tree: u64, kp: u32, chain_idx: u8, step: u8) -> Self {
        let mut a = Self::new(ADRS_WOTS_HASH);
        a.bytes[1] = layer;
        a.bytes[2..9].copy_from_slice(&tree.to_le_bytes()[..7]);
        a.bytes[9..12].copy_from_slice(&kp.to_le_bytes()[..3]);
        a.bytes[12] = chain_idx;
        a.bytes[13] = step;
        a
    }

    pub fn wots_pk(layer: u8, tree: u64, kp: u32) -> Self {
        let mut a = Self::new(ADRS_WOTS_PK);
        a.bytes[1] = layer;
        a.bytes[2..9].copy_from_slice(&tree.to_le_bytes()[..7]);
        a.bytes[9..12].copy_from_slice(&kp.to_le_bytes()[..3]);
        a
    }

    pub fn wots_prf(layer: u8, tree: u64, kp: u32, chain_idx: u8) -> Self {
        let mut a = Self::new(ADRS_WOTS_PRF);
        a.bytes[1] = layer;
        a.bytes[2..9].copy_from_slice(&tree.to_le_bytes()[..7]);
        a.bytes[9..12].copy_from_slice(&kp.to_le_bytes()[..3]);
        a.bytes[12] = chain_idx;
        a
    }

    pub fn tree_addr(layer: u8, tree: u64, height: u8, index: u32) -> Self {
        let mut a = Self::new(ADRS_TREE);
        a.bytes[1] = layer;
        a.bytes[2..9].copy_from_slice(&tree.to_le_bytes()[..7]);
        a.bytes[12] = height;
        a.bytes[13..16].copy_from_slice(&index.to_le_bytes()[..3]);
        a
    }

    pub fn fors_tree(tree: u64, kp: u32, height: u8, index: u32) -> Self {
        let mut a = Self::new(ADRS_FORS_TREE);
        a.bytes[2..9].copy_from_slice(&tree.to_le_bytes()[..7]);
        a.bytes[9..12].copy_from_slice(&kp.to_le_bytes()[..3]);
        a.bytes[12] = height;
        a.bytes[13..16].copy_from_slice(&index.to_le_bytes()[..3]);
        a
    }

    pub fn fors_roots(tree: u64, kp: u32) -> Self {
        let mut a = Self::new(ADRS_FORS_ROOTS);
        a.bytes[2..9].copy_from_slice(&tree.to_le_bytes()[..7]);
        a.bytes[9..12].copy_from_slice(&kp.to_le_bytes()[..3]);
        a
    }

    pub fn fors_prf(tree: u64, kp: u32, index: u32) -> Self {
        let mut a = Self::new(ADRS_FORS_PRF);
        a.bytes[2..9].copy_from_slice(&tree.to_le_bytes()[..7]);
        a.bytes[9..12].copy_from_slice(&kp.to_le_bytes()[..3]);
        a.bytes[13..16].copy_from_slice(&index.to_le_bytes()[..3]);
        a
    }

    pub fn ht_msg(layer: u8, tree: u64, kp: u32) -> Self {
        let mut a = Self::new(ADRS_HT_MSG);
        a.bytes[1] = layer;
        a.bytes[2..9].copy_from_slice(&tree.to_le_bytes()[..7]);
        a.bytes[9..12].copy_from_slice(&kp.to_le_bytes()[..3]);
        a
    }

    pub fn adrs_type(&self) -> u8 {
        self.bytes[0] & 0x0f
    }

    pub fn layer(&self) -> u8 {
        self.bytes[1]
    }

    pub fn tree(&self) -> u64 {
        let mut raw = [0u8; 8];
        raw[..7].copy_from_slice(&self.bytes[2..9]);
        u64::from_le_bytes(raw)
    }

    pub fn kp(&self) -> u32 {
        let mut raw = [0u8; 4];
        raw[..3].copy_from_slice(&self.bytes[9..12]);
        u32::from_le_bytes(raw)
    }

    pub fn word1(&self) -> u8 {
        self.bytes[12]
    }

    pub fn word2(&self) -> u32 {
        let mut raw = [0u8; 4];
        raw[..3].copy_from_slice(&self.bytes[13..16]);
        u32::from_le_bytes(raw)
    }

    /// Key half words (`8 x u16` LE limbs) placed in front of `pk_seed` inside the keyed CV.
    pub fn to_limbs(&self) -> [u16; 8] {
        bytes16_to_limbs(&self.bytes)
    }

    /// Rebuild an `Adrs16` from its `8 x u16` LE limbs.
    pub fn from_limbs(limbs: &[u16; 8]) -> Self {
        Self { bytes: limbs_to_bytes16(limbs) }
    }
}

/// Hash one `(pk, msg_digest)` leaf entry using standard BLAKE3 derive-key (`ManifestLeaf`).
///
/// `CommonMessage` batches hash only the public key (`32 B` block) so that the resulting
/// `batch_commitment` is a static validator-set root independent of the message.
pub fn batch_leaf_hash(entry: &BatchEntry, common_msg: bool) -> [u8; 32] {
    if common_msg {
        let mut block = [0u8; 64];
        block[0..16].copy_from_slice(&entry.pk.seed);
        block[16..32].copy_from_slice(&entry.pk.root);
        return prover_core::protocol::hash::BlakePurpose::ManifestLeaf.hash(&block[..32]);
    }
    let mut block = [0u8; 64];
    block[0..16].copy_from_slice(&entry.pk.seed);
    block[16..32].copy_from_slice(&entry.pk.root);
    block[32..64].copy_from_slice(&entry.msg_digest);
    prover_core::protocol::hash::BlakePurpose::ManifestLeaf.hash(&block)
}

/// Merge two subtree commitments using standard BLAKE3 derive-key (`ManifestNode`, 64 B).
pub fn batch_merge_hash(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut block = [0u8; 64];
    block[0..32].copy_from_slice(left);
    block[32..64].copy_from_slice(right);
    prover_core::protocol::hash::BlakePurpose::ManifestNode.hash(&block)
}

/// Deterministic largest-power-of-two canonical binary Merkle root of `entries`.
///
/// Any binary merge tree whose every internal node `(L, R)` satisfies
/// `L.count.is_power_of_two() && 1 <= R.count && R.count <= L.count` produces the exact
/// same root, independent of leaf chunking or recursive fold scheduling.
pub fn canonical_batch_commitment(entries: &[BatchEntry], common_msg: bool) -> [u8; 32] {
    assert!(!entries.is_empty(), "batch must contain at least one signature");
    let leaves: Vec<[u8; 32]> = entries.iter().map(|e| batch_leaf_hash(e, common_msg)).collect();
    canonical_tree_root_from_leaves(&leaves)
}

pub fn canonical_tree_root_from_leaves(leaves: &[[u8; 32]]) -> [u8; 32] {
    assert!(!leaves.is_empty(), "tree must have at least one leaf");
    if leaves.len() == 1 {
        return leaves[0];
    }
    let split = largest_power_of_two_less_than(leaves.len());
    let left = canonical_tree_root_from_leaves(&leaves[..split]);
    let right = canonical_tree_root_from_leaves(&leaves[split..]);
    batch_merge_hash(&left, &right)
}

/// Largest power of two strictly smaller than `n` (requires `n >= 2`).
#[inline]
pub const fn largest_power_of_two_less_than(n: usize) -> usize {
    debug_assert!(n >= 2);
    1usize << ((n - 1).ilog2() as usize)
}

#[inline]
pub fn bytes16_to_limbs(bytes: &[u8; 16]) -> [u16; 8] {
    core::array::from_fn(|i| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
}

#[inline]
pub fn limbs_to_bytes16(limbs: &[u16; 8]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for i in 0..8 {
        let [lo, hi] = limbs[i].to_le_bytes();
        out[2 * i] = lo;
        out[2 * i + 1] = hi;
    }
    out
}

#[inline]
pub fn bytes32_to_limbs(bytes: &[u8; 32]) -> [u16; 16] {
    core::array::from_fn(|i| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
}

#[inline]
pub fn limbs_to_bytes32(limbs: &[u16; 16]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..16 {
        let [lo, hi] = limbs[i].to_le_bytes();
        out[2 * i] = lo;
        out[2 * i + 1] = hi;
    }
    out
}

#[inline]
pub fn bytes64_to_u32s(bytes: &[u8; 64]) -> [u32; 16] {
    core::array::from_fn(|i| {
        u32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]])
    })
}

#[inline]
pub fn bytes32_to_u32s(bytes: &[u8; 32]) -> [u32; 8] {
    core::array::from_fn(|i| {
        u32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]])
    })
}

/// Pack an `Adrs16` and a `pk_seed` into the 32-byte keyed-hash key.
#[inline]
pub fn keyed_cv(adrs: &Adrs16, pk_seed: &[u8; N]) -> [u8; 32] {
    let mut key = [0u8; 32];
    key[..16].copy_from_slice(&adrs.bytes);
    key[16..].copy_from_slice(pk_seed);
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adrs16_roundtrip_and_fields() {
        let a = Adrs16::wots_hash(3, 0x0123_4567_89ab, 0x1234, 70, 2);
        assert_eq!(a.adrs_type(), ADRS_WOTS_HASH);
        assert_eq!(a.layer(), 3);
        assert_eq!(a.tree(), 0x0123_4567_89ab);
        assert_eq!(a.kp(), 0x1234);
        assert_eq!(a.word1(), 70);
        assert_eq!(a.word2(), 2);
        assert_eq!(Adrs16::from_limbs(&a.to_limbs()), a);
        let t = Adrs16::fors_tree((1u64 << 55) - 1, 0x7ff, 11, 57_343);
        assert_eq!(t.tree(), (1u64 << 55) - 1);
        assert_eq!(t.kp(), 0x7ff);
        assert_eq!(t.word2(), 57_343);
        assert_eq!(Adrs16::from_limbs(&t.to_limbs()), t);
    }

    #[test]
    fn statement_layout_is_36_words() {
        let st = PqStatement {
            version: PQ_PROTOCOL_VERSION,
            scheme_tag: Scheme::Xmss128 { height: 16 }.tag(1),
            sig_count: 7,
            batch_commitment: [5; 32],
            common_msg_flag: 1,
            common_msg_digest: [9; 32],
        };
        let fields = st.to_fields::<prover_core::Val>();
        assert_eq!(fields.len(), PQ_PUBLIC_LEN);
        assert_eq!(PqStatement::from_fields(&fields).unwrap(), st);

        let mut bad_fields = fields;
        bad_fields[PV_COMMON_MSG_FLAG] = p3_field::AbstractField::from_canonical_u32(2);
        assert!(PqStatement::from_fields(&bad_fields).is_err());
    }
}
