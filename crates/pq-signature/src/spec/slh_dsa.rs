//! SLH-DSA-128s-style (`N = 16`, `d = 6`, `h' = 11`, `a = 12`, `k = 14`, `w = 4` target-sum
//! WOTS+C) reference keygen, sign, and verify parameterized over any `PqHashSpec`.
//!
//! This is a zk-oriented variant using `Adrs16`, target-sum WOTS+C, and per-layer 4-byte
//! grinding counters, and is not wire-interoperable with NIST FIPS 205.
//!
//! Digest layout of the 30-byte `H_msg` output (little-endian, scheme-specific):
//! - bytes `0..21`: 14 x 12-bit FORS indices (three bytes per pair, `i0 = b0 << 4 | b1 >> 4`,
//!   `i1 = (b1 & 15) << 8 | b2`);
//! - bytes `21..28`: 55-bit Hypertree tree index (little-endian, bit 55 must be zero);
//! - bytes `28..30`: 11-bit Hypertree leaf index (little-endian, `bytes[29] < 8`).

use crate::{
    hash::PqHashSpec,
    spec::{
        wots::{msg_to_wots_digits, wots_digits_on_target, wots_pk_from_sig, wots_sign, WotsAddr},
        Adrs16, BatchEntry, PublicKey, N, SLH_A, SLH_D, SLH_HP, SLH_K, SLH_LEAF_BITS,
        SLH_TREE_BITS, SLH_TREE_CHUNKS, WOTS_LEN, WOTS_MSG_BYTES,
    },
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForsTreeSig {
    pub sk: [u8; N],
    pub auth_path: [[u8; N]; SLH_A],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HtLayerSig {
    pub wots_sig: [[u8; N]; WOTS_LEN],
    /// Public 4-byte grinding counter of the layer message hash.
    pub ctr: u32,
    pub auth_path: [[u8; N]; SLH_HP],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlhDsaSignature {
    pub r_rand: [u8; N],
    pub fors_sigs: [ForsTreeSig; SLH_K],
    pub ht_sigs: [HtLayerSig; SLH_D],
}

#[derive(Clone, Debug)]
pub struct SlhDsaSignedMessage {
    pub pk: PublicKey,
    pub msg_digest: [u8; 32],
    pub sig: SlhDsaSignature,
}

impl SlhDsaSignedMessage {
    pub fn entry(&self) -> BatchEntry {
        BatchEntry { pk: self.pk, msg_digest: self.msg_digest }
    }
}

/// Unpacked `H_msg` components for SLH-DSA-128s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlhDigestParts {
    pub fors_indices: [u16; SLH_K],
    /// 55-bit Hypertree tree index.
    pub tree_idx: u64,
    /// 11-bit Hypertree leaf index.
    pub leaf_idx: u16,
}

/// Unpack the 30-byte `H_msg` digest into `(fors_indices[14], tree_idx, leaf_idx)`.
pub fn unpack_slh_digest(digest: &[u8; 30]) -> SlhDigestParts {
    let mut fors_indices = [0u16; SLH_K];
    for pair in 0..(SLH_K / 2) {
        let b0 = digest[3 * pair] as u16;
        let b1 = digest[3 * pair + 1] as u16;
        let b2 = digest[3 * pair + 2] as u16;
        fors_indices[2 * pair] = (b0 << 4) | (b1 >> 4);
        fors_indices[2 * pair + 1] = ((b1 & 0x0f) << 8) | b2;
    }
    let mut tree_be = [0u8; 8];
    tree_be[..7].copy_from_slice(&digest[21..28]);
    let tree_idx = u64::from_le_bytes(tree_be) & ((1u64 << SLH_TREE_BITS) - 1);
    let leaf_idx = u16::from_le_bytes([digest[28], digest[29]]) & ((1u16 << SLH_LEAF_BITS) - 1);
    SlhDigestParts { fors_indices, tree_idx, leaf_idx }
}

/// Hypertree address `(tree_l, kp_l)` of layer `l` for a digest.
pub fn ht_layer_addr(parts: &SlhDigestParts, layer: usize) -> (u64, u32) {
    let tree = parts.tree_idx >> (SLH_HP * layer);
    let kp = if layer == 0 {
        parts.leaf_idx as u32
    } else {
        ((parts.tree_idx >> (SLH_HP * (layer - 1))) & ((1 << SLH_HP) - 1)) as u32
    };
    (tree, kp)
}

/// Grind the per-layer counter until the layer message digits hit the target-sum slice.
pub fn grind_ht_ctr<H: PqHashSpec>(
    pk_seed: &[u8; N],
    adrs: &Adrs16,
    child_root: &[u8; N],
) -> (u32, [u8; WOTS_MSG_BYTES]) {
    for ctr in 0u32.. {
        let h = H::eval_ht_msg(pk_seed, adrs, child_root, ctr);
        if wots_digits_on_target(&msg_to_wots_digits(&h)) {
            return (ctr, h);
        }
    }
    unreachable!()
}

/// Compute one Hypertree subtree of height `h' = 11` and return `(root, auth_path)` for `target_leaf`.
fn subtree_root_and_auth<H: PqHashSpec>(
    sk_seed: &[u8; N],
    pk_seed: &[u8; N],
    layer: usize,
    tree: u64,
    target_leaf: Option<u32>,
) -> ([u8; N], [[u8; N]; SLH_HP]) {
    let num_leaves = 1usize << SLH_HP;
    let mut cur: Vec<[u8; N]> = (0..num_leaves)
        .map(|i| {
            crate::spec::xmss::wots_pk_gen::<H>(
                sk_seed,
                pk_seed,
                &WotsAddr { layer: layer as u8, tree, kp: i as u32 },
            )
        })
        .collect();
    let mut auth = [[0u8; N]; SLH_HP];
    let mut idx = target_leaf.unwrap_or(0) as usize;
    for h in 0..SLH_HP {
        if target_leaf.is_some() {
            auth[h] = cur[idx ^ 1];
            idx >>= 1;
        }
        let mut next = Vec::with_capacity(cur.len() / 2);
        for i in 0..(cur.len() / 2) {
            next.push(H::eval_h(
                pk_seed,
                &Adrs16::tree_addr(layer as u8, tree, (h + 1) as u8, i as u32),
                &cur[2 * i],
                &cur[2 * i + 1],
            ));
        }
        cur = next;
    }
    (cur[0], auth)
}

/// Compute one FORS tree of height `a = 12` and return `(root, sk_val, auth)`.
fn fors_tree_sign<H: PqHashSpec>(
    sk_seed: &[u8; N],
    pk_seed: &[u8; N],
    tree: u64,
    keypair: u32,
    tree_num: usize,
    target_leaf: usize,
) -> ([u8; N], ForsTreeSig) {
    let num_leaves = 1usize << SLH_A;
    let offset = (tree_num * num_leaves) as u32;
    let mut sk_val = [0u8; N];
    let mut cur = Vec::with_capacity(num_leaves);
    for i in 0..num_leaves {
        let gidx = offset + i as u32;
        let sk = H::eval_prf(pk_seed, sk_seed, &Adrs16::fors_prf(tree, keypair, gidx));
        if i == target_leaf {
            sk_val = sk;
        }
        cur.push(H::eval_f(pk_seed, &Adrs16::fors_tree(tree, keypair, 0, gidx), &sk));
    }
    let mut auth_path = [[0u8; N]; SLH_A];
    let mut local_idx = target_leaf;
    let mut level_offset = offset;
    for h in 0..SLH_A {
        auth_path[h] = cur[local_idx ^ 1];
        local_idx >>= 1;
        level_offset >>= 1;
        let mut next = Vec::with_capacity(cur.len() / 2);
        for i in 0..(cur.len() / 2) {
            next.push(H::eval_h(
                pk_seed,
                &Adrs16::fors_tree(tree, keypair, (h + 1) as u8, level_offset + i as u32),
                &cur[2 * i],
                &cur[2 * i + 1],
            ));
        }
        cur = next;
    }
    (cur[0], ForsTreeSig { sk: sk_val, auth_path })
}

#[derive(Clone)]
pub struct SlhDsaKeypair {
    pub sk_seed: [u8; N],
    pub pk: PublicKey,
}

impl core::fmt::Debug for SlhDsaKeypair {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SlhDsaKeypair")
            .field("pk", &self.pk)
            .field("sk_seed", &"<redacted>")
            .finish()
    }
}

impl SlhDsaKeypair {
    /// Full keygen (computes the top Hypertree layer `d - 1 = 5`).
    pub fn generate<H: PqHashSpec>(sk_seed: [u8; N], pk_seed: [u8; N]) -> Self {
        let (root, _) = subtree_root_and_auth::<H>(&sk_seed, &pk_seed, SLH_D - 1, 0, None);
        Self { sk_seed, pk: PublicKey { seed: pk_seed, root } }
    }

    /// Deterministic signing given `r_rand` (each Hypertree layer grinds its own `ctr_l`).
    pub fn sign<H: PqHashSpec>(
        &self,
        r_rand: [u8; N],
        msg_digest: [u8; 32],
    ) -> SlhDsaSignedMessage {
        let h_msg = H::eval_h_msg(&r_rand, &self.pk.seed, &self.pk.root, &msg_digest);
        let mut h30 = [0u8; 30];
        h30.copy_from_slice(&h_msg[..30]);
        let parts = unpack_slh_digest(&h30);

        let mut fors_roots = [[0u8; N]; SLH_K];
        let fors_sigs: [ForsTreeSig; SLH_K] = core::array::from_fn(|j| {
            let (root, sig) = fors_tree_sign::<H>(
                &self.sk_seed,
                &self.pk.seed,
                parts.tree_idx,
                parts.leaf_idx as u32,
                j,
                parts.fors_indices[j] as usize,
            );
            fors_roots[j] = root;
            sig
        });
        let fors_pk = H::eval_t_len(
            &self.pk.seed,
            &Adrs16::fors_roots(parts.tree_idx, parts.leaf_idx as u32),
            &fors_roots,
        );

        let mut cur_root = fors_pk;
        let ht_sigs: [HtLayerSig; SLH_D] = core::array::from_fn(|layer| {
            let (tree, kp) = ht_layer_addr(&parts, layer);
            let (ctr, msg18) =
                grind_ht_ctr::<H>(&self.pk.seed, &Adrs16::ht_msg(layer as u8, tree, kp), &cur_root);
            let wots_sig = wots_sign::<H>(
                &msg_to_wots_digits(&msg18),
                &self.sk_seed,
                &self.pk.seed,
                &WotsAddr { layer: layer as u8, tree, kp },
            );
            let (next_root, auth_path) =
                subtree_root_and_auth::<H>(&self.sk_seed, &self.pk.seed, layer, tree, Some(kp));
            cur_root = next_root;
            HtLayerSig { wots_sig, ctr, auth_path }
        });
        debug_assert_eq!(cur_root, self.pk.root);
        SlhDsaSignedMessage {
            pk: self.pk,
            msg_digest,
            sig: SlhDsaSignature { r_rand, fors_sigs, ht_sigs },
        }
    }
}

/// Verify an SLH-DSA-128s signature against `(pk, msg_digest)`.
pub fn slh_dsa_verify<H: PqHashSpec>(signed: &SlhDsaSignedMessage) -> bool {
    let h_msg =
        H::eval_h_msg(&signed.sig.r_rand, &signed.pk.seed, &signed.pk.root, &signed.msg_digest);
    let mut h30 = [0u8; 30];
    h30.copy_from_slice(&h_msg[..30]);
    let parts = unpack_slh_digest(&h30);

    let mut fors_roots = [[0u8; N]; SLH_K];
    for j in 0..SLH_K {
        let mut idx = ((j << SLH_A) as u32) + (parts.fors_indices[j] as u32);
        let mut node = H::eval_f(
            &signed.pk.seed,
            &Adrs16::fors_tree(parts.tree_idx, parts.leaf_idx as u32, 0, idx),
            &signed.sig.fors_sigs[j].sk,
        );
        for (h, sibling) in signed.sig.fors_sigs[j].auth_path.iter().enumerate() {
            let dir = idx & 1;
            let parent_idx = idx >> 1;
            let (left, right) = if dir == 0 { (&node, sibling) } else { (sibling, &node) };
            node = H::eval_h(
                &signed.pk.seed,
                &Adrs16::fors_tree(
                    parts.tree_idx,
                    parts.leaf_idx as u32,
                    (h + 1) as u8,
                    parent_idx,
                ),
                left,
                right,
            );
            idx = parent_idx;
        }
        fors_roots[j] = node;
    }
    let mut cur_node = H::eval_t_len(
        &signed.pk.seed,
        &Adrs16::fors_roots(parts.tree_idx, parts.leaf_idx as u32),
        &fors_roots,
    );

    for layer in 0..SLH_D {
        let layer_sig = &signed.sig.ht_sigs[layer];
        let (tree, kp) = ht_layer_addr(&parts, layer);
        let msg18 = H::eval_ht_msg(
            &signed.pk.seed,
            &Adrs16::ht_msg(layer as u8, tree, kp),
            &cur_node,
            layer_sig.ctr,
        );
        let digits = msg_to_wots_digits(&msg18);
        if !wots_digits_on_target(&digits) {
            return false;
        }
        let mut node = wots_pk_from_sig::<H>(
            &layer_sig.wots_sig,
            &digits,
            &signed.pk.seed,
            &WotsAddr { layer: layer as u8, tree, kp },
        );
        let mut idx = kp;
        for (h, sibling) in layer_sig.auth_path.iter().enumerate() {
            let dir = idx & 1;
            let parent_idx = idx >> 1;
            let (left, right) = if dir == 0 { (&node, sibling) } else { (sibling, &node) };
            node = H::eval_h(
                &signed.pk.seed,
                &Adrs16::tree_addr(layer as u8, tree, (h + 1) as u8, parent_idx),
                left,
                right,
            );
            idx = parent_idx;
        }
        cur_node = node;
    }
    cur_node == signed.pk.root
}

/// Fast synthetic SLH-DSA-128s signer for benchmarking (`O(k * a + d * h')` tree hashes).
///
/// Builds a valid random signature with a distinct public key `(pk_seed, pk_root)` without
/// computing full `2^11` Hypertree subtrees or `2^12` FORS subtrees:
/// 1. Compute one top-layer WOTS+C public key at `(layer = d - 1, tree = 0, kp = target_kp5)` and
///    climb `h' = 11` synthetic siblings to obtain `pk_root`.
/// 2. Grind `r_rand` (~`2^11 = 2048` trials) until `unpack_slh_digest(H_msg)` selects `target_kp5`
///    at the top Hypertree layer.
/// 3. Construct synthetic FORS paths (`14 x 12`) and lower Hypertree layers (`0..d-1`) along the
///    selected authentication paths, then sign the top layer using the pre-committed siblings.
pub fn fast_sign_synthetic_slh<H: PqHashSpec>(
    sk_seed: [u8; N],
    pk_seed: [u8; N],
    r_seed: [u8; N],
    msg_digest: [u8; 32],
    sibling_seed: [u8; N],
) -> SlhDsaSignedMessage {
    let top_layer = SLH_D - 1;
    let target_kp5 = (u32::from_le_bytes([r_seed[0], r_seed[1], 0, 0])) & ((1u32 << SLH_HP) - 1);

    // 1. Pre-commit top Hypertree layer (layer = 5, tree = 0, kp = target_kp5) -> pk_root.
    let top_leaf = crate::spec::xmss::wots_pk_gen::<H>(
        &sk_seed,
        &pk_seed,
        &WotsAddr { layer: top_layer as u8, tree: 0, kp: target_kp5 },
    );
    let mut top_auth = [[0u8; N]; SLH_HP];
    let mut node = top_leaf;
    let mut idx = target_kp5;
    for h in 0..SLH_HP {
        let sib_adrs = Adrs16::tree_addr(top_layer as u8, 0, h as u8, idx ^ 1);
        let sibling = H::eval_f(&pk_seed, &sib_adrs, &sibling_seed);
        top_auth[h] = sibling;
        let dir = idx & 1;
        let parent_idx = idx >> 1;
        let (left, right) = if dir == 0 { (&node, &sibling) } else { (&sibling, &node) };
        node = H::eval_h(
            &pk_seed,
            &Adrs16::tree_addr(top_layer as u8, 0, (h + 1) as u8, parent_idx),
            left,
            right,
        );
        idx = parent_idx;
    }
    let pk = PublicKey { seed: pk_seed, root: node };

    // 2. Grind `r_rand` until `ht_layer_addr(&parts, top_layer).1 == target_kp5`.
    let (r_rand, parts) = {
        let mut found = None;
        for ctr in 0u32.. {
            let mut material = [0u8; N + 4];
            material[..N].copy_from_slice(&r_seed);
            material[N..].copy_from_slice(&ctr.to_le_bytes());
            let derived = *blake3::hash(&material).as_bytes();
            let mut cand_r = [0u8; N];
            cand_r.copy_from_slice(&derived[..N]);
            let h_msg = H::eval_h_msg(&cand_r, &pk.seed, &pk.root, &msg_digest);
            let mut h30 = [0u8; 30];
            h30.copy_from_slice(&h_msg[..30]);
            let p = unpack_slh_digest(&h30);
            if ht_layer_addr(&p, top_layer).1 == target_kp5 {
                found = Some((cand_r, p));
                break;
            }
        }
        found.unwrap()
    };

    // 3. Synthetic FORS paths along the selected 14 indices.
    let mut fors_roots = [[0u8; N]; SLH_K];
    let fors_sigs: [ForsTreeSig; SLH_K] = core::array::from_fn(|j| {
        let mut gidx = ((j << SLH_A) as u32) + (parts.fors_indices[j] as u32);
        let sk = H::eval_prf(
            &pk.seed,
            &sk_seed,
            &Adrs16::fors_prf(parts.tree_idx, parts.leaf_idx as u32, gidx),
        );
        let mut cur = H::eval_f(
            &pk.seed,
            &Adrs16::fors_tree(parts.tree_idx, parts.leaf_idx as u32, 0, gidx),
            &sk,
        );
        let mut auth_path = [[0u8; N]; SLH_A];
        for h in 0..SLH_A {
            let sib_adrs =
                Adrs16::fors_tree(parts.tree_idx, parts.leaf_idx as u32, h as u8, gidx ^ 1);
            let sibling = H::eval_f(&pk.seed, &sib_adrs, &sibling_seed);
            auth_path[h] = sibling;
            let dir = gidx & 1;
            let parent_idx = gidx >> 1;
            let (left, right) = if dir == 0 { (&cur, &sibling) } else { (&sibling, &cur) };
            cur = H::eval_h(
                &pk.seed,
                &Adrs16::fors_tree(
                    parts.tree_idx,
                    parts.leaf_idx as u32,
                    (h + 1) as u8,
                    parent_idx,
                ),
                left,
                right,
            );
            gidx = parent_idx;
        }
        fors_roots[j] = cur;
        ForsTreeSig { sk, auth_path }
    });
    let fors_pk = H::eval_t_len(
        &pk.seed,
        &Adrs16::fors_roots(parts.tree_idx, parts.leaf_idx as u32),
        &fors_roots,
    );

    // 4. Synthetic Hypertree layers 0..top_layer, and pre-committed top_layer.
    let mut cur_root = fors_pk;
    let ht_sigs: [HtLayerSig; SLH_D] = core::array::from_fn(|layer| {
        let (tree, kp) = ht_layer_addr(&parts, layer);
        let (ctr, msg18) =
            grind_ht_ctr::<H>(&pk.seed, &Adrs16::ht_msg(layer as u8, tree, kp), &cur_root);
        let wots_sig = wots_sign::<H>(
            &msg_to_wots_digits(&msg18),
            &sk_seed,
            &pk.seed,
            &WotsAddr { layer: layer as u8, tree, kp },
        );
        if layer == top_layer {
            cur_root = pk.root;
            HtLayerSig { wots_sig, ctr, auth_path: top_auth }
        } else {
            let mut cur = crate::spec::xmss::wots_pk_gen::<H>(
                &sk_seed,
                &pk.seed,
                &WotsAddr { layer: layer as u8, tree, kp },
            );
            let mut auth_path = [[0u8; N]; SLH_HP];
            let mut lidx = kp;
            for h in 0..SLH_HP {
                let sib_adrs = Adrs16::tree_addr(layer as u8, tree, h as u8, lidx ^ 1);
                let sibling = H::eval_f(&pk.seed, &sib_adrs, &sibling_seed);
                auth_path[h] = sibling;
                let dir = lidx & 1;
                let parent_idx = lidx >> 1;
                let (left, right) = if dir == 0 { (&cur, &sibling) } else { (&sibling, &cur) };
                cur = H::eval_h(
                    &pk.seed,
                    &Adrs16::tree_addr(layer as u8, tree, (h + 1) as u8, parent_idx),
                    left,
                    right,
                );
                lidx = parent_idx;
            }
            cur_root = cur;
            HtLayerSig { wots_sig, ctr, auth_path }
        }
    });
    debug_assert_eq!(cur_root, pk.root);
    SlhDsaSignedMessage { pk, msg_digest, sig: SlhDsaSignature { r_rand, fors_sigs, ht_sigs } }
}

/// Number of 11-bit chunks needed to carry the tree index (compile-time sanity).
const _: () = assert!(SLH_TREE_CHUNKS * SLH_HP == SLH_TREE_BITS);
const _: () = assert!(SLH_TREE_BITS + SLH_LEAF_BITS + SLH_K * SLH_A <= 240);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::{blake3::Blake3Hash, keccak::KeccakShakeHash};

    #[test]
    fn fast_synthetic_slh_verifies_both_backends() {
        let sk = [11u8; N];
        let pk = [22u8; N];
        let r = [33u8; N];
        let msg = [44u8; 32];
        let sib = [55u8; N];
        let s_b3 = fast_sign_synthetic_slh::<Blake3Hash>(sk, pk, r, msg, sib);
        assert!(slh_dsa_verify::<Blake3Hash>(&s_b3));
        assert!(!slh_dsa_verify::<KeccakShakeHash>(&s_b3));
        let s_kk = fast_sign_synthetic_slh::<KeccakShakeHash>(sk, pk, r, msg, sib);
        assert!(slh_dsa_verify::<KeccakShakeHash>(&s_kk));
    }
}
