//! XMSS-128 (`N = 16`, `w = 4` target-sum WOTS+C, `T_71`, Merkle tree height `h`) reference
//! keygen, sign, and verify.

use crate::{
    hash::PqHashSpec,
    spec::{
        wots::{msg_to_wots_digits, wots_digits_on_target, wots_pk_from_sig, wots_sign, WotsAddr},
        Adrs16, BatchEntry, PublicKey, N, WOTS_LEN, WOTS_MSG_BYTES,
    },
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct XmssSignature {
    pub leaf_idx: u32,
    pub r_rand: [u8; N],
    pub wots_sig: [[u8; N]; WOTS_LEN],
    pub auth_path: Vec<[u8; N]>,
}

#[derive(Clone, Debug)]
pub struct XmssSignedMessage {
    pub pk: PublicKey,
    pub msg_digest: [u8; 32],
    pub sig: XmssSignature,
}

impl XmssSignedMessage {
    pub fn entry(&self) -> BatchEntry {
        BatchEntry { pk: self.pk, msg_digest: self.msg_digest }
    }
}

/// Grind the public randomizer `r_rand` (starting from `seed`) until the `H_msg` digits of
/// `(r_rand, pk_seed, pk_root, msg_digest)` hit the target-sum slice. The expected number of
/// trials is at most `2^14` (`WOTS_MAX_GRIND_BITS`), each costing one BLAKE3 compression.
pub fn grind_r_rand<H: PqHashSpec>(
    seed: &[u8; N],
    pk_seed: &[u8; N],
    pk_root: &[u8; N],
    msg_digest: &[u8; 32],
) -> ([u8; N], [u8; WOTS_MSG_BYTES]) {
    for ctr in 0u32.. {
        let mut material = [0u8; N + 4];
        material[..N].copy_from_slice(seed);
        material[N..].copy_from_slice(&ctr.to_le_bytes());
        let derived = *blake3::hash(&material).as_bytes();
        let mut r_rand = [0u8; N];
        r_rand.copy_from_slice(&derived[..N]);
        let h_msg = H::eval_h_msg(&r_rand, pk_seed, pk_root, msg_digest);
        let mut msg18 = [0u8; WOTS_MSG_BYTES];
        msg18.copy_from_slice(&h_msg[..WOTS_MSG_BYTES]);
        if wots_digits_on_target(&msg_to_wots_digits(&msg18)) {
            return (r_rand, msg18);
        }
    }
    unreachable!()
}

/// Precomputed XMSS keypair (stores the Merkle tree for `O(1)` signing across indices).
#[derive(Clone)]
pub struct XmssKeypair {
    pub height: u8,
    pub sk_seed: [u8; N],
    pub pk: PublicKey,
    layers: Vec<Vec<[u8; N]>>,
}

impl core::fmt::Debug for XmssKeypair {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("XmssKeypair")
            .field("height", &self.height)
            .field("pk", &self.pk)
            .field("sk_seed", &"<redacted>")
            .finish()
    }
}

impl XmssKeypair {
    pub fn generate<H: PqHashSpec>(height: u8, sk_seed: [u8; N], pk_seed: [u8; N]) -> Self {
        assert!((1..=crate::spec::MAX_XMSS_HEIGHT).contains(&height), "XMSS height out of range");
        let num_leaves = 1usize << height;
        let mut layers = Vec::with_capacity(height as usize + 1);
        let leaves: Vec<[u8; N]> = (0..num_leaves)
            .map(|idx| wots_pk_gen::<H>(&sk_seed, &pk_seed, &WotsAddr::xmss(idx as u32)))
            .collect();
        layers.push(leaves);
        for h in 0..height as usize {
            let prev = &layers[h];
            let mut next = Vec::with_capacity(prev.len() / 2);
            for i in 0..(prev.len() / 2) {
                let adrs = Adrs16::tree_addr(0, 0, (h + 1) as u8, i as u32);
                next.push(H::eval_h(&pk_seed, &adrs, &prev[2 * i], &prev[2 * i + 1]));
            }
            layers.push(next);
        }
        let root = layers[height as usize][0];
        Self { height, sk_seed, pk: PublicKey { seed: pk_seed, root }, layers }
    }

    /// Sign a 32-byte message digest at leaf `leaf_idx`, grinding `r_rand` from `r_seed`.
    ///
    /// # Security
    /// XMSS is a stateful signature scheme: callers **must never** sign two different messages
    /// with the same `leaf_idx` under the same keypair, or the underlying one-time WOTS+C key
    /// security is compromised.
    pub fn sign<H: PqHashSpec>(
        &self,
        leaf_idx: u32,
        r_seed: [u8; N],
        msg_digest: [u8; 32],
    ) -> XmssSignedMessage {
        assert!((leaf_idx as usize) < (1usize << self.height));
        let (r_rand, msg18) = grind_r_rand::<H>(&r_seed, &self.pk.seed, &self.pk.root, &msg_digest);
        let digits = msg_to_wots_digits(&msg18);
        let wots_sig =
            wots_sign::<H>(&digits, &self.sk_seed, &self.pk.seed, &WotsAddr::xmss(leaf_idx));
        let mut auth_path = Vec::with_capacity(self.height as usize);
        let mut idx = leaf_idx as usize;
        for h in 0..self.height as usize {
            auth_path.push(self.layers[h][idx ^ 1]);
            idx >>= 1;
        }
        XmssSignedMessage {
            pk: self.pk,
            msg_digest,
            sig: XmssSignature { leaf_idx, r_rand, wots_sig, auth_path },
        }
    }
}

/// Public-key generation of one WOTS+C leaf.
pub fn wots_pk_gen<H: PqHashSpec>(
    sk_seed: &[u8; N],
    pk_seed: &[u8; N],
    addr: &WotsAddr,
) -> [u8; N] {
    let mut leaves = [[0u8; N]; WOTS_LEN];
    for i in 0..WOTS_LEN {
        let sk_i = H::eval_prf(
            pk_seed,
            sk_seed,
            &Adrs16::wots_prf(addr.layer, addr.tree, addr.kp, i as u8),
        );
        leaves[i] = crate::spec::wots::chain::<H>(pk_seed, addr, i as u8, 0, 3, &sk_i);
    }
    H::eval_t_len(pk_seed, &Adrs16::wots_pk(addr.layer, addr.tree, addr.kp), &leaves)
}

/// Fast synthetic single-leaf XMSS-128 signer for any height `1..=24` that builds a valid
/// Merkle root along the authentication path in `O(height)` hashes (benchmarking only).
pub fn fast_sign_synthetic<H: PqHashSpec>(
    height: u8,
    leaf_idx: u32,
    sk_seed: [u8; N],
    pk_seed: [u8; N],
    r_seed: [u8; N],
    msg_digest: [u8; 32],
    sibling_seed: [u8; N],
) -> XmssSignedMessage {
    assert!((1..=crate::spec::MAX_XMSS_HEIGHT).contains(&height));
    assert!((leaf_idx as usize) < (1usize << height));

    let leaf = wots_pk_gen::<H>(&sk_seed, &pk_seed, &WotsAddr::xmss(leaf_idx));
    let mut auth_path = Vec::with_capacity(height as usize);
    let mut node = leaf;
    let mut idx = leaf_idx;
    for h in 0..height as usize {
        let sib_adrs = Adrs16::tree_addr(0, 0, h as u8, idx ^ 1);
        let sibling = H::eval_f(&pk_seed, &sib_adrs, &sibling_seed);
        auth_path.push(sibling);
        let dir = idx & 1;
        let parent_idx = idx >> 1;
        let (left, right) = if dir == 0 { (&node, &sibling) } else { (&sibling, &node) };
        node =
            H::eval_h(&pk_seed, &Adrs16::tree_addr(0, 0, (h + 1) as u8, parent_idx), left, right);
        idx = parent_idx;
    }
    let pk = PublicKey { seed: pk_seed, root: node };
    let (r_rand, msg18) = grind_r_rand::<H>(&r_seed, &pk.seed, &pk.root, &msg_digest);
    let wots_sig =
        wots_sign::<H>(&msg_to_wots_digits(&msg18), &sk_seed, &pk.seed, &WotsAddr::xmss(leaf_idx));
    XmssSignedMessage {
        pk,
        msg_digest,
        sig: XmssSignature { leaf_idx, r_rand, wots_sig, auth_path },
    }
}

/// Verify an XMSS-128 signature against `(pk, msg_digest)` and the expected tree `height`.
pub fn xmss_verify<H: PqHashSpec>(height: u8, signed: &XmssSignedMessage) -> bool {
    if (crate::spec::Scheme::Xmss128 { height }).validate().is_err() {
        return false;
    }
    if signed.sig.auth_path.len() != height as usize {
        return false;
    }
    if (signed.sig.leaf_idx as usize) >= (1usize << height) {
        return false;
    }
    let h_msg =
        H::eval_h_msg(&signed.sig.r_rand, &signed.pk.seed, &signed.pk.root, &signed.msg_digest);
    let mut msg18 = [0u8; WOTS_MSG_BYTES];
    msg18.copy_from_slice(&h_msg[..WOTS_MSG_BYTES]);
    let digits = msg_to_wots_digits(&msg18);
    if !wots_digits_on_target(&digits) {
        return false;
    }
    let mut node = wots_pk_from_sig::<H>(
        &signed.sig.wots_sig,
        &digits,
        &signed.pk.seed,
        &WotsAddr::xmss(signed.sig.leaf_idx),
    );
    let mut idx = signed.sig.leaf_idx;
    for (h, sibling) in signed.sig.auth_path.iter().enumerate() {
        let dir = idx & 1;
        let parent_idx = idx >> 1;
        let (left, right) = if dir == 0 { (&node, sibling) } else { (sibling, &node) };
        node = H::eval_h(
            &signed.pk.seed,
            &Adrs16::tree_addr(0, 0, (h + 1) as u8, parent_idx),
            left,
            right,
        );
        idx = parent_idx;
    }
    node == signed.pk.root
}
