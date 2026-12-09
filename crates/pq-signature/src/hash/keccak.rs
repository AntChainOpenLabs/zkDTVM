//! FIPS 202 SHAKE256 (`Keccak-f[1600]`) pluggable reference backend for the PQ signature schemes.
//!
//! The backend keeps the exact `Adrs16 || pk_seed` prefix convention of `Blake3Hash`, so the
//! signature specs (`spec/`) and every signature AIR chip are backend-agnostic:
//! - `F(pk_seed, adrs16, x)`            = `SHAKE256(adrs16 || pk_seed || x)`      (48 B)
//! - `H(pk_seed, adrs16, L, R)`         = `SHAKE256(adrs16 || pk_seed || L || R)`  (64 B)
//! - `H_msg(r, pk_seed, root, m)`       = `SHAKE256(DOMAIN_HMSG || pk_seed || r || root || m)` (96 B)
//! - `H_ht_msg(pk_seed, adrs16, root, ctr)` = `SHAKE256(adrs16 || pk_seed || root || ctr)` (36 B)
//!
//! All single-call primitives fit inside one 136-byte SHAKE256 rate block, so `emit_f` /
//! `emit_h` / `emit_h_msg` / `emit_ht_msg` each emit exactly one row-affine lookup onto the
//! `KECCAK_PERM_SCHEMA` permutation bus (`48 x u16` input limbs + `msg_len` + `16 x u16`
//! output limbs). The provider AIR (`KeccakPermAir`) is not part of this crate; the backend is a
//! reference implementation plus the AIR *front end* and is exercised by the unit tests only.

use p3_field::{AbstractField, PrimeField32};
use prover_core::ir::air::NativeAirBuilder;

use crate::{
    hash::{PqHashCircuit, PqHashSpec, DOMAIN_HMSG_PREFIX},
    spec::{Adrs16, N, SLH_M},
};

/// Isolated interaction bus kind for the `Keccak-f[1600]` permutation provider AIR.
pub const KECCAK_BUS_KIND: u32 = 91;
/// Schema ID for single-block SHAKE256 absorb + permute (`48 x u16` input limbs, `16 x u16` output).
pub const KECCAK_SHAKE256_SINGLE_SCHEMA: u32 = 1;

/// SHAKE256 rate in bytes (`(1600 - 512) / 8 = 136`).
pub const SHAKE256_RATE: usize = 136;
/// FIPS 202 domain-separation suffix for SHAKE128 / SHAKE256 (`0b1111` + pad10*1 start bit -> `0x1F`).
const SHAKE_PAD_SUFFIX: u8 = 0x1F;
/// Maximum payload carried by one single-block lookup (`48 x u16` limbs = 96 bytes).
pub const KECCAK_SINGLE_LIMBS: usize = 48;

/// Official Keccak-f[1600] 24 round constants (FIPS 202 Section 3.2.5).
const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808A,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808B,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008A,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000A,
    0x0000_0000_8000_808B,
    0x8000_0000_0000_008B,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800A,
    0x8000_0000_8000_000A,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// Keccak-f[1600] rho rotation offsets indexed by lane `x + 5 * y`.
const RHO: [u32; 25] =
    [0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14];

/// Keccak-f[1600] pi lane permutation: destination index for source lane `x + 5 * y`.
const PI: [usize; 25] =
    [0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4];

/// Standard 24-round `Keccak-f[1600]` permutation over 25 x 64-bit lanes.
pub fn keccak_f1600(state: &mut [u64; 25]) {
    for &rc in &RC {
        // Theta
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        let mut d = [0u64; 5];
        for x in 0..5 {
            d[x] = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
        }
        for y in 0..5 {
            for x in 0..5 {
                state[x + 5 * y] ^= d[x];
            }
        }

        // Rho and Pi
        let mut b = [0u64; 25];
        for i in 0..25 {
            b[PI[i]] = state[i].rotate_left(RHO[i]);
        }

        // Chi
        for y in 0..5 {
            let row = 5 * y;
            for x in 0..5 {
                state[row + x] = b[row + x] ^ ((!b[row + (x + 1) % 5]) & b[row + (x + 2) % 5]);
            }
        }

        // Iota
        state[0] ^= rc;
    }
}

/// Evaluate FIPS 202 `SHAKE256(parts[0] || parts[1] || ...)` into `out` (`out.len() <= 136`).
pub fn shake256_chunks(parts: &[&[u8]], out: &mut [u8]) {
    debug_assert!(out.len() <= SHAKE256_RATE);
    let mut state = [0u64; 25];
    let mut buf = [0u8; SHAKE256_RATE];
    let mut pos = 0usize;

    for &part in parts {
        let mut rem = part;
        while !rem.is_empty() {
            let take = (SHAKE256_RATE - pos).min(rem.len());
            buf[pos..pos + take].copy_from_slice(&rem[..take]);
            pos += take;
            rem = &rem[take..];
            if pos == SHAKE256_RATE {
                absorb_rate(&mut state, &buf);
                keccak_f1600(&mut state);
                buf.fill(0);
                pos = 0;
            }
        }
    }

    // FIPS 202 SHAKE padding: 0x1F at `pos`, and 0x80 at byte `RATE - 1`.
    buf[pos] ^= SHAKE_PAD_SUFFIX;
    buf[SHAKE256_RATE - 1] ^= 0x80;
    absorb_rate(&mut state, &buf);
    keccak_f1600(&mut state);

    // Squeeze up to `SHAKE256_RATE` bytes in little-endian lane order.
    let mut squeeze = [0u8; SHAKE256_RATE];
    for (i, lane) in state.iter().take(SHAKE256_RATE / 8).enumerate() {
        squeeze[8 * i..8 * (i + 1)].copy_from_slice(&lane.to_le_bytes());
    }
    out.copy_from_slice(&squeeze[..out.len()]);
}

#[inline]
fn absorb_rate(state: &mut [u64; 25], block: &[u8; SHAKE256_RATE]) {
    for (i, chunk) in block.chunks_exact(8).enumerate() {
        state[i] ^= u64::from_le_bytes(chunk.try_into().unwrap());
    }
}

/// Pluggable SHAKE256 (`Keccak-f[1600]`) hash backend for the zk-oriented XMSS/SLH-DSA variants
/// (not wire-interoperable with RFC 8391 or NIST FIPS 205).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeccakShakeHash;

#[inline]
fn prefixed(adrs: &Adrs16, pk_seed: &[u8; N]) -> ([u8; 32], usize) {
    let mut prefix = [0u8; 32];
    prefix[..16].copy_from_slice(&adrs.bytes);
    prefix[16..].copy_from_slice(pk_seed);
    (prefix, 32)
}

impl PqHashSpec for KeccakShakeHash {
    const HASH_ID: u8 = 2;
    const HASH_NAME: &'static str = "keccak-shake256";

    fn eval_f(pk_seed: &[u8; N], adrs: &Adrs16, x: &[u8; N]) -> [u8; N] {
        let (prefix, plen) = prefixed(adrs, pk_seed);
        let mut out = [0u8; N];
        shake256_chunks(&[&prefix[..plen], x], &mut out);
        out
    }

    fn eval_h(pk_seed: &[u8; N], adrs: &Adrs16, left: &[u8; N], right: &[u8; N]) -> [u8; N] {
        let (prefix, plen) = prefixed(adrs, pk_seed);
        let mut out = [0u8; N];
        shake256_chunks(&[&prefix[..plen], left, right], &mut out);
        out
    }

    fn eval_t_len(pk_seed: &[u8; N], adrs: &Adrs16, leaves: &[[u8; N]]) -> [u8; N] {
        let (prefix, plen) = prefixed(adrs, pk_seed);
        let mut parts: Vec<&[u8]> = Vec::with_capacity(1 + leaves.len());
        parts.push(&prefix[..plen]);
        for leaf in leaves {
            parts.push(leaf);
        }
        let mut out = [0u8; N];
        shake256_chunks(&parts, &mut out);
        out
    }

    fn eval_h_msg(
        r_rand: &[u8; N],
        pk_seed: &[u8; N],
        pk_root: &[u8; N],
        msg_digest: &[u8; 32],
    ) -> [u8; SLH_M] {
        let full = Self::eval_h_msg_full(r_rand, pk_seed, pk_root, msg_digest);
        let mut out = [0u8; SLH_M];
        out.copy_from_slice(&full[..SLH_M]);
        out
    }

    fn eval_h_msg_full(
        r_rand: &[u8; N],
        pk_seed: &[u8; N],
        pk_root: &[u8; N],
        msg_digest: &[u8; 32],
    ) -> [u8; 32] {
        let mut prefix = [0u8; 32];
        prefix[..16].copy_from_slice(&DOMAIN_HMSG_PREFIX);
        prefix[16..].copy_from_slice(pk_seed);
        let mut out = [0u8; 32];
        shake256_chunks(&[&prefix, r_rand, pk_root, msg_digest], &mut out);
        out
    }

    fn eval_ht_msg_full(
        pk_seed: &[u8; N],
        adrs: &Adrs16,
        child_root: &[u8; N],
        ctr: u32,
    ) -> [u8; 32] {
        let (prefix, plen) = prefixed(adrs, pk_seed);
        let mut out = [0u8; 32];
        shake256_chunks(&[&prefix[..plen], child_root, &ctr.to_le_bytes()], &mut out);
        out
    }

    fn eval_prf(pk_seed: &[u8; N], sk_seed: &[u8; N], adrs: &Adrs16) -> [u8; N] {
        Self::eval_f(pk_seed, adrs, sk_seed)
    }
}

/// Emit one single-block SHAKE256 lookup (`48 x u16` payload limbs + `msg_len` + `16 x u16` output).
fn emit_shake256_single<AB: NativeAirBuilder>(
    builder: &mut AB,
    active: AB::VarMaybeExt,
    msg_len_bytes: u32,
    input_limbs: &[AB::VarMaybeExt; KECCAK_SINGLE_LIMBS],
    out: &[AB::VarMaybeExt; 16],
) where
    AB::F: PrimeField32,
{
    let mut tuple: Vec<AB::VarMaybeExt> = Vec::with_capacity(66);
    tuple.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(KECCAK_SHAKE256_SINGLE_SCHEMA)));
    tuple.push(AB::VarMaybeExt::from(AB::F::from_canonical_u32(msg_len_bytes)));
    tuple.extend(input_limbs.iter().cloned());
    tuple.extend(out.iter().cloned());
    let denom = builder.lookup_denominator(
        AB::VarMaybeExt::from(AB::F::from_canonical_u32(KECCAK_BUS_KIND)),
        tuple,
    );
    builder.retain_precomputed(denom);
    builder.recv(active);
}

#[inline]
fn place<AB: NativeAirBuilder>(
    dst: &mut [AB::VarMaybeExt; KECCAK_SINGLE_LIMBS],
    offset: usize,
    src: &[AB::VarMaybeExt],
) {
    for (i, v) in src.iter().enumerate() {
        dst[offset + i] = v.clone();
    }
}

impl PqHashCircuit for KeccakShakeHash {
    // 1 schema + 1 msg_len + 48 input limbs + 16 output limbs = 66 fields.
    const HASH_MAX_BETA_POWER: usize = 66;

    fn emit_f<AB: NativeAirBuilder>(
        builder: &mut AB,
        active: AB::VarMaybeExt,
        pk_seed: &[AB::VarMaybeExt; 8],
        adrs: &[AB::VarMaybeExt; 8],
        x: &[AB::VarMaybeExt; 8],
        out: &[AB::VarMaybeExt; 8],
        out_hi: &[AB::VarMaybeExt; 8],
    ) where
        AB::F: PrimeField32,
    {
        let mut inp: [AB::VarMaybeExt; KECCAK_SINGLE_LIMBS] =
            core::array::from_fn(|_| AB::zero_maybe());
        place::<AB>(&mut inp, 0, adrs);
        place::<AB>(&mut inp, 8, pk_seed);
        place::<AB>(&mut inp, 16, x);
        let mut full: [AB::VarMaybeExt; 16] = core::array::from_fn(|_| AB::zero_maybe());
        full[..8].clone_from_slice(out);
        full[8..16].clone_from_slice(out_hi);
        emit_shake256_single(builder, active, 48, &inp, &full);
    }

    fn emit_h<AB: NativeAirBuilder>(
        builder: &mut AB,
        active: AB::VarMaybeExt,
        pk_seed: &[AB::VarMaybeExt; 8],
        adrs: &[AB::VarMaybeExt; 8],
        left: &[AB::VarMaybeExt; 8],
        right: &[AB::VarMaybeExt; 8],
        out: &[AB::VarMaybeExt; 8],
        out_hi: &[AB::VarMaybeExt; 8],
    ) where
        AB::F: PrimeField32,
    {
        let mut inp: [AB::VarMaybeExt; KECCAK_SINGLE_LIMBS] =
            core::array::from_fn(|_| AB::zero_maybe());
        place::<AB>(&mut inp, 0, adrs);
        place::<AB>(&mut inp, 8, pk_seed);
        place::<AB>(&mut inp, 16, left);
        place::<AB>(&mut inp, 24, right);
        let mut full: [AB::VarMaybeExt; 16] = core::array::from_fn(|_| AB::zero_maybe());
        full[..8].clone_from_slice(out);
        full[8..16].clone_from_slice(out_hi);
        emit_shake256_single(builder, active, 64, &inp, &full);
    }

    fn emit_h_msg<AB: NativeAirBuilder>(
        builder: &mut AB,
        active: AB::VarMaybeExt,
        r_rand: &[AB::VarMaybeExt; 8],
        pk_seed: &[AB::VarMaybeExt; 8],
        pk_root: &[AB::VarMaybeExt; 8],
        msg_digest: &[AB::VarMaybeExt; 16],
        out: &[AB::VarMaybeExt; 16],
    ) where
        AB::F: PrimeField32,
    {
        let pfx = crate::spec::bytes16_to_limbs(&DOMAIN_HMSG_PREFIX);
        let mut inp: [AB::VarMaybeExt; KECCAK_SINGLE_LIMBS] =
            core::array::from_fn(|_| AB::zero_maybe());
        for i in 0..8 {
            inp[i] = AB::VarMaybeExt::from(AB::F::from_canonical_u16(pfx[i]));
        }
        place::<AB>(&mut inp, 8, pk_seed);
        place::<AB>(&mut inp, 16, r_rand);
        place::<AB>(&mut inp, 24, pk_root);
        place::<AB>(&mut inp, 32, msg_digest);
        emit_shake256_single(builder, active, 96, &inp, out);
    }

    fn emit_ht_msg<AB: NativeAirBuilder>(
        builder: &mut AB,
        active: AB::VarMaybeExt,
        pk_seed: &[AB::VarMaybeExt; 8],
        adrs: &[AB::VarMaybeExt; 8],
        child_root: &[AB::VarMaybeExt; 8],
        ctr_lo: AB::VarMaybeExt,
        ctr_hi: AB::VarMaybeExt,
        out: &[AB::VarMaybeExt; 16],
    ) where
        AB::F: PrimeField32,
    {
        let mut inp: [AB::VarMaybeExt; KECCAK_SINGLE_LIMBS] =
            core::array::from_fn(|_| AB::zero_maybe());
        place::<AB>(&mut inp, 0, adrs);
        place::<AB>(&mut inp, 8, pk_seed);
        place::<AB>(&mut inp, 16, child_root);
        inp[24] = ctr_lo;
        inp[25] = ctr_hi;
        emit_shake256_single(builder, active, 36, &inp, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NIST FIPS 202 SHAKE256 test vector (empty message, first 32 bytes of output).
    #[test]
    fn shake256_empty_message_nist_vector() {
        let mut out = [0u8; 32];
        shake256_chunks(&[], &mut out);
        let expected: [u8; 32] = [
            0x46, 0xb9, 0xdd, 0x2b, 0x0b, 0xa8, 0x8d, 0x13, 0x23, 0x3b, 0x3f, 0xeb, 0x74, 0x3e,
            0xeb, 0x24, 0x3f, 0xcd, 0x52, 0xea, 0x62, 0xb8, 0x1b, 0x82, 0xb5, 0x0c, 0x27, 0x64,
            0x6e, 0xd5, 0x76, 0x2f,
        ];
        assert_eq!(out, expected);
        let mut abc = [0u8; 32];
        shake256_chunks(&[b"abc"], &mut abc);
        let expected_abc: [u8; 32] = [
            0x48, 0x33, 0x66, 0x60, 0x13, 0x60, 0xa8, 0x77, 0x1c, 0x68, 0x63, 0x08, 0x0c, 0xc4,
            0x11, 0x4d, 0x8d, 0xb4, 0x45, 0x30, 0xf8, 0xf1, 0xe1, 0xee, 0x4f, 0x94, 0xea, 0x37,
            0xe7, 0x8b, 0x57, 0x39,
        ];
        assert_eq!(abc, expected_abc);
    }

    #[test]
    fn keccak_backend_matches_prefix_convention() {
        let pk_seed = [3u8; N];
        let adrs = Adrs16::wots_hash(1, 7, 9, 4, 2);
        let x = [5u8; N];
        let mut msg = Vec::new();
        msg.extend_from_slice(&adrs.bytes);
        msg.extend_from_slice(&pk_seed);
        msg.extend_from_slice(&x);
        let mut expected = [0u8; N];
        shake256_chunks(&[&msg], &mut expected);
        assert_eq!(KeccakShakeHash::eval_f(&pk_seed, &adrs, &x), expected);
        let mut expected18 = [0u8; 18];
        let mut m2 = Vec::new();
        m2.extend_from_slice(&adrs.bytes);
        m2.extend_from_slice(&pk_seed);
        m2.extend_from_slice(&x);
        m2.extend_from_slice(&7u32.to_le_bytes());
        shake256_chunks(&[&m2], &mut expected18);
        assert_eq!(KeccakShakeHash::eval_ht_msg(&pk_seed, &adrs, &x, 7), expected18);
    }
}
