//! Canonical BLAKE2b compression rounds contract shared by guest ABI, VM runtime, AIR, and CUDA.

/// Maximum number of rounds accepted by one `BLAKE2B_ROUNDS` ECALL (a multiple of `ROUNDS_PER_ROW`).
pub const MAX_ROUNDS: u32 = 65_530;

/// Number of BLAKE2b rounds executed per `Blake2fRound` trace row (`K = 10`).
pub const ROUNDS_PER_ROW: usize = 10;

/// Maximum `round_blk` index (`10 * 6552 + 10 = 65530`).
pub const MAX_ROUND_BLK: u16 = 6_552;

/// Number of RV64 cells in state `v[16]` (128 bytes).
pub const STATE_WORDS: usize = 16;

/// Number of RV64 cells in message block `m[16]` (128 bytes).
pub const MSG_WORDS: usize = 16;

/// Number of RV64 cells in the contiguous `{v[16], m[16]}` guest buffer (256 bytes).
pub const TOTAL_WORDS: usize = STATE_WORDS + MSG_WORDS;

/// RFC 7693 / EIP-152 BLAKE2b message schedule (10-round period).
pub const SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

/// Indices `(a, b, c, d)` for the 8 `G` mixing calls per BLAKE2b round (4 column + 4 diagonal).
pub const G_INDICES: [(usize, usize, usize, usize); 8] = [
    (0, 4, 8, 12),
    (1, 5, 9, 13),
    (2, 6, 10, 14),
    (3, 7, 11, 15),
    (0, 5, 10, 15),
    (1, 6, 11, 12),
    (2, 7, 8, 13),
    (3, 4, 9, 14),
];

/// Single BLAKE2b `G` mixing function.
#[inline]
pub fn mix_g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

/// Execute one BLAKE2b round using `SIGMA[round_mod10]`.
#[inline]
pub fn compress_round(v: &mut [u64; 16], m: &[u64; 16], round_mod10: usize) {
    let s = &SIGMA[round_mod10 % 10];
    for (g_idx, &(a, b, c, d)) in G_INDICES.iter().enumerate() {
        mix_g(v, a, b, c, d, m[s[2 * g_idx]], m[s[2 * g_idx + 1]]);
    }
}

/// Execute `rounds` BLAKE2b rounds starting from `SIGMA[0]`.
#[inline]
pub fn compress_rounds(v: &mut [u64; 16], m: &[u64; 16], rounds: u32) {
    let mut r = 0u32;
    let mut mod10 = 0usize;
    while r < rounds {
        compress_round(v, m, mod10);
        r += 1;
        mod10 += 1;
        if mod10 == 10 {
            mod10 = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigma_rows_are_permutations() {
        for row in &SIGMA {
            let mut seen = [false; 16];
            for &idx in row {
                assert!(idx < 16 && !seen[idx]);
                seen[idx] = true;
            }
        }
    }

    #[test]
    fn rfc7693_abc_vector() {
        const IV: [u64; 8] = [
            0x6a09e667f3bcc908,
            0xbb67ae8584caa73b,
            0x3c6ef372fe94f82b,
            0xa54ff53a5f1d36f1,
            0x510e527fade682d1,
            0x9b05688c2b3e6c1f,
            0x1f83d9abfb41bd6b,
            0x5be0cd19137e2179,
        ];
        // BLAKE2b-512("abc")
        let mut h = IV;
        h[0] ^= 0x01010040;
        let mut m = [0u64; 16];
        m[0] = u64::from_le_bytes([b'a', b'b', b'c', 0, 0, 0, 0, 0]);
        let mut v = [0u64; 16];
        v[..8].copy_from_slice(&h);
        v[8..].copy_from_slice(&IV);
        v[12] ^= 3;
        v[14] ^= !0u64;
        compress_rounds(&mut v, &m, 12);
        let mut out = [0u8; 64];
        for j in 0..8 {
            let word = h[j] ^ v[j] ^ v[j + 8];
            out[j * 8..(j + 1) * 8].copy_from_slice(&word.to_le_bytes());
        }
        // RFC 7693 Appendix A: BLAKE2b-512("abc") starts with ba80a53f981c4d0d...
        assert_eq!(
            &out[..16],
            &[
                0xba, 0x80, 0xa5, 0x3f, 0x98, 0x1c, 0x4d, 0x0d, 0x6a, 0x27, 0x97, 0xb6, 0x9f, 0x12,
                0xf6, 0xe9
            ]
        );
    }
}
