//! `w = 4` target-sum WOTS+C (`N = 16`, `L = 71` chains, `V = 73` verification steps).
//!
//! Every chain `i` hashes its signature value exactly `3 - d_i` times with `F`, where the
//! 2-bit digit `d_i` is extracted from the 18-byte message digest. The target-sum constraint
//! `sum_i (3 - d_i) = V` removes the classical WOTS+ checksum chains: a forger reusing chain
//! values of a known signature needs `d'_i <= d_i` for every `i`, and the target sum forces
//! `d' = d`. The legitimate message space is the slice `Omega(L, 4, V)` whose exact size is
//! certified by the dynamic program in `tests` below (`log2|Omega| >= 128.1`), leaving at most
//! `14` bits of grinding for the signer.

use crate::{
    hash::PqHashSpec,
    spec::{Adrs16, N, WOTS_MSG_BYTES, WOTS_W},
};

pub use crate::spec::{WOTS_LEN, WOTS_TARGET_STEPS};

/// Address context shared by every chain of one WOTS+C instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WotsAddr {
    pub layer: u8,
    pub tree: u64,
    pub kp: u32,
}

impl WotsAddr {
    pub const fn xmss(leaf_idx: u32) -> Self {
        Self { layer: 0, tree: 0, kp: leaf_idx }
    }
}

/// Decompose an 18-byte message digest into `71` little-endian 2-bit digits.
pub fn msg_to_wots_digits(msg: &[u8; WOTS_MSG_BYTES]) -> [u8; WOTS_LEN] {
    let mut digits = [0u8; WOTS_LEN];
    for (i, digit) in digits.iter_mut().enumerate() {
        *digit = (msg[i / 4] >> (2 * (i % 4))) & 0x03;
    }
    digits
}

/// Total `F` steps executed while verifying `digits` (constant `V` for accepted messages).
pub fn wots_step_sum(digits: &[u8; WOTS_LEN]) -> usize {
    digits.iter().map(|&d| (WOTS_W - 1) - d as usize).sum()
}

/// `true` iff `digits` lies in the target-sum slice `Omega(L, 4, V)`.
pub fn wots_digits_on_target(digits: &[u8; WOTS_LEN]) -> bool {
    digits.iter().all(|&d| d < WOTS_W as u8) && wots_step_sum(digits) == WOTS_TARGET_STEPS
}

/// `true` iff the 18-byte message digest lies on the target slice.
pub fn wots_msg_on_target(msg: &[u8; WOTS_MSG_BYTES]) -> bool {
    wots_digits_on_target(&msg_to_wots_digits(msg))
}

/// Apply the chaining function `steps` times starting at hash step `start`.
pub fn chain<H: PqHashSpec>(
    pk_seed: &[u8; N],
    addr: &WotsAddr,
    chain_idx: u8,
    start: u8,
    steps: u8,
    input: &[u8; N],
) -> [u8; N] {
    let mut tmp = *input;
    for s in start..(start + steps) {
        tmp = H::eval_f(
            pk_seed,
            &Adrs16::wots_hash(addr.layer, addr.tree, addr.kp, chain_idx, s),
            &tmp,
        );
    }
    tmp
}

/// Recover the WOTS+C public key (`T_71` of the chain tips) from a signature.
pub fn wots_pk_from_sig<H: PqHashSpec>(
    sig: &[[u8; N]; WOTS_LEN],
    digits: &[u8; WOTS_LEN],
    pk_seed: &[u8; N],
    addr: &WotsAddr,
) -> [u8; N] {
    let mut leaves = [[0u8; N]; WOTS_LEN];
    for i in 0..WOTS_LEN {
        let start = digits[i];
        leaves[i] = chain::<H>(pk_seed, addr, i as u8, start, (WOTS_W as u8 - 1) - start, &sig[i]);
    }
    H::eval_t_len(pk_seed, &Adrs16::wots_pk(addr.layer, addr.tree, addr.kp), &leaves)
}

/// Sign an 18-byte message digest whose digits already lie on the target slice.
pub fn wots_sign<H: PqHashSpec>(
    digits: &[u8; WOTS_LEN],
    sk_seed: &[u8; N],
    pk_seed: &[u8; N],
    addr: &WotsAddr,
) -> [[u8; N]; WOTS_LEN] {
    assert!(wots_digits_on_target(digits), "WOTS+C signing requires target-sum digits");
    let mut sig = [[0u8; N]; WOTS_LEN];
    for i in 0..WOTS_LEN {
        let sk_i = H::eval_prf(
            pk_seed,
            sk_seed,
            &Adrs16::wots_prf(addr.layer, addr.tree, addr.kp, i as u8),
        );
        sig[i] = chain::<H>(pk_seed, addr, i as u8, 0, digits[i], &sk_i);
    }
    sig
}

#[cfg(test)]
pub(crate) mod dp {
    //! Exact big-integer dynamic program for `C(L, V) = |{d in {0..3}^L : sum(3 - d_i) = V}|`.

    /// Minimal little-endian `u64`-limb unsigned integer (exact, no external crates).
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct BigUint(pub Vec<u64>);

    impl BigUint {
        pub fn zero() -> Self {
            Self(vec![0])
        }
        pub fn one() -> Self {
            Self(vec![1])
        }
        pub fn pow2(bits: usize) -> Self {
            let mut limbs = vec![0u64; bits / 64 + 1];
            limbs[bits / 64] = 1u64 << (bits % 64);
            Self(limbs)
        }
        pub fn add_assign(&mut self, other: &Self) {
            if self.0.len() < other.0.len() {
                self.0.resize(other.0.len(), 0);
            }
            let mut carry = 0u128;
            for (i, limb) in self.0.iter_mut().enumerate() {
                let sum =
                    u128::from(*limb) + u128::from(other.0.get(i).copied().unwrap_or(0)) + carry;
                *limb = sum as u64;
                carry = sum >> 64;
            }
            if carry != 0 {
                self.0.push(carry as u64);
            }
            self.trim();
        }
        pub fn mul(&self, other: &Self) -> Self {
            let mut out = vec![0u64; self.0.len() + other.0.len()];
            for (i, &a) in self.0.iter().enumerate() {
                let mut carry = 0u128;
                for (j, &b) in other.0.iter().enumerate() {
                    let cur = u128::from(a) * u128::from(b) + u128::from(out[i + j]) + carry;
                    out[i + j] = cur as u64;
                    carry = cur >> 64;
                }
                let mut k = i + other.0.len();
                while carry != 0 {
                    let cur = u128::from(out[k]) + carry;
                    out[k] = cur as u64;
                    carry = cur >> 64;
                    k += 1;
                }
            }
            let mut r = Self(out);
            r.trim();
            r
        }
        pub fn pow(&self, exp: usize) -> Self {
            let mut base = self.clone();
            let mut acc = Self::one();
            let mut e = exp;
            while e != 0 {
                if e & 1 == 1 {
                    acc = acc.mul(&base);
                }
                base = base.mul(&base);
                e >>= 1;
            }
            acc
        }
        pub fn bits(&self) -> usize {
            let top = *self.0.last().unwrap_or(&0);
            if top == 0 {
                0
            } else {
                64 * (self.0.len() - 1) + (64 - top.leading_zeros() as usize)
            }
        }
        /// `floor(log2(self) * 1000)` (exact lower bound via bit length and top limb).
        pub fn log2_millis(&self) -> u64 {
            let bits = self.bits();
            if bits == 0 {
                return 0;
            }
            // log2(x) = (bits - 1) + log2(x / 2^(bits-1)); approximate the mantissa
            // with the top 20 bits, which is exact enough for the 128.1 threshold check
            // because the threshold itself is verified exactly by `ge_pow2_tenths`.
            let top = self.0[self.0.len() - 1];
            let shift = bits - 64 * (self.0.len() - 1);
            let mantissa =
                if shift >= 20 { top >> (shift - 20) } else { top << (20 - shift) } & 0xfffff;
            let frac = (mantissa as f64 / 1048576.0).log2();
            ((bits - 1) as f64 * 1000.0 + frac * 1000.0) as u64
        }
        /// Exact test `self * 10 >= 2^(10 * bits + tenths)` for `log2(self) >= bits + tenths/10`.
        pub fn ge_pow2_tenths(&self, bits: usize, tenths: usize) -> bool {
            let powered = self.pow(10);
            let threshold = Self::pow2(10 * bits + tenths);
            powered >= threshold
        }
        fn trim(&mut self) {
            while self.0.len() > 1 && *self.0.last().unwrap() == 0 {
                self.0.pop();
            }
        }
    }

    impl PartialOrd for BigUint {
        fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for BigUint {
        fn cmp(&self, other: &Self) -> core::cmp::Ordering {
            let (a, b) = (self.bits(), other.bits());
            a.cmp(&b).then_with(|| {
                for i in (0..self.0.len().max(other.0.len())).rev() {
                    let x = self.0.get(i).copied().unwrap_or(0);
                    let y = other.0.get(i).copied().unwrap_or(0);
                    if x != y {
                        return x.cmp(&y);
                    }
                }
                core::cmp::Ordering::Equal
            })
        }
    }

    /// Exact `C(L, V)` by dynamic programming over the `L` digits.
    pub fn count_slice(l: usize, v: usize) -> BigUint {
        let mut dp = vec![BigUint::zero(); 3 * l + 1];
        dp[0] = BigUint::one();
        for _ in 0..l {
            let mut next = vec![BigUint::zero(); 3 * l + 1];
            for (s, c) in dp.iter().enumerate() {
                if *c == BigUint::zero() {
                    continue;
                }
                for step in 0..4 {
                    next[s + step].add_assign(c);
                }
            }
            dp = next;
        }
        dp.get(v).cloned().unwrap_or_else(BigUint::zero)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::WOTS_TARGET_DIGIT_SUM;

    /// Exact certificate: `log2|Omega(L, 4, V)| >= 128.1`, grinding `4^L / |Omega| <= 2^14`,
    /// and `V` is the smallest step budget satisfying both for `L = WOTS_LEN`.
    #[test]
    fn target_sum_slice_meets_128_bit_security() {
        let slice = dp::count_slice(WOTS_LEN, WOTS_TARGET_STEPS);
        assert!(
            slice.ge_pow2_tenths(128, 1),
            "Omega({WOTS_LEN}, 4, {WOTS_TARGET_STEPS}) = 2^{} < 2^128.1",
            slice.log2_millis()
        );
        // grinding bits = 2L - log2|Omega| <= 14  <=>  2^14 * |Omega| >= 4^L
        let grind_bound = dp::BigUint::pow2(14).mul(&slice);
        assert!(grind_bound >= dp::BigUint::pow2(2 * WOTS_LEN));
        // V is minimal: one step fewer loses the 128.1-bit margin.
        let smaller = dp::count_slice(WOTS_LEN, WOTS_TARGET_STEPS - 1);
        assert!(!smaller.ge_pow2_tenths(128, 1));
        // Sanity: the slice is non-empty and well below the full cube 4^L.
        assert!(slice >= dp::BigUint::pow2(128));
        assert!(slice < dp::BigUint::pow2(2 * WOTS_LEN));
    }

    #[test]
    fn digit_decomposition_and_target() {
        let mut msg = [0u8; WOTS_MSG_BYTES];
        // 73 steps over 71 chains: d=0 (3 steps), d=1 (2 steps), 68 x d=2 (1 step), d=3 (0 steps).
        for i in 0..WOTS_LEN {
            let d = match i {
                0 => 0,
                1 => 1,
                70 => 3,
                _ => 2,
            };
            msg[i / 4] |= d << (2 * (i % 4));
        }
        let digits = msg_to_wots_digits(&msg);
        assert_eq!(wots_step_sum(&digits), WOTS_TARGET_STEPS);
        assert!(wots_digits_on_target(&digits));
        assert!(wots_msg_on_target(&msg));
        // Signer grinding budget: a uniformly random digest hits the slice with probability
        // |Omega| / 4^L, i.e. at most 2^14 trials; the mean of sum(3 - d) is 1.5 * L.
        assert_eq!(WOTS_TARGET_DIGIT_SUM, 3 * WOTS_LEN - WOTS_TARGET_STEPS);
        // A digit sum one above the target is rejected.
        let mut off = digits;
        off[0] = 1;
        assert!(!wots_digits_on_target(&off));
    }
}
