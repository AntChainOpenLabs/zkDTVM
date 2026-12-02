//! Little-endian fixed-width host arithmetic for the RV32 numeric precompiles.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FixedUint<const W: usize>(pub [u64; W]);

impl<const W: usize> FixedUint<W> {
    pub(crate) const ZERO: Self = Self([0; W]);
    pub(crate) const ONE: Self = Self::small(1);

    pub(crate) const fn small(low: u64) -> Self {
        let mut limbs = [0; W];
        limbs[0] = low;
        Self(limbs)
    }

    pub const fn from_le_bytes(bytes: &[u8]) -> Self {
        assert!(bytes.len() <= 8 * W);
        let mut limbs = [0; W];
        let mut i = 0;
        while i < bytes.len() {
            limbs[i / 8] |= (bytes[i] as u64) << (8 * (i % 8));
            i += 1;
        }
        Self(limbs)
    }

    pub fn from_words(words: &[u32]) -> Self {
        assert_eq!(words.len(), 2 * W);
        Self(std::array::from_fn(|i| u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32)))
    }

    pub fn write_words(self, words: &mut [u32]) {
        assert_eq!(words.len(), 2 * W);
        for (limb, words) in self.0.into_iter().zip(words.chunks_exact_mut(2)) {
            words[0] = limb as u32;
            words[1] = (limb >> 32) as u32;
        }
    }

    pub(crate) fn from_be_bytes(bytes: &[u8]) -> Self {
        assert!(bytes.len() <= 8 * W);
        let mut value = Self::ZERO;
        for (i, &byte) in bytes.iter().rev().enumerate() {
            value.0[i / 8] |= u64::from(byte) << (8 * (i % 8));
        }
        value
    }

    pub(crate) fn to_be_bytes(self, len: usize) -> Vec<u8> {
        (0..len).rev().map(|i| (self.0[i / 8] >> (8 * (i % 8))) as u8).collect()
    }

    pub(crate) fn cmp(&self, rhs: &Self) -> std::cmp::Ordering {
        self.0.iter().rev().cmp(rhs.0.iter().rev())
    }

    pub(crate) fn shift_right(self, bits: u32) -> Self {
        debug_assert!(bits < 64);
        if bits == 0 {
            return self;
        }
        Self(std::array::from_fn(|i| {
            (self.0[i] >> bits) | self.0.get(i + 1).map_or(0, |hi| hi << (64 - bits))
        }))
    }

    pub(crate) fn sub_small(self, rhs: u64) -> Self {
        let (value, borrow) = self.overflowing_sub(Self::small(rhs));
        assert_eq!(borrow, 0);
        value
    }

    pub(crate) fn pow_mod(self, exponent: Self, modulus: Self) -> Self {
        let mut value = Self::ONE;
        let Some(high) = exponent.0.iter().rposition(|&limb| limb != 0) else {
            return value;
        };
        let bits = 64 * (high + 1) - exponent.0[high].leading_zeros() as usize;
        let base = self.reduce(modulus);
        for i in (0..bits).rev() {
            value = value.mul_mod(value, modulus);
            if ((exponent.0[i / 64] >> (i % 64)) & 1) != 0 {
                value = value.mul_mod(base, modulus);
            }
        }
        value
    }

    fn overflowing_add(self, rhs: Self) -> (Self, u64) {
        let mut carry = 0;
        let sum = std::array::from_fn(|i| {
            let value = u128::from(self.0[i]) + u128::from(rhs.0[i]) + u128::from(carry);
            carry = (value >> 64) as u64;
            value as u64
        });
        (Self(sum), carry)
    }

    fn overflowing_sub(self, rhs: Self) -> (Self, u64) {
        let mut borrow = 0;
        let difference = std::array::from_fn(|i| {
            let value =
                (1u128 << 64) + u128::from(self.0[i]) - u128::from(rhs.0[i]) - u128::from(borrow);
            borrow = 1 - (value >> 64) as u64;
            value as u64
        });
        (Self(difference), borrow)
    }

    pub fn reduce(self, modulus: Self) -> Self {
        let mut limbs = self.0;
        divide(&mut limbs, 0, modulus.0, None);
        Self(limbs)
    }

    pub fn add_mod(self, rhs: Self, modulus: Self) -> Self {
        let (mut sum, carry) = self.overflowing_add(rhs);
        divide(&mut sum.0, carry, modulus.0, None);
        sum
    }

    /// Compute `(self + modulus - rhs) % modulus`, preserving the raw operands'
    /// underflow boundary before reducing.
    pub fn sub_mod(self, rhs: Self, modulus: Self) -> Self {
        let (sum, carry) = self.overflowing_add(modulus);
        let (mut difference, borrow) = sum.overflowing_sub(rhs);
        assert!(borrow <= carry, "negative modular difference with raw field operands");
        divide(&mut difference.0, carry - borrow, modulus.0, None);
        difference
    }

    /// Add raw operands and reduce only if the quotient fits in one bit.
    pub fn checked_add_mod_1bit(self, rhs: Self, modulus: Self) -> Option<Self> {
        let (sum, carry) = self.overflowing_add(rhs);
        Self::checked_reduce_1bit(sum, carry, modulus)
    }

    /// Subtract raw operands with a one-bit quotient after adding the modulus.
    pub fn checked_sub_mod_1bit(self, rhs: Self, modulus: Self) -> Option<Self> {
        let (sum, carry) = self.overflowing_add(modulus);
        let (difference, borrow) = sum.overflowing_sub(rhs);
        let high = carry.checked_sub(borrow)?;
        Self::checked_reduce_1bit(difference, high, modulus)
    }

    fn checked_reduce_1bit(value: Self, high: u64, modulus: Self) -> Option<Self> {
        let (remainder, subtract_borrow) = value.overflowing_sub(modulus);
        if high < subtract_borrow {
            Some(value)
        } else if high == subtract_borrow && remainder.cmp(&modulus).is_lt() {
            Some(remainder)
        } else {
            None
        }
    }

    pub fn mul_mod(self, rhs: Self, modulus: Self) -> Self {
        let mut wide = [[0u64; W]; 2];
        let words = wide.as_flattened_mut();
        for (i, &x) in self.0.iter().enumerate() {
            let mut carry = 0;
            for (dst, &y) in words[i..i + W].iter_mut().zip(&rhs.0) {
                let value = u128::from(x) * u128::from(y) + u128::from(*dst) + u128::from(carry);
                *dst = value as u64;
                carry = (value >> 64) as u64;
            }
            words[i + W] = carry;
        }
        divide(words, 0, modulus.0, None);
        Self(wide[0])
    }

    pub fn div_rem(mut self, denominator: Self) -> (Self, Self) {
        let mut quotient = [0; W];
        divide(&mut self.0, 0, denominator.0, Some(&mut quotient));
        (Self(quotient), self)
    }

    /// Divide a sum with one extra carry bit. The denominator is at least two,
    /// so the quotient and remainder each fit in W limbs.
    pub fn add_div_rem(self, rhs: Self, denominator: Self) -> (Self, Self) {
        let (mut sum, carry) = self.overflowing_add(rhs);
        let mut quotient = [0; W];
        divide(&mut sum.0, carry, denominator.0, Some(&mut quotient));
        (Self(quotient), sum)
    }
}

/// In-place normalized long division in base 2^64. `high` is the word just
/// above the slice. Each step cancels one quotient digit. Field operations
/// only request the remainder.
fn divide<const W: usize>(
    words: &mut [u64],
    mut high: u64,
    modulus: [u64; W],
    mut quotient_words: Option<&mut [u64; W]>,
) {
    let n = modulus.iter().rposition(|&x| x != 0).expect("zero modulus") + 1;
    let modulus = &modulus[..n];
    if high == 0
        && words[n..].iter().all(|&x| x == 0)
        && words[..n].iter().rev().cmp(modulus.iter().rev()).is_lt()
    {
        return;
    }
    if n == 1 {
        let divisor = u128::from(modulus[0]);
        let mut remainder = u128::from(high) % divisor;
        for (i, word) in words.iter_mut().enumerate().rev() {
            let numerator = (remainder << 64) | u128::from(*word);
            if let Some(out) = &mut quotient_words {
                out[i] = (numerator / divisor) as u64;
            }
            remainder = numerator % divisor;
            *word = 0;
        }
        words[0] = remainder as u64;
        return;
    }
    let shift = modulus[n - 1].leading_zeros();
    let mut normalized = [0u64; W];
    normalized[..n].copy_from_slice(modulus);
    let divisor = &mut normalized[..n];
    if shift != 0 {
        shift_left(divisor, shift);
        high = (high << shift) | shift_left(words, shift);
    }
    // A carry from adding two W-limb operands can supply one more
    // normalized quotient digit.
    let top = words.len() - n + 1;
    if high >= divisor[n - 1]
        && std::iter::once(&high).chain(words[top..].iter().rev()).cmp(divisor.iter().rev()).is_ge()
    {
        let mut borrow = false;
        for (word, &d) in
            words[top..].iter_mut().chain(std::iter::once(&mut high)).zip(divisor.iter())
        {
            let (difference, underflow) = word.overflowing_sub(d);
            let (difference, carry) = difference.overflowing_sub(u64::from(borrow));
            *word = difference;
            borrow = underflow || carry;
        }
        if let Some(out) = &mut quotient_words {
            out[top] = 1;
        }
    }
    let lead = u128::from(divisor[n - 1]);
    for i in (0..=words.len() - n).rev() {
        let digit = &mut words[i..i + n];
        // Cap the trial quotient at one word. The second divisor word reduces
        // the estimate to at most one above the true digit.
        let leading_words = (u128::from(high) << 64) | u128::from(digit[n - 1]);
        let mut quotient = (leading_words / lead).min(u128::from(u64::MAX));
        let mut remainder = leading_words - quotient * lead;
        while remainder <= u128::from(u64::MAX)
            && quotient * u128::from(divisor[n - 2])
                > ((remainder << 64) | u128::from(digit[n - 2]))
        {
            quotient -= 1;
            remainder += lead;
        }
        let mut borrow = 0;
        for (word, &d) in digit.iter_mut().zip(divisor.iter()) {
            let product = quotient * u128::from(d) + borrow;
            let (difference, underflow) = word.overflowing_sub(product as u64);
            *word = difference;
            borrow = (product >> 64) + u128::from(underflow);
        }
        if u128::from(high) < borrow {
            quotient -= 1;
            let mut carry = 0;
            for (word, &d) in digit.iter_mut().zip(divisor.iter()) {
                let sum = u128::from(*word) + u128::from(d) + carry;
                *word = sum as u64;
                carry = sum >> 64;
            }
        }
        if let Some(out) = &mut quotient_words {
            out[i] = quotient as u64;
        }
        high = digit[n - 1];
        if i != 0 {
            digit[n - 1] = 0;
        }
    }
    if shift != 0 {
        for i in 0..n - 1 {
            words[i] = (words[i] >> shift) | (words[i + 1] << (64 - shift));
        }
        words[n - 1] >>= shift;
    }
}

fn shift_left(words: &mut [u64], shift: u32) -> u64 {
    let mut carry = 0;
    for word in words {
        let next = *word >> (64 - shift);
        *word = (*word << shift) | carry;
        carry = next;
    }
    carry
}

#[cfg(test)]
mod tests {
    use super::FixedUint;
    use num::{BigUint, Integer};
    use rand::{rngs::StdRng, RngCore, SeedableRng};

    #[test]
    fn sum_division_writes_normalized_top_quotient_digit() {
        let half = FixedUint([0, 0, 0, 1 << 63]);
        assert_eq!(
            half.add_div_rem(half, FixedUint([0, 1, 0, 0])),
            (FixedUint([0, 0, 0, 1]), FixedUint::ZERO),
        );

        let max = FixedUint([u64::MAX; 2]);
        assert_eq!(
            max.add_div_rem(max, FixedUint([1, 1])),
            (FixedUint([u64::MAX - 1, 1]), FixedUint::ZERO),
        );
    }

    fn check<const W: usize>() {
        let number = |x: FixedUint<W>| {
            BigUint::from_bytes_le(&x.0.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>())
        };
        let mut rng = StdRng::seed_from_u64(W as u64);
        for width in 1..=W {
            for _ in 0..32 {
                let mut limbs = [0; W];
                limbs[..width].fill_with(|| rng.next_u64());
                limbs[width - 1] |= 2;
                let modulus = FixedUint(limbs);
                let a = FixedUint(std::array::from_fn(|_| rng.next_u64()));
                let b = FixedUint(std::array::from_fn(|_| rng.next_u64()));
                let (x, y, m) = (number(a), number(b), number(modulus));
                let sum = &x + &y;
                let (q, r) = a.div_rem(modulus);
                assert_eq!((number(q), number(r)), x.div_rem(&m));
                let (q, r) = a.add_div_rem(b, modulus);
                assert_eq!((number(q), number(r)), sum.div_rem(&m));
                assert_eq!(number(a.add_mod(b, modulus)), sum % &m);
                assert_eq!(number(a.mul_mod(b, modulus)), (&x * &y) % &m);
                assert_eq!(
                    number(a.sub_mod(b.reduce(modulus), modulus)),
                    (&x + &m - (&y % &m)) % &m,
                );
            }
        }
    }

    #[test]
    fn wide_arithmetic_matches_integer_oracle() {
        check::<4>();
        check::<6>();
    }
}
