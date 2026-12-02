//! Proved list geometry shared by bounded verifier templates. Native witness
//! lengths choose values only; they never remove a circuit slot or binding.
use crate::{
    dsl::circuit::{Input, Variable as V},
    seal::config::EF,
};
use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32};

#[derive(Clone)]
pub struct Prefix {
    pub enabled: Vec<V>,
    pub length: V,
}
impl Prefix {
    pub fn new(actual: usize, capacity: usize) -> Result<Self, &'static str> {
        if actual > capacity {
            return Err("verifier list exceeds trusted capacity");
        }
        let enabled = (0..capacity)
            .map(|i| V::input_base(crate::seal::config::F::from_bool(i < actual)))
            .collect::<Vec<_>>();
        let mut previous = V::one();
        for &value in &enabled {
            // Each entry is zero or its predecessor. Starting from one
            // enforces both the boolean values and the prefix ordering.
            (value * (value - previous)).assert_zero();
            previous = value;
        }
        let length = enabled.iter().copied().sum();
        Ok(Self { enabled, length })
    }
    pub fn bind_length(&self, expected: V) {
        (self.length - expected).assert_zero();
    }
    pub fn padded(&self, capacity: usize) -> Result<Self, &'static str> {
        if capacity < self.enabled.len() {
            return Err("prefix padding capacity");
        }
        let mut enabled = self.enabled.clone();
        enabled.resize(capacity, V::zero());
        Ok(Self { enabled, length: self.length })
    }
}

pub fn select(enabled: V, yes: V, no: V) -> V {
    no + enabled * (yes - no)
}

pub fn is_zero(value: V) -> V {
    let zero = V::input_base(crate::seal::config::F::from_bool(value.value().is_zero()));
    let inverse = V::input(value.value().try_inverse().unwrap_or_else(EF::zero), Input::Private);
    (zero * (zero - V::one())).assert_zero();
    (value * zero).assert_zero();
    (value * inverse - V::one() + zero).assert_zero();
    zero
}

/// Exact nonnegative counts never aggregate through a single native-field
/// scalar. Each 16-bit limb is certified by the ordinary range provider.
#[derive(Clone, Debug)]
pub struct Counter {
    pub limbs: [V; 4],
    value: u64,
}
impl Counter {
    /// The caller certifies the limb in the relation that supplies it.
    pub(crate) fn certified_u16(limb: V, value: u16) -> Self {
        Self { limbs: [limb, V::zero(), V::zero(), V::zero()], value: u64::from(value) }
    }
}
pub struct IntegerRecorder {
    materialize: bool,
    ranges: crate::dsl::system::RecursionRangePool,
}
impl Default for IntegerRecorder {
    fn default() -> Self {
        Self::new(true)
    }
}
impl IntegerRecorder {
    pub fn new(materialize: bool) -> Self {
        Self { materialize, ranges: Default::default() }
    }

    pub fn materializes(&self) -> bool {
        self.materialize
    }

    pub fn range(&mut self, value: V, bits: usize) -> Result<(), &'static str> {
        if !(1..=16).contains(&bits) {
            return Err("counter limb bit width");
        }
        let literal = value.value();
        let limbs: &[crate::seal::config::F] = literal.as_base_slice();
        if self.materialize
            && (limbs[1..].iter().any(|v| *v != crate::seal::config::F::zero())
                || u64::from(limbs[0].as_canonical_u32()) >= 1u64 << bits)
        {
            return Err("counter limb range");
        }
        let literal = limbs[0].as_canonical_u32() & ((1u32 << bits) - 1);
        let lo = V::input_base(crate::seal::config::F::from_canonical_u8(literal as u8));
        self.bind_byte(lo, literal as u8);
        let hi = if bits > 8 {
            let high = (literal >> 8) as u8;
            let hi = V::input_base(crate::seal::config::F::from_canonical_u8(high));
            self.bind_byte(hi, high);
            hi
        } else {
            V::zero()
        };
        (value - lo - V::from_canonical_u32(256) * hi).assert_zero();
        if bits != 8 && bits != 16 {
            let byte = if bits < 8 { lo } else { hi };
            let shift = if bits < 8 { 8 - bits } else { 16 - bits };
            let scaled = byte * V::from_canonical_usize(1 << shift);
            let scaled_literal = if bits < 8 { literal << shift } else { (literal >> 8) << shift };
            self.bind_byte(scaled, scaled_literal as u8);
        }
        Ok(())
    }
    fn bind_byte(&mut self, byte: V, literal: u8) {
        if self.materialize {
            self.ranges.record_byte(literal);
        }
        crate::dsl::circuit::bind(
            crate::chips::interaction_registry::RANGE_CHECKER_SCHEMA,
            false,
            1,
            [byte, V::from_canonical_usize(8)],
        );
    }

    pub fn check(&mut self, limbs: [V; 4]) -> Result<Counter, &'static str> {
        let mut value = 0u64;
        for (i, &limb) in limbs.iter().enumerate() {
            self.range(limb, 16)?;
            let literal = limb.value();
            let base: &[crate::seal::config::F] = literal.as_base_slice();
            value |= u64::from(base[0].as_canonical_u32() & 65535) << (16 * i);
        }
        Ok(Counter { limbs, value })
    }
    pub fn input(&mut self, value: u64) -> Counter {
        let limbs = core::array::from_fn(|i| {
            V::input_base(crate::seal::config::F::from_canonical_u16((value >> (16 * i)) as u16))
        });
        self.check(limbs).expect("canonical u64 limbs")
    }
    pub fn attach(
        mut self,
        mut record: crate::chips::machine::VerifierRecord,
    ) -> crate::chips::machine::VerifierRecord {
        record.range.append(&mut self.ranges);
        record
    }
    pub fn add(&mut self, left: &Counter, right: &Counter) -> Result<Counter, &'static str> {
        let (sum, overflow) = left.value.overflowing_add(right.value);
        if overflow && self.materialize {
            return Err("counter overflow");
        }
        let result = self.input(sum);
        let mut carry = V::zero();
        let mut literal_carry = 0u64;
        for i in 0..4 {
            let a = left.value >> (16 * i) & 65535;
            let b = right.value >> (16 * i) & 65535;
            literal_carry = (a + b + literal_carry) >> 16;
            let next = V::input_base(crate::seal::config::F::from_canonical_u64(literal_carry));
            (next * (next - V::one())).assert_zero();
            (left.limbs[i] + right.limbs[i] + carry
                - result.limbs[i]
                - V::from_canonical_u32(65536) * next)
                .assert_zero();
            carry = next;
        }
        carry.assert_zero();
        Ok(result)
    }
    pub fn difference(&mut self, left: &Counter, right: &Counter) -> Result<Counter, &'static str> {
        let (difference, underflow) = left.value.overflowing_sub(right.value);
        if underflow && self.materialize {
            return Err("counter underflow");
        }
        let difference = self.input(difference);
        self.add(right, &difference)?.assert_equal(left);
        Ok(difference)
    }
    pub fn less_than(&mut self, left: &Counter, right: &Counter) -> Result<V, &'static str> {
        let lt = V::input_base(crate::seal::config::F::from_bool(left.value < right.value));
        let lower = Counter::select(lt, left, right);
        let upper = Counter::select(lt, right, left);
        let difference = self.difference(&upper, &lower)?;
        (lt * is_zero(difference.limbs.into_iter().sum())).assert_zero();
        Ok(lt)
    }
    pub fn power_of_two(&mut self, height: &Prefix) -> Result<Counter, &'static str> {
        if height.enabled.is_empty() {
            return Ok(Counter::constant(1));
        }
        if height.enabled.len() > 63 {
            return Err("integer power capacity");
        }
        let h = height.enabled.iter().filter(|v| !v.value().is_zero()).count();
        let result = self.input(1u64 << h);
        for limb in 0..4 {
            let expected = (0..=height.enabled.len())
                .map(|h| {
                    let selected = if h == 0 {
                        V::one() - height.enabled[0]
                    } else if h == height.enabled.len() {
                        height.enabled[h - 1]
                    } else {
                        height.enabled[h - 1] - height.enabled[h]
                    };
                    selected * V::from_canonical_u16(((1u64 << h) >> (16 * limb)) as u16)
                })
                .sum::<V>();
            (result.limbs[limb] - expected).assert_zero();
        }
        Ok(result)
    }
    pub fn multiply_small(
        &mut self,
        value: &Counter,
        factor: usize,
    ) -> Result<Counter, &'static str> {
        let mut result = Counter::constant(0);
        let mut power = value.clone();
        let bits = usize::BITS - factor.leading_zeros();
        for bit in 0..bits {
            if factor >> bit & 1 != 0 {
                result = self.add(&result, &power)?;
            }
            if bit + 1 < bits {
                power = self.add(&power, &power)?;
            }
        }
        Ok(result)
    }
    /// Canonical two-limb encoding of one base-field wire. The certified
    /// integer bound excludes an alias shifted by the field order and also
    /// forces extension limbs to zero. Used in manifest/statement hashes.
    pub fn encode_field(&mut self, value: V) -> Result<[V; 2], &'static str> {
        let integer = self.field_counter(value)?;
        Ok([integer.limbs[0], integer.limbs[1]])
    }
    pub fn field_counter(&mut self, value: V) -> Result<Counter, &'static str> {
        use p3_field::AbstractExtensionField;
        let literal = value.value();
        let limbs: &[crate::seal::config::F] = literal.as_base_slice();
        let integer = self.input(u64::from(limbs[0].as_canonical_u32()));
        self.bind_field(&integer, value)?;
        Ok(integer)
    }
    pub fn bind_field(&mut self, count: &Counter, value: V) -> Result<(), &'static str> {
        let limit = Counter::constant(u64::from(crate::seal::config::F::ORDER_U32) - 1);
        let _ = self.difference(&limit, count)?;
        count.limbs[2].assert_zero();
        count.limbs[3].assert_zero();
        (value - count.limbs[0] - V::from_canonical_u32(65536) * count.limbs[1]).assert_zero();
        Ok(())
    }
    pub fn bits(&mut self, value: &Counter, capacity: usize) -> Result<Vec<V>, &'static str> {
        if capacity > 64 {
            return Err("integer bit capacity");
        }
        let bits = (0..capacity)
            .map(|i| V::input_base(crate::seal::config::F::from_bool(value.value >> i & 1 != 0)))
            .collect::<Vec<_>>();
        for &bit in &bits {
            (bit * (bit - V::one())).assert_zero();
        }
        // Reconstruct separately within each limb. A single 31/32-bit field
        // equation would also admit the integer shifted by the field order.
        for limb in 0..4 {
            let reconstructed = (0..16)
                .filter_map(|bit| {
                    bits.get(16 * limb + bit).map(|&v| v * V::from_canonical_usize(1 << bit))
                })
                .sum::<V>();
            (value.limbs[limb] - reconstructed).assert_zero();
        }
        Ok(bits)
    }
}
impl Counter {
    pub(crate) fn one_hot<'a>(terms: impl Iterator<Item = (V, &'a Self)>) -> Self {
        let mut result = Self::constant(0);
        for (on, counter) in terms {
            for (sum, limb) in result.limbs.iter_mut().zip(counter.limbs) {
                *sum += on * limb;
            }
            if !on.value().is_zero() {
                result.value = counter.value;
            }
        }
        result
    }

    /// Select certified integers without reducing a full architectural u32
    /// through the native field (empty hint pointers may exceed its modulus).
    pub fn select(enabled: V, yes: &Self, no: &Self) -> Self {
        (enabled * (enabled - V::one())).assert_zero();
        Self {
            limbs: core::array::from_fn(|i| select(enabled, yes.limbs[i], no.limbs[i])),
            value: if enabled.value().is_zero() { no.value } else { yes.value },
        }
    }
    pub fn constant(value: u64) -> Self {
        Self {
            limbs: core::array::from_fn(|i| V::from_canonical_u16((value >> (16 * i)) as u16)),
            value,
        }
    }
    /// Witness metadata only. Relations between counts use their checked limbs.
    pub fn value(&self) -> u64 {
        self.value
    }
    pub fn assert_equal(&self, other: &Self) {
        for i in 0..4 {
            (self.limbs[i] - other.limbs[i]).assert_zero();
        }
    }
}
