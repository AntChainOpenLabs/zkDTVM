//! Aligned RAM addresses store the low 16 address bits divided by eight as a 13-bit cell index.
//! Each relative cell adds eight bytes per step and propagates two boolean
//! carries. The consuming RAM lookups bind the resulting limbs to addresses.
//! A one-hot byte selector sums to the activity flag and vanishes on padding.

use super::*;

#[derive(AlignedBorrow, Debug)]
#[repr(C)]
pub(crate) struct Address<T, const N: usize> {
    pub quotient: T,
    pub upper: [T; 2],
    carry: [[T; 2]; N],
}

impl<T: AbstractField, const N: usize> Address<T, N> {
    pub fn cell<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, i: usize) -> [T; 3] {
        let mut offset = self.quotient.clone() * constant::<AB>(8) + constant::<AB>((i * 8) as u32);
        let [mut mid, mut hi] = self.upper.clone();
        if let Some(j) = i.checked_sub(1) {
            let [a, b] = self.carry[j].clone();
            offset = offset - constant::<AB>(65536) * a.clone();
            mid = mid + a - constant::<AB>(65536) * b.clone();
            hi = hi + b;
        }
        [offset, mid, hi]
    }
    pub fn eval<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB, active: T) {
        bit_range_precompute_lc(b, self.quotient.clone(), constant::<AB>(13));
        b.send(active);
        for flag in self.carry.iter().flatten() {
            boolean(b, flag.clone());
        }
    }
}

pub(super) fn boolean<AB: NativeAirBuilder>(b: &mut AB, flag: AB::VarMaybeExt) {
    b.assert_zero(flag.clone() * (flag - AB::one_maybe()));
}

pub(super) fn onehot<AB: NativeAirBuilder>(
    b: &mut AB,
    bits: &[AB::VarMaybeExt; 8],
    active: AB::VarMaybeExt,
) -> AB::VarMaybeExt {
    for f in bits {
        boolean(b, f.clone());
    }
    b.assert_eq(bits.iter().cloned().sum::<AB::VarMaybeExt>(), active);
    bits.iter().enumerate().map(|(i, f)| constant::<AB>(i as u32) * f.clone()).sum()
}

pub(super) fn byte_pair<AB: NativeAirBuilder>(
    b: &mut AB,
    x: AB::VarMaybeExt,
    y: AB::VarMaybeExt,
    live: AB::VarMaybeExt,
) {
    let d = b.lookup_denominator(
        constant::<AB>(::protocol::InteractionKind::Byte as u32),
        [
            constant::<AB>(rv64::ByteOpcode::U8Range as u32),
            AB::zero_maybe(),
            AB::zero_maybe(),
            x,
            y,
        ],
    );
    b.byte_lookup_opcodes(d, &[rv64::ByteOpcode::U8Range], live, true);
}

pub(super) fn packed<AB: NativeAirBuilder>(word: &[AB::VarMaybeExt; 8]) -> [AB::VarMaybeExt; 4] {
    core::array::from_fn(|i| word[2 * i].clone() + constant::<AB>(256) * word[2 * i + 1].clone())
}

impl<const N: usize> Address<F, N> {
    pub fn fill(&mut self, base: u64, bytes: &mut impl ByteRecord) {
        let lo = base as u16;
        self.quotient = F::from_canonical_u16(lo / 8);
        self.upper = limbs(base >> 16);
        for (i, cs) in self.carry.iter_mut().enumerate() {
            let (_, c0) = lo.overflowing_add(8 * (i as u16 + 1));
            let (_, c1) = ((base >> 16) as u16).overflowing_add(u16::from(c0));
            *cs = [F::from_bool(c0), F::from_bool(c1)];
        }
        bytes.add_bit_range_check(lo / 8, 13);
    }
}

pub(crate) fn check_span(address: u64, len: usize) -> Result<(), &'static str> {
    if len == 0
        || address < 32
        || address.checked_add(len as u64).is_none_or(|end| end > 1u64 << 48)
    {
        return Err("RV64 copy span outside RAM");
    }
    Ok(())
}
