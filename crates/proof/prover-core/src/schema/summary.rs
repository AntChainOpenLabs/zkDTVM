//! Canonical encoding for bounded protocol values.
use crate::protocol::{Challenge, Val};
use p3_field::{AbstractExtensionField, AbstractField, PrimeField32};

pub const ACCOUNT_COUNT: usize = 6;
/// Native and recursive consumers use this one field order. Each encoder must
/// preserve canonical integers and all five extension coefficients losslessly.
pub trait Encoder<I, B, E, T> {
    fn integer(&mut self, value: &I) -> [T; 4];
    fn base(&mut self, value: &B) -> Result<[T; 2], &'static str>;
    fn extension(&mut self, value: &E) -> Result<[[T; 2]; 5], &'static str>;
    fn digest_limb(&mut self, value: &B) -> Result<T, &'static str> {
        let [low, _] = self.base(value)?;
        Ok(low)
    }
}
pub struct NativeEncoder;
impl Encoder<u64, Val, Challenge, Val> for NativeEncoder {
    fn integer(&mut self, value: &u64) -> [Val; 4] {
        crate::schema::manifest::tree::integer(*value)
    }
    fn base(&mut self, value: &Val) -> Result<[Val; 2], &'static str> {
        let value = value.as_canonical_u32();
        Ok([Val::from_canonical_u16(value as u16), Val::from_canonical_u16((value >> 16) as u16)])
    }
    fn extension(&mut self, value: &Challenge) -> Result<[[Val; 2]; 5], &'static str> {
        let coefficients: &[Val] = value.as_base_slice();
        let mut words = [[Val::zero(); 2]; 5];
        for (output, input) in words.iter_mut().zip(coefficients) {
            *output = self.base(input)?;
        }
        Ok(words)
    }
    fn digest_limb(&mut self, value: &Val) -> Result<Val, &'static str> {
        u16::try_from(value.as_canonical_u32()).map_err(|_| "manifest digest limb")?;
        Ok(*value)
    }
}
