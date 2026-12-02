use std::{
    fmt::{self, Debug},
    ops::{Deref, DerefMut},
};

use num::BigUint;
use serde::{de::DeserializeOwned, Serialize};

#[derive(Clone, Copy, Debug)]
pub struct Length<const N: usize>;

mod sealed {
    pub trait Length {}
    impl<const N: usize> Length for super::Length<N> {}
}

/// The array family for one column count. Only native arrays implement it,
/// so substituting a field element type preserves the column layout.
pub trait ArrayLength: sealed::Length + Copy + Debug {
    const LEN: usize;
    type Array<T>: AsRef<[T]> + AsMut<[T]> + IntoIterator<Item = T>;

    fn from_fn<T>(f: impl FnMut(usize) -> T) -> Self::Array<T>;
}

impl<const N: usize> ArrayLength for Length<N> {
    const LEN: usize = N;
    type Array<T> = [T; N];

    fn from_fn<T>(f: impl FnMut(usize) -> T) -> Self::Array<T> {
        std::array::from_fn(f)
    }
}

#[repr(transparent)]
pub struct FixedArray<T, N: ArrayLength>(N::Array<T>);

impl<T, const N: usize> FixedArray<T, Length<N>> {
    pub const fn from_array(array: [T; N]) -> Self {
        Self(array)
    }
}

impl<T, N: ArrayLength> Deref for FixedArray<T, N> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        self.0.as_ref()
    }
}

impl<T, N: ArrayLength> DerefMut for FixedArray<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.0.as_mut()
    }
}

impl<T: Debug, N: ArrayLength> Debug for FixedArray<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.as_ref().fmt(f)
    }
}

impl<T: Default, N: ArrayLength> Default for FixedArray<T, N> {
    fn default() -> Self {
        Self(N::from_fn(|_| T::default()))
    }
}

impl<T: Clone, N: ArrayLength> Clone for FixedArray<T, N> {
    fn clone(&self) -> Self {
        Self(N::from_fn(|i| self[i].clone()))
    }
}

impl<T: Copy, N: ArrayLength> Copy for FixedArray<T, N> where N::Array<T>: Copy {}

impl<T, N: ArrayLength> IntoIterator for FixedArray<T, N> {
    type Item = T;
    type IntoIter = <N::Array<T> as IntoIterator>::IntoIter;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a, T, N: ArrayLength> IntoIterator for &'a FixedArray<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T, N: ArrayLength> IntoIterator for &'a mut FixedArray<T, N> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<T, N: ArrayLength> FromIterator<T> for FixedArray<T, N> {
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> Self {
        let mut items = items.into_iter();
        let array = N::from_fn(|_| items.next().expect("too few elements for fixed array"));
        assert!(items.next().is_none(), "too many elements for fixed array");
        Self(array)
    }
}

pub trait FieldParameters:
    Send + Sync + Copy + 'static + Debug + Serialize + DeserializeOwned + Clone
{
    type Limbs: ArrayLength;
    type U16Limbs: ArrayLength;
    type U16Carries: ArrayLength;
    type AddWitness: ArrayLength;
    type WordsFieldElement: ArrayLength;
    type WordsCurvePoint: ArrayLength;

    const NB_LIMBS: usize = Self::Limbs::LEN;

    /// The bytes of the modulus in little-endian order.
    const MODULUS: &'static [u8];

    fn modulus() -> BigUint {
        BigUint::from_bytes_le(Self::MODULUS)
    }
}
