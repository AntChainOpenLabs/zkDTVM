//! Resource admission for the nested collections in a compact recursion proof.
//!
//! WHIR exposes its proof through an associated Serde type. Wrapping its deserializer keeps
//! every nested sequence/map allocation bounded without copying or changing that wire type.
//! These are resource ceilings; the trusted machine/PCS enforce exact cryptographic shapes.
use serde::{
    de::{self, DeserializeSeed, EnumAccess, MapAccess, SeqAccess, VariantAccess, Visitor},
    Deserialize, Deserializer,
};
use std::{cell::Cell, fmt};

struct Limited<'a, T> {
    inner: T,
    remaining: &'a Cell<usize>,
    collection: usize,
}

impl<'a, T> Limited<'a, T> {
    fn wrap<U>(&self, inner: U) -> Limited<'a, U> {
        Limited { inner, remaining: self.remaining, collection: self.collection }
    }
}

pub(crate) fn deserialize_bounded<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    d: D,
    collection: usize,
    elements: usize,
) -> Result<T, D::Error> {
    T::deserialize(Limited { inner: d, remaining: &Cell::new(elements), collection })
}

fn charge<E: de::Error>(remaining: &Cell<usize>, collection: usize, count: usize) -> Result<(), E> {
    if count > collection || count > remaining.get() {
        return Err(E::custom("recursion proof collection exceeds decode resource limit"));
    }
    remaining.set(remaining.get() - count);
    Ok(())
}

macro_rules! forward_deserialize {
    ($($name:ident $(($($arg:ident: $ty:ty),*))?);* $(;)?) => {$ (
        fn $name<V: Visitor<'de>>(self, $($($arg: $ty,)*)? visitor: V) -> Result<V::Value, Self::Error> {
            let nested = self.wrap(visitor);
            self.inner.$name($($($arg,)*)? nested)
        }
    )*};
}

impl<'de, D: Deserializer<'de>> Deserializer<'de> for Limited<'_, D> {
    type Error = D::Error;
    forward_deserialize! {
        deserialize_any; deserialize_bool; deserialize_i8; deserialize_i16; deserialize_i32;
        deserialize_i64; deserialize_i128; deserialize_u8; deserialize_u16; deserialize_u32;
        deserialize_u64; deserialize_u128; deserialize_f32; deserialize_f64; deserialize_char;
        deserialize_str; deserialize_bytes;
        deserialize_option; deserialize_unit; deserialize_unit_struct(name: &'static str);
        deserialize_newtype_struct(name: &'static str); deserialize_seq;
        deserialize_tuple(len: usize); deserialize_tuple_struct(name: &'static str, len: usize);
        deserialize_map; deserialize_struct(name: &'static str, fields: &'static [&'static str]);
        deserialize_enum(name: &'static str, variants: &'static [&'static str]);
        deserialize_identifier; deserialize_ignored_any;
    }
    fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let nested = self.wrap(visitor);
        self.inner.deserialize_str(nested)
    }
    fn deserialize_byte_buf<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        let nested = self.wrap(visitor);
        self.inner.deserialize_bytes(nested)
    }
    fn is_human_readable(&self) -> bool {
        self.inner.is_human_readable()
    }
}

macro_rules! forward_visit {
    ($($method:ident($ty:ty));* $(;)?) => {$ (
        fn $method<E: de::Error>(self, value: $ty) -> Result<Self::Value, E> {
            self.inner.$method(value)
        }
    )*};
}

impl<'de, V: Visitor<'de>> Visitor<'de> for Limited<'_, V> {
    type Value = V::Value;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.expecting(f)
    }
    forward_visit! {
        visit_bool(bool); visit_i8(i8); visit_i16(i16); visit_i32(i32); visit_i64(i64); visit_i128(i128);
        visit_u8(u8); visit_u16(u16); visit_u32(u32); visit_u64(u64); visit_u128(u128);
        visit_f32(f32); visit_f64(f64); visit_char(char);
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        charge(self.remaining, self.collection, v.len())?;
        self.inner.visit_str(v)
    }
    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
        charge(self.remaining, self.collection, v.len())?;
        self.inner.visit_borrowed_str(v)
    }
    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        charge(self.remaining, self.collection, v.len())?;
        self.inner.visit_string(v)
    }
    fn visit_bytes<E: de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
        charge(self.remaining, self.collection, v.len())?;
        self.inner.visit_bytes(v)
    }
    fn visit_borrowed_bytes<E: de::Error>(self, v: &'de [u8]) -> Result<Self::Value, E> {
        charge(self.remaining, self.collection, v.len())?;
        self.inner.visit_borrowed_bytes(v)
    }
    fn visit_byte_buf<E: de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
        charge(self.remaining, self.collection, v.len())?;
        self.inner.visit_byte_buf(v)
    }
    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        self.inner.visit_unit()
    }
    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        self.inner.visit_none()
    }
    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        let nested = self.wrap(d);
        self.inner.visit_some(nested)
    }
    fn visit_newtype_struct<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        let nested = self.wrap(d);
        self.inner.visit_newtype_struct(nested)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        // Bincode provides the exact count before Serde reserves collection storage.
        charge(
            self.remaining,
            self.collection,
            seq.size_hint()
                .ok_or_else(|| de::Error::custom("recursion proof requires a counted sequence"))?,
        )?;
        let nested = self.wrap(seq);
        self.inner.visit_seq(nested)
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        charge(
            self.remaining,
            self.collection,
            map.size_hint()
                .ok_or_else(|| de::Error::custom("recursion proof requires a counted map"))?,
        )?;
        let nested = self.wrap(map);
        self.inner.visit_map(nested)
    }
    fn visit_enum<A: EnumAccess<'de>>(self, data: A) -> Result<Self::Value, A::Error> {
        let nested = self.wrap(data);
        self.inner.visit_enum(nested)
    }
}

impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for Limited<'_, S> {
    type Value = S::Value;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        let nested = self.wrap(d);
        self.inner.deserialize(nested)
    }
}
impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for Limited<'_, A> {
    type Error = A::Error;
    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, A::Error> {
        let nested = self.wrap(seed);
        self.inner.next_element_seed(nested)
    }
    fn size_hint(&self) -> Option<usize> {
        self.inner.size_hint()
    }
}
impl<'de, A: MapAccess<'de>> MapAccess<'de> for Limited<'_, A> {
    type Error = A::Error;
    fn next_key_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, A::Error> {
        let nested = self.wrap(seed);
        self.inner.next_key_seed(nested)
    }
    fn next_value_seed<T: DeserializeSeed<'de>>(&mut self, seed: T) -> Result<T::Value, A::Error> {
        let nested = self.wrap(seed);
        self.inner.next_value_seed(nested)
    }
    fn size_hint(&self) -> Option<usize> {
        self.inner.size_hint()
    }
}
impl<'de, 'a, A: EnumAccess<'de>> EnumAccess<'de> for Limited<'a, A> {
    type Error = A::Error;
    type Variant = Limited<'a, A::Variant>;
    fn variant_seed<T: DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> Result<(T::Value, Self::Variant), A::Error> {
        let (value, variant) = self.inner.variant_seed(Limited {
            inner: seed,
            remaining: self.remaining,
            collection: self.collection,
        })?;
        Ok((
            value,
            Limited { inner: variant, remaining: self.remaining, collection: self.collection },
        ))
    }
}
impl<'de, A: VariantAccess<'de>> VariantAccess<'de> for Limited<'_, A> {
    type Error = A::Error;
    fn unit_variant(self) -> Result<(), A::Error> {
        self.inner.unit_variant()
    }
    fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, seed: T) -> Result<T::Value, A::Error> {
        let nested = self.wrap(seed);
        self.inner.newtype_variant_seed(nested)
    }
    fn tuple_variant<V: Visitor<'de>>(self, len: usize, visitor: V) -> Result<V::Value, A::Error> {
        let nested = self.wrap(visitor);
        self.inner.tuple_variant(len, nested)
    }
    fn struct_variant<V: Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, A::Error> {
        let nested = self.wrap(visitor);
        self.inner.struct_variant(fields, nested)
    }
}
