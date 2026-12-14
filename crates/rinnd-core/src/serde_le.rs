//! Serde helpers that store a numeric array as one little-endian byte string,
//! for `#[serde(with = "rinnd_core::serde_le")]` on large `Vec` fields.
//!
//! Serde writes a `Vec<f32>` as a sequence of numbers, which self-describing
//! formats such as MessagePack store with a type marker per element (a quarter
//! more bytes for `f32`) and encode one element at a time. A byte string is the
//! array's own bytes, in the same order on every platform.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use core::fmt;
use core::marker::PhantomData;
use serde::de::{Error, Visitor};
use serde::{Deserializer, Serializer};

/// A number stored as its little-endian bytes.
pub trait LeScalar: Copy {
    /// Bytes per value.
    const SIZE: usize;
    /// Write this value into `out` (`SIZE` bytes).
    fn write_le(self, out: &mut [u8]);
    /// Read a value from `bytes` (`SIZE` bytes).
    fn read_le(bytes: &[u8]) -> Self;
}

macro_rules! le_scalar {
    ($($ty:ty),*) => {$(
        impl LeScalar for $ty {
            const SIZE: usize = core::mem::size_of::<$ty>();

            #[inline(always)]
            fn write_le(self, out: &mut [u8]) {
                out.copy_from_slice(&self.to_le_bytes());
            }

            #[inline(always)]
            fn read_le(bytes: &[u8]) -> Self {
                <$ty>::from_le_bytes(bytes.try_into().expect("SIZE bytes"))
            }
        }
    )*};
}

le_scalar!(f32, i32, i8, u32, u64);

/// Serialize `values` as one byte string.
pub fn serialize<T: LeScalar, V: AsRef<[T]> + ?Sized, S: Serializer>(
    values: &V,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let values = values.as_ref();
    let mut bytes = Vec::with_capacity(values.len() * T::SIZE);
    bytes.resize(values.len() * T::SIZE, 0);
    for (out, &value) in bytes.chunks_exact_mut(T::SIZE).zip(values) {
        value.write_le(out);
    }
    serializer.serialize_bytes(&bytes)
}

/// Deserialize a byte string written by [`serialize`]; its length must be a
/// whole number of values.
pub fn deserialize<'de, T: LeScalar, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<T>, D::Error> {
    struct BytesVisitor<T>(PhantomData<T>);

    impl<'de, T: LeScalar> Visitor<'de> for BytesVisitor<T> {
        type Value = Vec<T>;

        fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
            write!(formatter, "a byte string of {}-byte little-endian values", T::SIZE)
        }

        fn visit_bytes<E: Error>(self, bytes: &[u8]) -> Result<Vec<T>, E> {
            if bytes.len() % T::SIZE != 0 {
                return Err(E::invalid_length(bytes.len(), &self));
            }
            Ok(bytes.chunks_exact(T::SIZE).map(T::read_le).collect())
        }
    }

    deserializer.deserialize_bytes(BytesVisitor(PhantomData))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Serialize, serde::Deserialize, PartialEq, Debug)]
    struct Arrays {
        #[serde(with = "super")]
        floats: Vec<f32>,
        #[serde(with = "super")]
        ints: Vec<i32>,
        #[serde(with = "super")]
        bytes: Vec<i8>,
    }

    #[test]
    fn arrays_round_trip_as_little_endian_bytes() {
        let arrays = Arrays {
            floats: vec![1.5, -0.0, f32::MIN_POSITIVE, f32::INFINITY, -3.25e7],
            ints: vec![0, -1, i32::MAX, i32::MIN, 7],
            bytes: vec![-128, -1, 0, 1, 127],
        };
        let encoded = rmp_serde::to_vec_named(&arrays).unwrap();
        let restored: Arrays = rmp_serde::from_slice(&encoded).unwrap();
        assert_eq!(restored, arrays);
        assert_eq!(restored.floats[1].to_bits(), (-0.0f32).to_bits());
        // Each array is its own bytes plus a short header, not a marker per value.
        assert!(encoded.len() < 5 * (4 + 4 + 1) + 64, "{}", encoded.len());
    }

    #[test]
    fn partial_values_are_rejected() {
        #[derive(serde::Serialize)]
        struct Raw<'a> {
            #[serde(with = "serde_bytes_slice")]
            floats: &'a [u8],
        }
        mod serde_bytes_slice {
            pub fn serialize<S: serde::Serializer>(bytes: &&[u8], serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_bytes(bytes)
            }
        }
        #[derive(serde::Deserialize, Debug)]
        struct Floats {
            #[allow(dead_code)]
            #[serde(with = "super")]
            floats: Vec<f32>,
        }
        let encoded = rmp_serde::to_vec_named(&Raw { floats: &[0; 6] }).unwrap();
        assert!(rmp_serde::from_slice::<Floats>(&encoded).is_err());
    }
}
