// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

use std::{
    cmp::{
        Ordering,
        Reverse,
    },
    collections::Bound,
    fmt::Debug,
};

use bytes::{
    Bytes,
    BytesMut,
};
use tracing::instrument;

use crate::{
    encoding::simd::simd_compare_keys,
    infra::utils::{
        Deserializer,
        Serializer,
    },
};

pub const DEFAULT_NS: u64 = 0;

#[instrument]
pub fn map_key_bound(bound: Bound<KeyBytes>) -> Bound<Bytes> {
    match bound {
        | Bound::Included(x) => {
            let mem_key = x.serialize();
            Bound::Included(mem_key)
        },
        | Bound::Excluded(x) => {
            let mem_key = x.serialize();
            Bound::Excluded(mem_key)
        },
        | Bound::Unbounded => Bound::Unbounded,
    }
}

#[derive(Debug, Eq, Clone, Copy, PartialEq)]
pub struct Key<T: AsRef<[u8]>> {
    /// namespace
    ns: u64,
    /// the actual key
    key: T,
    /// timestamp
    ts: u128,
}

pub type KeyBytes = Key<Bytes>;

impl Key<Bytes> {
    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn new(ns: u64, key: Bytes, ts: u128) -> Self {
        Key { ns, key, ts }
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn set_key(&mut self, val: Bytes) {
        self.key = val;
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn key(&self) -> &Bytes {
        &self.key
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn key_len(&self) -> usize {
        self.key.as_ref().len()
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn raw_len(&self) -> usize {
        self.key.as_ref().len() + size_of::<u64>() + size_of::<u128>()
    }

    /// Exact length of the serialized form:
    /// `[ns:8 LE][user][inv_ts:16 BE]` (inv_ts = `u128::MAX - ts`, big-endian
    /// so lexicographic byte order matches `(ns, user, ts desc)`).
    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn serialized_len(&self) -> usize {
        size_of::<u64>() + self.key.as_ref().len() + size_of::<u128>()
    }

    /// Writes the serialized form into `dst`, which must be exactly
    /// [`Self::serialized_len`] bytes. The arena memtable serializes straight
    /// into its node region with this — no intermediate buffer.
    ///
    /// IMPORTANT: big-endian inv_ts so lexicographic byte comparison gives
    /// correct ordering.
    pub fn write_serialized(&self, dst: &mut [u8]) {
        let klen = self.key.as_ref().len();
        dst[0..8].copy_from_slice(&self.ns.to_le_bytes());
        dst[8..8 + klen].copy_from_slice(self.key.as_ref());
        dst[8 + klen..8 + klen + 16].copy_from_slice(&(u128::MAX - self.ts).to_be_bytes());
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn is_empty(&self) -> bool {
        self.key.as_ref().is_empty()
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn set_ts(&mut self, ts: u128) {
        self.ts = ts;
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn ts(&self) -> u128 {
        self.ts
    }

    /// Returns true if this is a "latest" pointer key (timestamp inverts to 0)
    pub fn is_pointer_key(&self) -> bool {
        self.ts == 0
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn set_ns(&mut self, ns: u64) {
        self.ns = ns;
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn ns(&self) -> u64 {
        self.ns
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn as_bytes(&self) -> Bytes {
        self.key.clone()
    }
}

impl Serializer for Key<Bytes> {
    #[instrument(level = "trace")]
    #[inline]
    fn serialize(&self) -> Bytes {
        let len = self.serialized_len();
        let mut bytes = BytesMut::with_capacity(len);
        bytes.resize(len, 0);
        self.write_serialized(&mut bytes);
        bytes.freeze()
    }
}

impl Deserializer for Key<Bytes> {
    #[instrument(level = "trace")]
    #[inline]
    fn deserialize(slice: Bytes) -> Self {
        let mut ns_arr = [0u8; 8];
        ns_arr.copy_from_slice(&slice[0..8]);

        let mut ts_arr = [0u8; 16];
        ts_arr.copy_from_slice(&slice[slice.len() - 16..]);

        KeyBytes {
            ns: u64::from_le_bytes(ns_arr),
            key: Bytes::copy_from_slice(&slice[8..slice.len() - 16]),
            // IMPORTANT: Use big-endian to match serialization
            ts: u128::MAX - u128::from_be_bytes(ts_arr),
        }
    }
}

impl<T: AsRef<[u8]>> AsRef<[u8]> for Key<T> {
    fn as_ref(&self) -> &[u8] {
        self.key.as_ref()
    }
}

impl Default for Key<Bytes> {
    fn default() -> Self {
        KeyBytes {
            ns: 0,
            key: Bytes::default(),
            ts: 0,
        }
    }
}

impl<T: AsRef<[u8]> + PartialOrd> PartialOrd for Key<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (self.ns, self.key.as_ref(), Reverse(self.ts)).partial_cmp(&(
            other.ns,
            other.key.as_ref(),
            Reverse(other.ts),
        ))
    }
}

impl<T: AsRef<[u8]> + Ord> Ord for Key<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.ns, self.key.as_ref(), Reverse(self.ts)).cmp(&(
            other.ns,
            other.key.as_ref(),
            Reverse(other.ts),
        ))
    }
}

impl Key<Bytes> {
    /// SIMD-optimized comparison for merge operations
    ///
    /// Uses SIMD instructions to accelerate key comparison when available.
    /// Falls back to standard comparison for small keys.
    #[inline]
    pub fn simd_cmp(&self, other: &Self) -> Ordering {
        // Must match the standard Ord implementation exactly
        // Standard: (self.ns, self.key.as_ref(), Reverse(self.ts))
        self.ns
            .cmp(&other.ns)
            .then_with(|| {
                // Use SIMD for key bytes comparison
                simd_compare_keys(self.key.as_ref(), other.key.as_ref())
            })
            .then_with(|| {
                // Reverse comparison for timestamp (like Reverse(self.ts))
                other.ts.cmp(&self.ts)
            })
    }
}

#[cfg(test)]
mod simd_tests {
    use super::*;

    #[test]
    fn test_simd_cmp_matches_ord() {
        use rand::Rng;
        let mut rng = rand::rng();

        // equal-length keys
        for _ in 0..100 {
            let ns1 = rng.random();
            let ns2 = rng.random();
            let ts1 = rng.random();
            let ts2 = rng.random();

            let len = rng.random_range(1..64);
            let mut key1_bytes = vec![0u8; len];
            let mut key2_bytes = vec![0u8; len];
            rng.fill(&mut key1_bytes[..]);
            rng.fill(&mut key2_bytes[..]);

            let key1 = KeyBytes::new(ns1, Bytes::from(key1_bytes), ts1);
            let key2 = KeyBytes::new(ns2, Bytes::from(key2_bytes), ts2);

            assert_eq!(
                key1.simd_cmp(&key2),
                key1.cmp(&key2),
                "SIMD and Ord mismatch (equal lengths)"
            );
        }

        // unequal-length user keys: the merge ordering path compares these
        // constantly, and a length-only shortcut here desyncs compactions
        for _ in 0..100 {
            let ns = rng.random();
            let ts = rng.random();
            let len1 = rng.random_range(0..64);
            let len2 = rng.random_range(0..64);
            let mut key1_bytes = vec![0u8; len1];
            let mut key2_bytes = vec![0u8; len2];
            rng.fill(&mut key1_bytes[..]);
            rng.fill(&mut key2_bytes[..]);

            let key1 = KeyBytes::new(ns, Bytes::from(key1_bytes), ts);
            let key2 = KeyBytes::new(ns, Bytes::from(key2_bytes), ts);

            assert_eq!(
                key1.simd_cmp(&key2),
                key1.cmp(&key2),
                "SIMD and Ord mismatch (lengths {len1} vs {len2})"
            );
        }
    }
}

impl From<Bytes> for Key<Bytes> {
    fn from(val: Bytes) -> Self {
        let mut ns_arr = [0u8; 8];
        ns_arr.copy_from_slice(&val[0..8]);

        let mut ts_arr = [0u8; 16];
        ts_arr.copy_from_slice(&val[val.len() - 16..]);

        Key {
            ns: u64::from_le_bytes(ns_arr),
            key: Bytes::copy_from_slice(&val[16..val.len() - 8]),
            // IMPORTANT: Use big-endian to match serialization
            ts: u128::MAX - u128::from_be_bytes(ts_arr),
        }
    }
}

#[derive(Debug, Eq, Clone, Copy, PartialEq)]
pub struct Value<T: AsRef<[u8]>> {
    pub ns: u64,
    pub value: T,
    pub tombstone: bool,
}

pub type ValueBytes = Value<Bytes>;

impl ValueBytes {
    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn new(ns: u64, val: Bytes) -> Self {
        ValueBytes {
            ns,
            value: val,
            tombstone: false,
        }
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn new_tombstone(ns: u64) -> Self {
        ValueBytes {
            ns,
            value: Bytes::new(),
            tombstone: true,
        }
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn is_tombstone(&self) -> bool {
        self.tombstone
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn set_ns(&mut self, ns: u64) {
        self.ns = ns
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn ns(&self) -> u64 {
        self.ns
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn from_slice(ns: u64, slice: &[u8]) -> Self {
        ValueBytes {
            ns,
            value: Bytes::copy_from_slice(slice),
            tombstone: false,
        }
    }

    /// Exact length of the serialized form:
    /// `[ns:8 LE][tombstone:1][value]`.
    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn serialized_len(&self) -> usize {
        size_of::<u64>() + 1 + self.value.as_ref().len()
    }

    /// Writes the serialized form into `dst`, which must be exactly
    /// [`Self::serialized_len`] bytes. The arena memtable serializes straight
    /// into its node region with this — no intermediate buffer.
    pub fn write_serialized(&self, dst: &mut [u8]) {
        dst[0..8].copy_from_slice(&self.ns.to_le_bytes());
        dst[8] = if self.tombstone { 1 } else { 0 };
        dst[9..].copy_from_slice(self.value.as_ref());
    }

    #[instrument(level = "trace")]
    pub fn deserialize(bytes: Bytes) -> Self {
        let mut ns_arr = [0u8; 8];
        ns_arr.copy_from_slice(&bytes[0..8]);

        let tombstone = bytes[8] != 0;

        ValueBytes {
            ns: u64::from_le_bytes(ns_arr),
            tombstone,
            value: bytes.slice(9..),
        }
    }

    #[instrument(level = "trace")]
    #[inline]
    pub fn serialize(&self) -> Bytes {
        // namespace + tombstone flag + payload
        let len = self.serialized_len();

        let mut buf = BytesMut::with_capacity(len);
        buf.resize(len, 0);
        self.write_serialized(&mut buf);

        buf.freeze()
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn as_bytes(&self) -> Bytes {
        self.value.clone()
    }
}

impl AsRef<[u8]> for ValueBytes {
    fn as_ref(&self) -> &[u8] {
        self.value.as_ref()
    }
}

impl Default for ValueBytes {
    fn default() -> Self {
        ValueBytes {
            ns: 0,
            value: Bytes::default(),
            tombstone: false,
        }
    }
}

impl<T: AsRef<[u8]> + PartialOrd> PartialOrd for Value<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        (self.ns, self.value.as_ref()).partial_cmp(&(other.ns, other.value.as_ref()))
    }
}

impl<T: AsRef<[u8]> + Ord> Ord for Value<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.ns, self.value.as_ref()).cmp(&(other.ns, other.value.as_ref()))
    }
}

impl From<Bytes> for Value<Bytes> {
    fn from(val: Bytes) -> Self {
        let mut ns_arr = [0u8; 8];
        ns_arr.copy_from_slice(&val[0..8]);

        let tombstone = val[8] != 0;

        Value {
            ns: u64::from_le_bytes(ns_arr),
            tombstone,
            value: Bytes::copy_from_slice(&val[9..]),
        }
    }
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use crate::{
        encoding::keypair::{
            KeyBytes,
            ValueBytes,
        },
        infra::utils::{
            Deserializer,
            Serializer,
        },
    };

    #[test]
    fn test_key_serialization() {
        let key = KeyBytes {
            ns: 0,
            key: Bytes::from("test"),
            ts: 0,
        };
        let memory_serialized = key.serialize();

        // 8 + 4 + 16
        // ns + payload + ts
        assert_eq!(memory_serialized.clone().len(), 28);

        let de_key = KeyBytes::deserialize(memory_serialized.clone());
        assert_eq!(key, de_key);
    }

    #[test]
    fn test_write_serialized_matches_serialize() {
        let key = KeyBytes::new(7, Bytes::from("some-user-key"), 123_456_789);
        let mut buf = vec![0u8; key.serialized_len()];
        key.write_serialized(&mut buf);
        assert_eq!(buf.as_slice(), &key.serialize()[..]);

        let val = ValueBytes::new(9, Bytes::from("some-value"));
        let mut vbuf = vec![0u8; val.serialized_len()];
        val.write_serialized(&mut vbuf);
        assert_eq!(vbuf.as_slice(), &val.serialize()[..]);

        let tomb = ValueBytes::new_tombstone(3);
        let mut tbuf = vec![0u8; tomb.serialized_len()];
        tomb.write_serialized(&mut tbuf);
        assert_eq!(tbuf.as_slice(), &tomb.serialize()[..]);
    }

    #[test]
    fn test_value_serialization() {
        let val = ValueBytes::new(0, Bytes::from("test-value"));
        let serialized = val.serialize();
        // namespace (8) + tombstone flag (1) + value (10) = 19
        assert_eq!(serialized.len(), 19);

        let de_val = ValueBytes::deserialize(serialized);
        assert_eq!(val, de_val);
    }

    #[test]
    fn test_key_ordering_by_namespace() {
        let key1 = KeyBytes::new(0, Bytes::from("key"), 100);
        let key2 = KeyBytes::new(1, Bytes::from("key"), 100);

        assert!(key1 < key2, "keys should be ordered by namespace first");
    }

    #[test]
    fn test_key_ordering_by_key_bytes() {
        let key1 = KeyBytes::new(0, Bytes::from("aaa"), 100);
        let key2 = KeyBytes::new(0, Bytes::from("bbb"), 100);

        assert!(
            key1 < key2,
            "keys in same namespace should be ordered by key bytes"
        );
    }

    #[test]
    fn test_key_ordering_by_timestamp() {
        let key1 = KeyBytes::new(0, Bytes::from("key"), 200);
        let key2 = KeyBytes::new(0, Bytes::from("key"), 100);

        // with same ns and key, newer timestamp (200) should come first
        // (Reverse ordering)
        assert!(
            key1 < key2,
            "keys with same ns and key should be ordered by timestamp in reverse"
        );
    }

    #[test]
    fn test_key_ordering_complex() {
        // test full ordering: ns, then key, then reverse timestamp
        let mut keys = [
            KeyBytes::new(1, Bytes::from("zzz"), 100),
            KeyBytes::new(0, Bytes::from("bbb"), 100),
            KeyBytes::new(0, Bytes::from("aaa"), 200),
            KeyBytes::new(0, Bytes::from("aaa"), 100),
            KeyBytes::new(1, Bytes::from("aaa"), 100),
        ];

        keys.sort();

        // expected order:
        // (0, aaa, 200) - ns=0, key=aaa, newest timestamp
        // (0, aaa, 100) - ns=0, key=aaa, older timestamp
        // (0, bbb, 100) - ns=0, key=bbb
        // (1, aaa, 100) - ns=1, key=aaa
        // (1, zzz, 100) - ns=1, key=zzz

        assert_eq!(keys[0].ns(), 0);
        assert_eq!(keys[0].as_bytes(), Bytes::from("aaa"));
        assert_eq!(keys[0].ts(), 200);

        assert_eq!(keys[1].ns(), 0);
        assert_eq!(keys[1].as_bytes(), Bytes::from("aaa"));
        assert_eq!(keys[1].ts(), 100);

        assert_eq!(keys[2].ns(), 0);
        assert_eq!(keys[2].as_bytes(), Bytes::from("bbb"));

        assert_eq!(keys[3].ns(), 1);
        assert_eq!(keys[3].as_bytes(), Bytes::from("aaa"));

        assert_eq!(keys[4].ns(), 1);
        assert_eq!(keys[4].as_bytes(), Bytes::from("zzz"));
    }

    #[test]
    fn test_key_empty() {
        let key = KeyBytes::new(0, Bytes::new(), 0);
        assert!(key.is_empty());
        assert_eq!(key.key_len(), 0);

        let serialized = key.serialize();
        let deserialized = KeyBytes::deserialize(serialized);
        assert!(deserialized.is_empty());
    }

    #[test]
    fn test_key_large() {
        let large_key = vec![b'k'; 10000];
        let key = KeyBytes::new(0, Bytes::from(large_key.clone()), 999999);

        assert_eq!(key.key_len(), 10000);
        assert_eq!(key.raw_len(), 10000 + size_of::<u64>() + size_of::<u128>());

        let serialized = key.serialize();
        let deserialized = KeyBytes::deserialize(serialized);

        assert_eq!(deserialized.key_len(), 10000);
        assert_eq!(deserialized.as_bytes().len(), 10000);
    }

    #[test]
    fn test_value_empty() {
        let val = ValueBytes::new(0, Bytes::new());
        assert_eq!(val.as_bytes().len(), 0);

        let serialized = val.serialize();
        let deserialized = ValueBytes::deserialize(serialized);
        assert_eq!(deserialized.as_bytes().len(), 0);
    }

    #[test]
    fn test_value_large() {
        let large_value = vec![b'v'; 100000];
        let val = ValueBytes::new(42, Bytes::from(large_value.clone()));

        assert_eq!(val.as_bytes().len(), 100000);

        let serialized = val.serialize();
        let deserialized = ValueBytes::deserialize(serialized);

        assert_eq!(deserialized.ns(), 42);
        assert_eq!(deserialized.as_bytes().len(), 100000);
    }

    #[test]
    fn test_key_default() {
        let key = KeyBytes::default();
        assert_eq!(key.ns(), 0);
        assert_eq!(key.ts(), 0);
        assert!(key.is_empty());
    }

    #[test]
    fn test_value_default() {
        let val = ValueBytes::default();
        assert_eq!(val.ns(), 0);
        assert_eq!(val.as_bytes().len(), 0);
    }

    #[test]
    fn test_key_setters() {
        let mut key = KeyBytes::new(0, Bytes::from("original"), 100);

        key.set_ns(5);
        assert_eq!(key.ns(), 5);

        key.set_ts(200);
        assert_eq!(key.ts(), 200);

        key.set_key(Bytes::from("modified"));
        assert_eq!(key.as_bytes(), Bytes::from("modified"));
    }

    #[test]
    fn test_value_setters() {
        let mut val = ValueBytes::new(0, Bytes::from("original"));

        val.set_ns(10);
        assert_eq!(val.ns(), 10);
    }

    #[test]
    fn test_value_from_slice() {
        let data = b"test data";
        let val = ValueBytes::from_slice(3, data);

        assert_eq!(val.ns(), 3);
        assert_eq!(val.as_bytes(), Bytes::from(&data[..]));
    }

    #[test]
    fn test_value_ordering() {
        let val1 = ValueBytes::new(0, Bytes::from("aaa"));
        let val2 = ValueBytes::new(0, Bytes::from("bbb"));
        let val3 = ValueBytes::new(1, Bytes::from("aaa"));

        assert!(
            val1 < val2,
            "values should be ordered by value bytes in same namespace"
        );
        assert!(val1 < val3, "values should be ordered by namespace first");
        assert!(val2 < val3, "namespace ordering should take precedence");
    }

    #[test]
    fn test_map_key_bound() {
        use std::collections::Bound;

        use crate::encoding::keypair::map_key_bound;

        let key = KeyBytes::new(0, Bytes::from("test"), 100);
        let bound = Bound::Included(key.clone());
        let mapped = map_key_bound(bound);

        match mapped {
            | Bound::Included(bytes) => {
                let deserialized = KeyBytes::deserialize(bytes);
                assert_eq!(deserialized, key);
            },
            | _ => panic!("expected Included bound"),
        }

        let bound = Bound::Excluded(key.clone());
        let mapped = map_key_bound(bound);
        match mapped {
            | Bound::Excluded(_) => {},
            | _ => panic!("expected Excluded bound"),
        }

        let bound: Bound<KeyBytes> = Bound::Unbounded;
        let mapped = map_key_bound(bound);
        match mapped {
            | Bound::Unbounded => {},
            | _ => panic!("expected Unbounded bound"),
        }
    }

    #[test]
    fn test_timestamp_boundary_values() {
        // test with u128::MAX timestamp
        let key_max = KeyBytes::new(0, Bytes::from("key"), u128::MAX);
        let serialized = key_max.serialize();
        let deserialized = KeyBytes::deserialize(serialized);
        assert_eq!(deserialized.ts(), u128::MAX);

        // test with 0 timestamp
        let key_zero = KeyBytes::new(0, Bytes::from("key"), 0);
        let serialized = key_zero.serialize();
        let deserialized = KeyBytes::deserialize(serialized);
        assert_eq!(deserialized.ts(), 0);
    }

    #[test]
    fn test_namespace_boundary_values() {
        // test with u64::MAX namespace
        let key = KeyBytes::new(u64::MAX, Bytes::from("key"), 100);
        let serialized = key.serialize();
        let deserialized = KeyBytes::deserialize(serialized);
        assert_eq!(deserialized.ns(), u64::MAX);

        let val = ValueBytes::new(u64::MAX, Bytes::from("value"));
        let serialized = val.serialize();
        let deserialized = ValueBytes::deserialize(serialized);
        assert_eq!(deserialized.ns(), u64::MAX);
    }

    #[test]
    fn test_tombstone_creation() {
        let tombstone = ValueBytes::new_tombstone(42);
        assert!(tombstone.is_tombstone());
        assert_eq!(tombstone.ns(), 42);
        assert_eq!(tombstone.as_bytes().len(), 0);
    }

    #[test]
    fn test_tombstone_serialization() {
        let tombstone = ValueBytes::new_tombstone(5);

        // Test memory serialization
        let serialized = tombstone.serialize();
        let deserialized = ValueBytes::deserialize(serialized);
        assert!(deserialized.is_tombstone());
        assert_eq!(deserialized.ns(), 5);

        // Test storage serialization
        let serialized = tombstone.serialize();
        let deserialized = ValueBytes::deserialize(serialized);
        assert!(deserialized.is_tombstone());
        assert_eq!(deserialized.ns(), 5);
    }

    #[test]
    fn test_non_tombstone_values() {
        let value = ValueBytes::new(0, Bytes::from("data"));
        assert!(!value.is_tombstone());

        let value = ValueBytes::from_slice(1, b"more data");
        assert!(!value.is_tombstone());

        let value = ValueBytes::default();
        assert!(!value.is_tombstone());
    }
}
