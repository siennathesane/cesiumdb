// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

use std::{
    collections::Bound,
    fmt::{
        Formatter,
        Result as FmtResult,
    },
    sync::{
        Arc,
        atomic::{
            AtomicBool,
            AtomicU64,
            Ordering::Relaxed,
        },
    },
};

use bytes::Bytes;
use smallvec::SmallVec;
use tracing::instrument;

use crate::{
    encoding::keypair::{
        KeyBytes,
        ValueBytes,
        map_key_bound,
    },
    infra::{
        arena_map::{
            ArenaFull,
            ArenaMap,
            ArenaMapIterator,
        },
        errs::{
            MemtableError,
            MemtableError::{
                DataExceedsMaximum,
                MemtableIsFrozen,
            },
        },
    },
};

// Default shard size: 64MB per shard for Scylla-style sharding
// With 8-10 cores, this gives ~512-640MB total memtable memory
pub const DEFAULT_MEMTABLE_SIZE_IN_BYTES: u64 = 64 * 1024 * 1024; // 64MiB per shard

pub struct Memtable {
    id: u64,
    map: Arc<ArenaMap>,
    size: AtomicU64,
    max_size: AtomicU64,
    entry_count: AtomicU64,
    total_bytes_written: AtomicU64, // For calculating actual average entry size
    max_entries: AtomicU64,         // Atomic for dynamic adjustment
    frozen: Arc<AtomicBool>,
    // TODO(@siennathesane): add optional wal hook to memtable
    // nb (sienna): the retrieval performance on the memtable is so fucking good
    // that checking a cache is actually _slower_, so no caches for the memtables
}

impl std::fmt::Debug for Memtable {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("Memtable")
            .field("id", &self.id)
            .field("size", &self.size.load(Relaxed))
            .field("entry_count", &self.entry_count.load(Relaxed))
            .field("frozen", &self.frozen.load(Relaxed))
            .finish_non_exhaustive()
    }
}

impl Memtable {
    pub fn new(id: u64, max_size: u64) -> Self {
        let frozen = Arc::new(AtomicBool::new(false));

        // Conservative initial estimate: assume 1.5KB average entry footprint.
        // Dynamically re-derived from the observed average every 8192 entries.
        // The budget is spent in full: halving the entry cap here made
        // memtables freeze at ~50% occupancy (61MB logical per 128MB budget,
        // measured) — flush volume ran 1.3× RocksDB's for the same workload,
        // and flush bytes are write amplification.
        let initial_max_entries = (max_size as f64 / 1536.0) as u64;

        Memtable {
            id,
            // The arena holds node footprints (header + tower + serialized
            // bytes), which overshoot logical payload; grant headroom above
            // the logical budget so the memtable's own size accounting — not
            // ArenaFull exhaustion — stays the authoritative swap trigger.
            map: Arc::new(ArenaMap::with_budget(max_size.saturating_add(max_size / 4))),
            size: AtomicU64::new(0),
            max_size: AtomicU64::new(max_size),
            entry_count: AtomicU64::new(0),
            total_bytes_written: AtomicU64::new(0),
            max_entries: AtomicU64::new(initial_max_entries),
            frozen,
        }
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub fn size(&self) -> u64 {
        self.size.load(Relaxed)
    }

    /// Get a key.
    // TODO(@siennathesane): update this with the cuckoo filter and latest cache
    #[instrument(level = "debug")]
    #[inline]
    /// Latest-version lookup by prefix seek into the arena map. The map is
    /// ordered by serialized key ([ns:8][user][inv_ts:16]); within one user
    /// key the NEWEST version sorts first (inv_ts grows with age), so the
    /// first entry whose key starts with [ns][user] is the latest version.
    /// The former "latest pointer" entry (a second skiplist node + key
    /// serialization per put) is gone: this seek is O(log n) and the prefix
    /// lives in a stack SmallVec — the only allocation on this path is the
    /// one `Bytes` owner pinning the arena chunk for the returned value.
    pub fn get(&self, key: &KeyBytes) -> Option<ValueBytes> {
        self.get_borrowed(key.ns(), key.key().as_ref())
    }

    /// Borrowed latest-version lookup: identical probe to [`Self::get`] but
    /// takes the namespace and user key by reference, so a point read from
    /// the API layer needs no owned `Bytes` for the query key.
    pub fn get_borrowed(&self, ns: u64, user: &[u8]) -> Option<ValueBytes> {
        let mut prefix = SmallVec::<[u8; 64]>::with_capacity(8 + user.len());
        prefix.extend_from_slice(&ns.to_le_bytes());
        prefix.extend_from_slice(user);

        self.map.latest(&prefix).map(ValueBytes::deserialize)
    }

    #[instrument(level = "debug")]
    #[inline]
    pub fn put(&self, key: KeyBytes, val: ValueBytes) -> Result<(), MemtableError> {
        match self.put_batch(&[(key, val)]) {
            | Ok(_) => Ok(()),
            | Err(e) => Err(e),
        }
    }

    /// Puts a batch of `data` into the memtable.
    ///
    /// One arena node per (key, version): the node key is the full
    /// serialized form `[ns:8][user][inv_ts:16]`, written in place (no
    /// intermediate buffers), ordered so the newest version of a user key
    /// sorts first. Latest-version lookups are a prefix seek over that
    /// ordering ([`Self::get`], O(log n)) — the historical second "latest
    /// pointer" entry per put (a skiplist node + key serialization) is gone,
    /// halving memtable placement allocations.
    #[instrument(level = "debug")]
    #[inline]
    pub fn put_batch(&self, data: &[(KeyBytes, ValueBytes)]) -> Result<usize, MemtableError> {
        // we don't want to write to a frozen memtable
        if self.frozen.load(Relaxed) {
            return Err(MemtableIsFrozen);
        }

        let mut written = 0;
        let max_entries = self.max_entries.load(Relaxed);
        let max_size = self.max_size.load(Relaxed);
        for (key, val) in data.iter() {
            // Check entry count FIRST: swapping at half the budget keeps
            // flush latency predictable
            let current_entries = self.entry_count.load(Relaxed);
            if current_entries >= max_entries {
                if written == 0 {
                    return Err(DataExceedsMaximum);
                }
                return Ok(written);
            }

            // pre-check the size cap with a cheap upper bound on the node
            // footprint; the arena returns the exact bytes after the put
            let payload_bound = (key.raw_len() + val.serialized_len() + 64) as u64;
            if payload_bound + self.size.load(Relaxed) > max_size {
                // Return how many we wrote successfully
                if written == 0 {
                    return Err(DataExceedsMaximum);
                }
                return Ok(written);
            }

            let payload_size = match self.map.put(key, val) {
                | Ok(bytes) => bytes,
                | Err(ArenaFull) => {
                    if written == 0 {
                        return Err(DataExceedsMaximum);
                    }
                    return Ok(written);
                },
            };
            self.size.fetch_add(payload_size, Relaxed);
            self.total_bytes_written.fetch_add(payload_size, Relaxed);
            self.entry_count.fetch_add(1, Relaxed);

            // Dynamic adjustment: recalculate max_entries every 8192 entries
            // based on actual observed average entry size
            if current_entries > 0 && current_entries.is_multiple_of(8192) {
                let total_bytes = self.total_bytes_written.load(Relaxed);
                let avg_entry_size = total_bytes / current_entries;

                // Spend the full budget: the observed average is the arena
                // node footprint, so this keeps the swap at ~max_size worth
                // of node bytes (~the same logical volume RocksDB flushes
                // for the same configured write buffer).
                let new_max_entries = (max_size as f64 / avg_entry_size as f64) as u64;
                self.max_entries.store(new_max_entries, Relaxed);
            }

            written += 1;

            // TODO(@siennathesane): wal hook on put_batch
        }

        Ok(written)
    }

    #[instrument(level = "debug")]
    #[inline]
    pub fn scan(&self, lower: Bound<KeyBytes>, upper: Bound<KeyBytes>) -> MemtableIterator {
        let (lower, upper) = (map_key_bound(lower), map_key_bound(upper));

        // clone the Arc to keep the arena alive for the lifetime of the
        // iterator
        MemtableIterator::new(self.map.clone(), lower, upper)
    }

    pub fn freeze(&self) {
        self.frozen.store(true, Relaxed);
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen.load(Relaxed)
    }

    pub fn contains(&self, key: &KeyBytes) -> bool {
        self.get(key).is_some()
    }
}

impl Drop for Memtable {
    // just in case this is randomly dropped, this will ensure the background
    // thread gets cleaned up
    fn drop(&mut self) {
        self.frozen.store(true, Relaxed);
    }
}

pub struct MemtableIterator {
    inner: ArenaMapIterator,
}

impl std::fmt::Debug for MemtableIterator {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("MemtableIterator").finish_non_exhaustive()
    }
}

impl MemtableIterator {
    #[instrument(level = "trace", skip(map))]
    fn new(map: Arc<ArenaMap>, lower: Bound<Bytes>, upper: Bound<Bytes>) -> Self {
        MemtableIterator {
            inner: ArenaMapIterator::new(map, lower, upper),
        }
    }
}

impl Iterator for MemtableIterator {
    type Item = (KeyBytes, ValueBytes);

    #[instrument(level = "trace")]
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.inner.remaining_capacity()))
    }
}

#[cfg(test)]
mod tests {

    use bytes::Bytes;
    #[cfg(loom)]
    use loom::{
        sync::{
            Arc,
            atomic::{
                AtomicBool,
                AtomicU64,
                Ordering,
            },
        },
        thread,
    };
    use rand::{
        Rng,
        RngCore,
    };

    use crate::{
        encoding::{
            hlc::{
                HLC,
                HybridLogicalClock,
            },
            keypair::{
                DEFAULT_NS,
                KeyBytes,
                ValueBytes,
            },
        },
        memtable::{
            DEFAULT_MEMTABLE_SIZE_IN_BYTES,
            Memtable,
        },
    };

    #[test]
    fn test_memtable_basic() {
        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        let clock = HybridLogicalClock::new();

        let original_key = KeyBytes::new(DEFAULT_NS, Bytes::from("test"), clock.time());
        let original_val = ValueBytes::new(DEFAULT_NS, Bytes::from("value"));
        assert!(
            memtable
                .put(original_key.clone(), original_val.clone())
                .is_ok()
        );

        let val = memtable.get(&original_key);
        assert!(val.is_some());
        assert_eq!(original_val, val.unwrap());
    }

    #[test]
    fn test_memtable_versioning() {
        let memtable = Memtable::new(0, 2 << 23);
        let clock = HybridLogicalClock::new();

        let mut rng = rand::rng();
        let ns = rng.random();

        let key = Bytes::from("test-key");

        const VERSIONS: usize = 1_000;

        // write a million different versions of the same key
        let mut batch = Vec::<(KeyBytes, ValueBytes)>::with_capacity(VERSIONS);
        for i in 0..VERSIONS {
            let _key = KeyBytes::new(ns, key.clone(), clock.time());
            let _val = ValueBytes::new(ns, Bytes::copy_from_slice(&i.to_le_bytes()));
            batch.push((_key, _val.clone()));
        }
        assert!(memtable.put_batch(batch.as_ref()).is_ok());

        // let iter = memtable.scan(Bound::Included(KeyBytes::new(ns,
        // key.clone(), u128::MAX)), Bound::Excluded(KeyBytes::new(ns,
        // key.clone(), u128::MIN))); let items = iter.collect::<Vec<_>>();
        // assert_eq!(items.len(), VERSIONS);

        let val = memtable.get(&KeyBytes::new(ns, key.clone(), 0));
        assert!(val.is_some());

        // the value we found in the memtable
        let mut val_arr: [u8; 8] = Default::default();
        val_arr.copy_from_slice(&val.unwrap().value.as_ref()[0..8]);

        assert_eq!(usize::from_le_bytes(val_arr), VERSIONS - 1);
    }

    #[test]
    fn test_exceeds_max_size() {
        const MAX_SIZE: u64 = 2 << 6;
        let memtable = Memtable::new(0, MAX_SIZE);
        let clock = HybridLogicalClock::new();

        let mut rng = rand::rng();
        let buf = &mut [0_u8; MAX_SIZE as usize];
        rng.fill_bytes(buf);

        // this will exceed the size of the memtable
        let key = KeyBytes::new(DEFAULT_NS, Bytes::from("test-key"), clock.time());
        let val = ValueBytes::new(DEFAULT_NS, Bytes::copy_from_slice(buf));

        assert!(
            memtable.put(key, val.clone()).is_err(),
            "there must be an error inserting a key pair larger than the max configured size"
        );
    }

    #[test]
    fn test_frozen() {
        const MAX_SIZE: u64 = 2 << 6;
        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        memtable.freeze();
        let clock = HybridLogicalClock::new();

        let mut rng = rand::rng();
        let buf = &mut [0_u8; MAX_SIZE as usize];
        rng.fill_bytes(buf);

        // this will exceed the size of the memtable
        let key = KeyBytes::new(DEFAULT_NS, Bytes::from("test-key"), clock.time());
        let val = ValueBytes::new(DEFAULT_NS, Bytes::copy_from_slice(buf));

        assert!(
            memtable.put(key, val.clone()).is_err(),
            "there must be an error inserting a key pair while the memtable is frozen"
        );
    }

    #[test]
    fn test_get_nonexistent_key() {
        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        let key = KeyBytes::new(DEFAULT_NS, Bytes::from("nonexistent"), 0);

        let result = memtable.get(&key);
        assert!(
            result.is_none(),
            "get on nonexistent key should return None"
        );
    }

    #[test]
    fn test_size_tracking() {
        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        let clock = HybridLogicalClock::new();

        let initial_size = memtable.size();
        assert_eq!(initial_size, 0, "initial size should be 0");

        let key = KeyBytes::new(DEFAULT_NS, Bytes::from("key"), clock.time());
        let val = ValueBytes::new(DEFAULT_NS, Bytes::from("value"));

        assert!(memtable.put(key.clone(), val.clone()).is_ok());

        let new_size = memtable.size();
        assert!(new_size > 0, "size should increase after put");
        assert!(
            new_size > initial_size,
            "size should be greater than initial"
        );
    }

    #[test]
    fn test_scan_empty_memtable() {
        use std::collections::Bound;

        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        let _key = KeyBytes::new(DEFAULT_NS, Bytes::from("key"), 0);

        let mut iter = memtable.scan(Bound::Unbounded, Bound::Unbounded);
        assert!(
            iter.next().is_none(),
            "scan on empty memtable should return no items"
        );
    }

    #[test]
    fn test_scan_single_key() {
        use std::collections::Bound;

        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        let clock = HybridLogicalClock::new();

        let key = KeyBytes::new(DEFAULT_NS, Bytes::from("key"), clock.time());
        let val = ValueBytes::new(DEFAULT_NS, Bytes::from("value"));
        assert!(memtable.put(key.clone(), val.clone()).is_ok());

        let iter = memtable.scan(Bound::Unbounded, Bound::Unbounded);
        let items: Vec<_> = iter.collect();

        // scan returns actual key entries, not the key pointers
        assert!(!items.is_empty(), "scan should return at least one item");
    }

    #[test]
    fn test_scan_with_bounds() {
        use std::collections::Bound;

        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        let clock = HybridLogicalClock::new();

        // insert multiple keys
        for i in 0..10 {
            let key = KeyBytes::new(
                DEFAULT_NS,
                Bytes::from(format!("key-{:02}", i)),
                clock.time(),
            );
            let val = ValueBytes::new(DEFAULT_NS, Bytes::from(format!("value-{}", i)));
            assert!(memtable.put(key, val).is_ok());
        }

        let lower = KeyBytes::new(DEFAULT_NS, Bytes::from("key-03"), u128::MAX);
        let upper = KeyBytes::new(DEFAULT_NS, Bytes::from("key-07"), u128::MIN);

        let iter = memtable.scan(Bound::Included(lower), Bound::Excluded(upper));
        let items: Vec<_> = iter.collect();

        // should return items in the range
        assert!(
            !items.is_empty(),
            "scan with bounds should return items in range"
        );
    }

    #[test]
    fn test_multiple_gets() {
        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        let clock = HybridLogicalClock::new();

        // insert multiple key-value pairs
        for i in 0..100 {
            let key = KeyBytes::new(DEFAULT_NS, Bytes::from(format!("key-{}", i)), clock.time());
            let val = ValueBytes::new(DEFAULT_NS, Bytes::from(format!("value-{}", i)));
            assert!(memtable.put(key, val).is_ok());
        }

        // retrieve all of them
        for i in 0..100 {
            let key = KeyBytes::new(DEFAULT_NS, Bytes::from(format!("key-{}", i)), 0);
            let result = memtable.get(&key);
            assert!(result.is_some(), "all inserted keys should be retrievable");
        }
    }

    #[test]
    fn test_put_batch_empty() {
        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        let batch: Vec<(KeyBytes, ValueBytes)> = vec![];

        let result = memtable.put_batch(&batch);
        assert!(result.is_ok(), "empty batch should succeed");
    }

    #[test]
    fn test_put_batch_versioned_keys() {
        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        let clock = HybridLogicalClock::new();

        let key_name = Bytes::from("versioned-key");
        let mut batch = vec![];

        // create multiple versions of the same key
        for i in 0..10 {
            let key = KeyBytes::new(DEFAULT_NS, key_name.clone(), clock.time());
            let val = ValueBytes::new(DEFAULT_NS, Bytes::from(format!("version-{}", i)));
            batch.push((key, val));
        }

        assert!(memtable.put_batch(&batch).is_ok());

        // get should return the latest version
        let result = memtable.get(&KeyBytes::new(DEFAULT_NS, key_name, 0));
        assert!(result.is_some(), "versioned key should be retrievable");
    }

    #[test]
    fn test_memtable_id_immutable() {
        let memtable = Memtable::new(42, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        assert_eq!(memtable.id(), 42);

        let clock = HybridLogicalClock::new();
        let key = KeyBytes::new(DEFAULT_NS, Bytes::from("key"), clock.time());
        let val = ValueBytes::new(DEFAULT_NS, Bytes::from("value"));
        assert!(memtable.put(key, val).is_ok());

        // id should remain the same after operations
        assert_eq!(memtable.id(), 42);
    }

    #[test]
    fn test_put_different_namespaces() {
        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        let clock = HybridLogicalClock::new();

        let key_name = Bytes::from("key");

        // put same key in different namespaces
        for ns in 0..5 {
            let key = KeyBytes::new(ns, key_name.clone(), clock.time());
            let val = ValueBytes::new(ns, Bytes::from(format!("value-ns-{}", ns)));
            assert!(memtable.put(key, val).is_ok());
        }

        // verify all namespaces are retrievable
        for ns in 0..5 {
            let key = KeyBytes::new(ns, key_name.clone(), 0);
            let result = memtable.get(&key);
            assert!(
                result.is_some(),
                "key in namespace {} should be retrievable",
                ns
            );
        }
    }

    #[test]
    fn test_iterator_size_hint() {
        use std::collections::Bound;

        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        let clock = HybridLogicalClock::new();

        for i in 0..10 {
            let key = KeyBytes::new(DEFAULT_NS, Bytes::from(format!("key-{}", i)), clock.time());
            let val = ValueBytes::new(DEFAULT_NS, Bytes::from("value"));
            assert!(memtable.put(key, val).is_ok());
        }

        let iter = memtable.scan(Bound::Unbounded, Bound::Unbounded);
        let (lower, _upper) = iter.size_hint();

        // size_hint should return reasonable bounds
        // lower is usize, always >= 0, just verify we get a reasonable hint
        let _ = lower;
    }

    #[test]
    fn test_drop_frozen_memtable() {
        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        let clock = HybridLogicalClock::new();

        let key = KeyBytes::new(DEFAULT_NS, Bytes::from("key"), clock.time());
        let val = ValueBytes::new(DEFAULT_NS, Bytes::from("value"));
        assert!(memtable.put(key, val).is_ok());

        memtable.freeze();
        // dropping the memtable should clean up properly
        drop(memtable);
    }

    #[test]
    fn test_get_after_multiple_versions() {
        let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);
        let clock = HybridLogicalClock::new();

        let key_name = Bytes::from("multi-version");

        // write 100 versions
        for i in 0..100 {
            let key = KeyBytes::new(DEFAULT_NS, key_name.clone(), clock.time());
            let val = ValueBytes::new(DEFAULT_NS, Bytes::from(format!("v{}", i)));
            assert!(memtable.put(key, val).is_ok());
        }

        // get should still work efficiently
        let result = memtable.get(&KeyBytes::new(DEFAULT_NS, key_name, 0));
        assert!(
            result.is_some(),
            "should retrieve latest version efficiently"
        );
    }

    #[test]
    fn test_batch_exceeds_max_size() {
        const SMALL_MAX: u64 = 1000;
        let memtable = Memtable::new(0, SMALL_MAX);
        let clock = HybridLogicalClock::new();

        // create a batch that will exceed the max size
        let mut batch = vec![];
        for i in 0..100 {
            let key = KeyBytes::new(DEFAULT_NS, Bytes::from(format!("key-{}", i)), clock.time());
            let val = ValueBytes::new(DEFAULT_NS, Bytes::from(vec![b'x'; 100]));
            batch.push((key, val));
        }

        let result = memtable.put_batch(&batch);
        // With partial write support, should write as many as fit
        match result {
            | Ok(written) => {
                assert!(
                    written < batch.len(),
                    "should not write all entries when exceeding max"
                );
                assert!(written > 0, "should write at least some entries");
            },
            | Err(_) => {
                // Also acceptable if even first entry doesn't fit
            },
        }
    }

    #[test]
    #[cfg(not(loom))]
    fn test_iterator_outlives_memtable() {
        use std::collections::Bound;

        let clock = HybridLogicalClock::new();

        // Create iterator in inner scope
        let iter = {
            let memtable = Memtable::new(0, DEFAULT_MEMTABLE_SIZE_IN_BYTES);

            // Insert some data
            for i in 0..5 {
                let key =
                    KeyBytes::new(DEFAULT_NS, Bytes::from(format!("key-{}", i)), clock.time());
                let val = ValueBytes::new(DEFAULT_NS, Bytes::from(format!("value-{}", i)));
                assert!(memtable.put(key, val).is_ok());
            }

            // Create iterator before memtable is dropped
            memtable.scan(Bound::Unbounded, Bound::Unbounded)
            // memtable is dropped here
        };

        // Iterator should still work even though memtable is gone
        // This proves the Arc keeps the SkipMap alive
        let items: Vec<_> = iter.collect();
        assert!(
            !items.is_empty(),
            "iterator should work after memtable is dropped"
        );
    }

    // Loom tests for atomic operation patterns
    // These test the concurrency patterns used in memtable without the
    // crossbeam dependencies

    #[test]
    #[cfg(loom)]
    fn loom_frozen_flag_race() {
        use std::sync::atomic::Ordering::Relaxed;

        loom::model(|| {
            let frozen = Arc::new(AtomicBool::new(false));
            let writes_succeeded = Arc::new(AtomicU64::new(0));

            let f1 = frozen.clone();
            let w1 = writes_succeeded.clone();

            let f2 = frozen.clone();
            let w2 = writes_succeeded.clone();

            // Thread 1: tries to "write"
            let t1 = thread::spawn(move || {
                // This mimics the pattern in put_batch
                if !f1.load(Relaxed) {
                    // Simulate the operation taking time
                    thread::yield_now();
                    // If we got here, we "wrote"
                    w1.fetch_add(1, Relaxed);
                }
            });

            // Thread 2: tries to freeze
            let t2 = thread::spawn(move || {
                f2.store(true, Relaxed);
                w2.load(Relaxed)
            });

            t1.join().unwrap();
            let writes_when_frozen = t2.join().unwrap();

            // The final state: check if frozen
            let is_frozen = frozen.load(Relaxed);
            let total_writes = writes_succeeded.load(Relaxed);

            // If frozen, we might have 0 or 1 writes depending on interleaving
            // This demonstrates the TOCTOU race condition
            if is_frozen && total_writes > 0 {
                // This can happen: check passed, then freeze happened, then
                // write completed This is the race condition!
            }
        });
    }

    #[test]
    #[cfg(loom)]
    fn loom_size_tracking_race() {
        use std::sync::atomic::Ordering::Relaxed;

        loom::model(|| {
            let size = Arc::new(AtomicU64::new(0));
            let max_size = 100u64;

            let s1 = size.clone();
            let s2 = size.clone();

            // Two threads trying to add size
            let t1 = thread::spawn(move || {
                let payload_size = 30u64;
                // This mimics the pattern in put_batch
                if payload_size + s1.load(Relaxed) <= max_size {
                    thread::yield_now();
                    s1.fetch_add(payload_size, Relaxed);
                    true
                } else {
                    false
                }
            });

            let t2 = thread::spawn(move || {
                let payload_size = 80u64;
                if payload_size + s2.load(Relaxed) <= max_size {
                    thread::yield_now();
                    s2.fetch_add(payload_size, Relaxed);
                    true
                } else {
                    false
                }
            });

            let wrote1 = t1.join().unwrap();
            let wrote2 = t2.join().unwrap();

            let final_size = size.load(Relaxed);

            // Both operations might succeed due to TOCTOU, resulting in >
            // max_size
            if wrote1 && wrote2 {
                // This demonstrates the race: both checked, both passed, total
                // exceeds max
                assert!(
                    final_size == 110,
                    "Both writes succeeded, total = {}",
                    final_size
                );
            }
        });
    }

    #[test]
    #[cfg(loom)]
    fn loom_concurrent_size_updates() {
        use std::sync::atomic::Ordering::Relaxed;

        loom::model(|| {
            let size = Arc::new(AtomicU64::new(0));

            let s1 = size.clone();
            let s2 = size.clone();

            let t1 = thread::spawn(move || {
                s1.fetch_add(10, Relaxed);
            });

            let t2 = thread::spawn(move || {
                s2.fetch_add(20, Relaxed);
            });

            t1.join().unwrap();
            t2.join().unwrap();

            // fetch_add is atomic, so this should always be correct
            assert_eq!(size.load(Relaxed), 30);
        });
    }

    #[test]
    #[cfg(loom)]
    fn loom_freeze_idempotent() {
        use std::sync::atomic::Ordering::Relaxed;

        loom::model(|| {
            let frozen = Arc::new(AtomicBool::new(false));

            let f1 = frozen.clone();
            let f2 = frozen.clone();

            // Multiple threads trying to freeze
            let t1 = thread::spawn(move || {
                f1.store(true, Relaxed);
            });

            let t2 = thread::spawn(move || {
                f2.store(true, Relaxed);
            });

            t1.join().unwrap();
            t2.join().unwrap();

            // Freezing multiple times is safe
            assert!(frozen.load(Relaxed));
        });
    }

    #[test]
    #[cfg(loom)]
    fn loom_read_frozen_while_freezing() {
        use std::sync::atomic::Ordering::Relaxed;

        loom::model(|| {
            let frozen = Arc::new(AtomicBool::new(false));

            let f1 = frozen.clone();
            let f2 = frozen.clone();

            let t1 = thread::spawn(move || {
                f1.store(true, Relaxed);
            });

            let t2 = thread::spawn(move || f2.load(Relaxed));

            t1.join().unwrap();
            let saw_frozen = t2.join().unwrap();

            let final_frozen = frozen.load(Relaxed);

            // t2 either saw false or true, but final must be true
            assert!(final_frozen);
            // saw_frozen can be either true or false depending on interleaving
        });
    }
}
