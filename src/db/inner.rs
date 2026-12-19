// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Internal database implementation details.
//!
//! [`DbInner`] holds the actual state and implements the core get, scan,
//! batch, and sync logic behind the public [`Db`] API.

use std::{
    ops::Bound,
    sync::{
        Arc,
        atomic::{
            AtomicU64,
            Ordering,
        },
    },
    thread::sleep,
    time::Duration,
};

use bytes::Bytes;
use parking_lot::{
    Mutex,
    RwLock,
};
use rayon::prelude::*;
use smallvec::SmallVec;
use tracing::error;

use crate::{
    Batch::{
        Delete,
        DeleteNs,
        Put,
        PutNs,
    },
    CesiumError,
    CesiumError::MemtableError,
    DbScanIterator,
    ReadAmpStats,
    VersionStats,
    db::{
        compaction::{
            StallSnapshot,
            StallSource,
        },
        options::Batch,
        state::DbStorageState,
    },
    encoding::keypair::{
        DEFAULT_NS,
        KeyBytes,
        ValueBytes,
    },
    infra::errs::{
        ManifestError,
        MemtableError as MtError,
        SegmentError,
    },
    memtable::Memtable,
    merge::MergeIterator,
    metadata::version::VersionManager,
};

/// Internal database state and operations.
#[repr(C)]
pub(crate) struct DbInner {
    pub(crate) state: Mutex<DbStorageState>,
    /// Cached current memtable to avoid state lock on hot write/get paths.
    /// Updated whenever `new_memtable()` is called under state lock.
    pub(crate) curr_memtable: RwLock<Arc<Memtable>>,
    /// Cached frozen-memtables Arc to avoid state lock on the read path.
    /// Points to the same `RwLock<Vec<Arc<Memtable>>>` held by
    /// `DbStorageState`. Readers take the shared side; only flusher push/drain
    /// takes write.
    pub(crate) frozen_memtables: Arc<RwLock<Vec<Arc<Memtable>>>>,
    /// Version manager for checking L0 size without state lock
    pub(crate) version_manager: Arc<VersionManager>,
    /// Warm thread pool for parallel LSM reads across levels
    pub(crate) read_pool: rayon::ThreadPool,
    /// Cumulative read amplification counters
    pub(crate) total_gets: AtomicU64,
    pub(crate) l0_reads: AtomicU64,
    pub(crate) ln_reads: AtomicU64,
    /// Write-ahead log: `None` when disabled or when the
    /// database is in-memory (no base_path).
    pub(crate) wal: Option<std::sync::Arc<crate::wal::WalManager>>,
    /// Write-stall telemetry, split by source: with the compaction-driven
    /// L0 rail gone (compaction is being redesigned), only the
    /// frozen-memtable-capacity gate fires; the L0 fields stay for the
    /// public `StallSnapshot` shape and read zero.
    pub(crate) stalls: crate::db::compaction::StallMetrics,
}

/// L0 fan-in below which point reads probe segments sequentially instead
/// of dispatching into the read pool.
const L0_PARALLEL_THRESHOLD: usize = 10;

impl DbInner {
    pub(crate) fn get(&self, key: KeyBytes) -> Result<Option<ValueBytes>, CesiumError> {
        self.get_borrowed(key.ns(), key.key().as_ref())
    }

    /// Point lookup with a borrowed user key: no owned `Bytes` is built for
    /// the query itself (the returned value still carries its own bytes).
    pub(crate) fn get_borrowed(
        &self,
        ns: u64,
        user_key: &[u8],
    ) -> Result<Option<ValueBytes>, CesiumError> {
        // Track that we did a get (for read amplification instrumentation)
        self.total_gets.fetch_add(1, Ordering::Relaxed);

        // 1. Check current memtable (hottest data) without state lock
        {
            let mtable = self.curr_memtable.read().clone();
            if let Some(val) = mtable.get_borrowed(ns, user_key) {
                // Return None for tombstones
                if val.is_tombstone() {
                    return Ok(None);
                }
                return Ok(Some(val));
            }
        }

        // 2. Check frozen memtables (newest to oldest) without state lock.
        // Shared read guard: point reads only iterate — the flusher's brief
        // push/drain takes the write side.
        {
            let frozen = self.frozen_memtables.read();
            for memtable in frozen.iter().rev() {
                if let Some(val) = memtable.get_borrowed(ns, user_key) {
                    if val.is_tombstone() {
                        return Ok(None);
                    }
                    return Ok(Some(val));
                }
            }
        }

        // 3. Check segments via VersionManager (no state lock).
        //
        // The version set is FLAT (compaction is being redesigned): one
        // ordered list of flushed segments. Walk it NEWEST-first (reverse id
        // order — ids allocate monotonically at flush) and let each
        // segment's bloom filter gate the probe. No range pre-filter: flush
        // ranges may overlap, and a bloom probe is ~100ns.
        {
            let version = self.version_manager.current();

            // Prepare key without timestamp for bloom filter checks.
            // Use SmallVec to avoid heap allocation for typical key sizes.
            let mut key_for_bloom = SmallVec::<[u8; 64]>::with_capacity(8 + user_key.len());
            key_for_bloom.extend_from_slice(&ns.to_le_bytes());
            key_for_bloom.extend_from_slice(user_key);

            // Stay sequential while the fan-out doesn't amortize a read-pool
            // task round trip (~20-30us under load) against ~100ns bloom
            // probes.
            if version.segments.len() <= L0_PARALLEL_THRESHOLD {
                for segment in version.segments.iter().rev() {
                    self.l0_reads.fetch_add(1, Ordering::Relaxed);
                    match segment.get(&key_for_bloom) {
                        | Ok(Some(val_bytes)) => {
                            let val = ValueBytes::deserialize(val_bytes);
                            if val.is_tombstone() {
                                return Ok(None);
                            }
                            return Ok(Some(val));
                        },
                        | Ok(None) => {},
                        | Err(e) => return Err(CesiumError::SegmentError(e)),
                    }
                }
            } else {
                let results: Vec<Result<Option<Bytes>, SegmentError>> =
                    self.read_pool.install(|| {
                        version
                            .segments
                            .par_iter()
                            .map(|segment| segment.get(&key_for_bloom))
                            .collect()
                    });
                // Results are in forward order (oldest first), so iterate
                // backwards to preserve newest-first semantics.
                for result in results.into_iter().rev() {
                    self.l0_reads.fetch_add(1, Ordering::Relaxed);
                    match result {
                        | Ok(Some(val_bytes)) => {
                            let val = ValueBytes::deserialize(val_bytes);
                            if val.is_tombstone() {
                                return Ok(None);
                            }
                            return Ok(Some(val));
                        },
                        | Ok(None) => {},
                        | Err(e) => return Err(CesiumError::SegmentError(e)),
                    }
                }
            }
        }

        // 4. Not found anywhere
        Ok(None)
    }

    pub(crate) fn scan(
        &self,
        ns: u64,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
    ) -> Result<DbScanIterator, CesiumError> {
        // Convert bounds to KeyBytes format (with namespace and timestamp)
        // For namespace isolation, we need to ensure we only scan within the
        // given namespace
        //
        // IMPORTANT: KeyBytes serializes timestamps as `u128::MAX - ts`, so:
        // - ts=0 (newest) serializes to MAX (sorts LAST in byte order)
        // - ts=MAX (oldest) serializes to 0 (sorts FIRST in byte order)
        // Therefore, to scan forward seeing newest versions first, we need
        // ts=MAX in lower bound.
        let lower_key = match lower {
            | Bound::Included(k) => {
                // Start with oldest version (ts=MAX serializes to 0, sorts
                // first)
                Bound::Included(KeyBytes::new(ns, Bytes::copy_from_slice(k), u128::MAX))
            },
            | Bound::Excluded(k) => {
                // Exclude oldest version
                Bound::Excluded(KeyBytes::new(ns, Bytes::copy_from_slice(k), u128::MAX))
            },
            | Bound::Unbounded => {
                // Start from the beginning of this namespace
                Bound::Included(KeyBytes::new(ns, Bytes::new(), u128::MAX))
            },
        };

        let upper_key = match upper {
            | Bound::Included(k) => {
                // Include newest version (ts=0 serializes to MAX, sorts last)
                Bound::Included(KeyBytes::new(ns, Bytes::copy_from_slice(k), 0))
            },
            | Bound::Excluded(k) => {
                // Exclude all versions (ts=MAX serializes to 0, sorts first, so
                // excluded bound excludes all)
                Bound::Excluded(KeyBytes::new(ns, Bytes::copy_from_slice(k), u128::MAX))
            },
            | Bound::Unbounded => {
                // End at the last possible key in this namespace
                // Use next namespace's first key as excluded upper bound
                Bound::Excluded(KeyBytes::new(ns + 1, Bytes::new(), u128::MAX))
            },
        };

        let mut iters: Vec<Box<dyn Iterator<Item = (KeyBytes, ValueBytes)> + Send>> = Vec::new();

        // 1. Add current memtable iterator (without state lock)
        {
            let mtable = self.curr_memtable.read().clone();
            let memtable_iter = mtable.scan(lower_key.clone(), upper_key.clone());
            iters
                .push(Box::new(memtable_iter)
                    as Box<dyn Iterator<Item = (KeyBytes, ValueBytes)> + Send>);
        }

        // 2. Add frozen memtables without state lock
        {
            let frozen = self.frozen_memtables.read();
            for memtable in frozen.iter().rev() {
                let iter = memtable.scan(lower_key.clone(), upper_key.clone());
                iters.push(Box::new(iter) as Box<dyn Iterator<Item = (KeyBytes, ValueBytes)> + Send>);
            }
        }

        // 3. Add segment iterators. The version set is FLAT (compaction is
        // being redesigned): every segment can overlap every other, so all
        // of them join the merge, oldest first — the same order the old L0
        // path used, so MergeIterator's newest-wins tie-breaking is
        // unchanged.
        {
            let version = self.version_manager.current();

            for segment in &version.segments {
                let iter = match segment.scan(lower_key.clone(), upper_key.clone()) {
                    | Ok(i) => i,
                    | Err(e) => return Err(CesiumError::SegmentError(e)),
                };
                iters
                    .push(Box::new(iter)
                        as Box<dyn Iterator<Item = (KeyBytes, ValueBytes)> + Send>);
            }
        }

        // Create merge iterator
        let merge_iter = MergeIterator::new(iters);

        Ok(DbScanIterator {
            inner: merge_iter,
            last_key: None,
        })
    }

    /// Block until writes may proceed.
    ///
    /// The compaction-driven L0 stop rail is gone (compaction is being
    /// redesigned) — this now only observes the frozen-memtable-capacity
    /// gate, which `wait_for_frozen_capacity` owns. Kept as a no-op pass so
    /// the write path's call shape survives the redesign.
    fn stall_if_needed(&self) {}

    /// Graded writer throttle: the compaction controller that published
    /// the slowdown is gone (compaction is being redesigned) — removed.
    /// Helper: write the remaining portion of a batch, swapping memtables as
    /// needed. Deduplicates the retry logic used by the partial-write,
    /// DataExceedsMaximum, and MemtableIsFrozen paths (
    /// all insert paths route through here so `max_touched` tracking covers
    /// every generation a batch's ops actually landed in).
    ///
    /// Returns the **highest memtable generation touched** by successful
    /// inserts — the duplicate-on-crossing rule needs it.
    fn write_batch_with_swap(
        &self,
        batch: &[(KeyBytes, ValueBytes)],
        offset: &mut usize,
        last_attempted: &mut Arc<Memtable>,
        max_touched: &mut u64,
    ) -> Result<(), CesiumError> {
        while *offset < batch.len() {
            match self.wait_for_frozen_capacity() {
                | Ok(()) => {},
                | Err(e) => return Err(e),
            }

            let new_mtable = {
                let mut guard = self.state.lock();
                let current = guard.current_memtable();
                if Arc::ptr_eq(last_attempted, &current) {
                    guard.new_memtable();
                }
                let new = guard.current_memtable();
                *self.curr_memtable.write() = new.clone();
                new
            };

            match new_mtable.put_batch(&batch[*offset..]) {
                | Ok(w) => {
                    *offset += w;
                    *max_touched = (*max_touched).max(new_mtable.id());
                    if *offset >= batch.len() {
                        return Ok(());
                    }
                    *last_attempted = new_mtable;
                },
                | Err(e) => {
                    if matches!(e, MtError::MemtableIsFrozen | MtError::DataExceedsMaximum) {
                        *last_attempted = new_mtable;
                        continue;
                    }
                    return Err(MemtableError(e));
                },
            }
        }
        Ok(())
    }

    pub(crate) fn batch<K: AsRef<[u8]>, V: AsRef<[u8]>>(
        &self,
        ops: &[Batch<K, V>],
    ) -> Result<(), CesiumError> {
        self.stall_if_needed();

        // SmallVec: the dominant single-op put allocates nothing here — the
        // batch shell lives on the stack and every remaining allocation in
        // the put path is the persisted copy (key/value bytes + memtable
        // entries), never transient scaffolding.
        let mut _batch = SmallVec::<[(KeyBytes, ValueBytes); 4]>::with_capacity(ops.len().min(4));
        for b in ops.iter() {
            match b {
                | PutNs(ns, k, v, ts) => {
                    _batch.push((
                        KeyBytes::new(*ns, Bytes::copy_from_slice(k.as_ref()), *ts),
                        ValueBytes::new(*ns, Bytes::copy_from_slice(v.as_ref())),
                    ));
                },
                | DeleteNs(ns, k, ts) => {
                    _batch.push((
                        KeyBytes::new(*ns, Bytes::copy_from_slice(k.as_ref()), *ts),
                        ValueBytes::new_tombstone(*ns),
                    ));
                },
                | Put(k, v, ts) => {
                    _batch.push((
                        KeyBytes::new(DEFAULT_NS, Bytes::copy_from_slice(k.as_ref()), *ts),
                        ValueBytes::new(DEFAULT_NS, Bytes::copy_from_slice(v.as_ref())),
                    ));
                },
                | Delete(k, ts) => {
                    _batch.push((
                        KeyBytes::new(DEFAULT_NS, Bytes::copy_from_slice(k.as_ref()), *ts),
                        ValueBytes::new_tombstone(DEFAULT_NS),
                    ));
                },
            }
        }

        // WAL integration: one append for the whole
        // logical batch, tagged with the generation of the memtable Arc the
        // insert will target — read once, from the same read the fast path
        // uses. On WAL error the batch is NOT inserted (fail-stop: memory
        // never becomes ahead of disk,
        let mtable = self.curr_memtable.read().clone();
        let tag = mtable.id();

        if let Some(wal) = self.wal.as_ref() {
            match wal.append_batch(tag, &_batch) {
                | Ok(()) => {},
                | Err(e) => return Err(e),
            }
        }

        // max_touched: the highest generation this batch's ops actually land
        // in. The fast path can only touch `tag`; the swap paths may touch
        // newer generations (straddle), which is what duplicate-on-crossing
        // covers.
        let mut max_touched = tag;
        let insert_result = match mtable.put_batch(_batch.as_ref()) {
            | Ok(written) if written == _batch.len() => Ok(()),
            | Ok(written) => {
                // Partial write - need to handle remaining with memtable swaps
                let mut offset = written;
                let mut last_attempted = mtable.clone();
                self.write_batch_with_swap(
                    &_batch,
                    &mut offset,
                    &mut last_attempted,
                    &mut max_touched,
                )
            },
            | Err(e) => {
                match e {
                    | MtError::DataExceedsMaximum => {
                        // First entry doesn't fit - same logic as partial write
                        // loop
                        let mut offset = 0usize;
                        let mut last_attempted = mtable.clone();
                        self.write_batch_with_swap(
                            &_batch,
                            &mut offset,
                            &mut last_attempted,
                            &mut max_touched,
                        )
                    },
                    | MtError::MemtableIsFrozen => {
                        // Memtable was frozen before any op was written:
                        // route through write_batch_with_swap like the other
                        // error arms (this arm was the
                        // one path outside max_touched tracking, and its old
                        // inline retry silently dropped a full batch tail
                        // while acking).
                        let mut offset = 0usize;
                        let mut last_attempted = mtable.clone();
                        self.write_batch_with_swap(
                            &_batch,
                            &mut offset,
                            &mut last_attempted,
                            &mut max_touched,
                        )
                    },
                }
            },
        };
        match insert_result {
            | Ok(()) => {},
            | Err(e) => return Err(e),
        }

        // duplicate-on-crossing: if the batch straddled a memtable
        // boundary, ops live in a generation newer than `tag`'s file. Append
        // an idempotent duplicate tagged `max_touched` so at least one record
        // is durable in a file ≥ T(B) (placement invariant P1). The
        // duplicate is free on replay: (ns, key, ts) identifies the op and
        // replay writes byte-identical values.
        if max_touched > tag &&
            let Some(wal) = self.wal.as_ref()
        {
            match wal.append_batch(max_touched, &_batch) {
                | Ok(()) => {},
                | Err(e) => return Err(e),
            }
            wal.metrics()
                .duplicate_crossings
                .fetch_add(1, Ordering::Relaxed);
        }

        Ok(())
    }

    pub(crate) fn sync(&self) -> Result<(), CesiumError> {
        // WAL barrier first: make the tail durable before
        // the full flush; sync_wal() is the cheap public form of this.
        if let Some(wal) = self.wal.as_ref() {
            match wal.sync_tail() {
                | Ok(()) => {},
                | Err(e) => return Err(e),
            }
        }
        let mut guard = self.state.lock();
        match guard.sync() {
            | Ok(()) => {},
            | Err(e) => return Err(e),
        }
        // Update cached curr_memtable to match the new empty memtable
        // created by sync(). Without this, db.get would continue reading
        // from the old (flushed) memtable via the stale cache.
        let new_mtable = guard.current_memtable();
        *self.curr_memtable.write() = new_mtable;
        Ok(())
    }

    /// Block until frozen memtables are below the limit.
    /// This prevents unbounded memory growth when the flusher can't keep up.
    /// A poisoned manifest makes the flusher stop sealing — the wait returns
    /// a storage error instead of parking forever (§15.3, R7-5).
    pub(crate) fn wait_for_frozen_capacity(&self) -> Result<(), CesiumError> {
        let limit = {
            let guard = self.state.lock();
            guard.memtable_limit()
        };
        // If limit is 0, disable backpressure (default behavior)
        if limit == 0 {
            return Ok(());
        }
        let frozen = {
            let guard = self.state.lock();
            guard.frozen_count()
        };
        if frozen < limit as usize {
            return Ok(());
        }
        let guard = self.stalls.enter(StallSource::Frozen);
        loop {
            let (frozen, fatal, closed) = {
                let guard = self.state.lock();
                (guard.frozen_count(), guard.flush_fatal(), guard.is_closed())
            };
            if closed {
                // R11-4: close() permits concurrent writers — a writer
                // parked at the frozen rail fails fast instead of polling
                // forever after close returns.
                drop(guard);
                error!("writer parked at the frozen rail failed fast: the database is closed");
                return Err(CesiumError::DatabaseClosed);
            }
            if fatal {
                drop(guard);
                error!(
                    "writer parked at the frozen rail failed fast: the manifest writer is poisoned"
                );
                return Err(CesiumError::ManifestError(ManifestError::Poisoned));
            }
            if frozen < limit as usize {
                break;
            }
            sleep(Duration::from_millis(1));
        }
        drop(guard);
        Ok(())
    }

    pub(crate) fn version_stats(&self) -> VersionStats {
        self.state.lock().version_stats()
    }

    pub(crate) fn read_amp_stats(&self) -> ReadAmpStats {
        ReadAmpStats {
            total_gets: self.total_gets.load(Ordering::Relaxed),
            l0_segments_checked: self.l0_reads.load(Ordering::Relaxed),
            ln_segments_checked: self.ln_reads.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn stall_snapshot(&self) -> StallSnapshot {
        self.stalls.snapshot()
    }

    pub(crate) fn frozen_memtable_count(&self) -> usize {
        self.state.lock().frozen_count()
    }
}
