// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Internal database implementation details.
//!
//! [`DbInner`] holds the actual state and implements the core get, scan,
//! batch, and sync logic behind the public [`Db`] API.

use std::{
    sync::{
        Arc,
        atomic::{
            AtomicU64,
            Ordering,
        },
    },
    thread,
    time::{
        Duration,
        Instant,
    },
};

use bytes::Bytes;
use parking_lot::{
    Mutex,
    RwLock,
};
use rayon::prelude::*;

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
    db_options::Batch,
    errs::MemtableError as MtError,
    keypair::{
        DEFAULT_NS,
        KeyBytes,
        ValueBytes,
    },
    memtable::Memtable,
    merge,
    state::DbStorageState,
    version::VersionManager,
};

/// Internal database state and operations.
#[repr(C)]
pub(crate) struct DbInner {
    pub(crate) state: Mutex<DbStorageState>,
    /// Cached current memtable to avoid state lock on hot write/get paths.
    /// Updated whenever `new_memtable()` is called under state lock.
    pub(crate) curr_memtable: RwLock<Arc<Memtable>>,
    /// Cached frozen-memtables Arc to avoid state lock on the read path.
    /// Points to the same `RwLock<Vec<Arc<Memtable>>>` held by `DbStorageState`.
    /// Readers take the shared side; only flusher push/drain takes write.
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
    /// Write-stall telemetry, split by source: the L0-stop gate and the
    /// frozen-memtable-capacity gate are different failure modes with
    /// different fixes; conflating them made stall attribution impossible.
    pub(crate) stalls: crate::compaction::StallMetrics,
    /// Graded writer-slowdown µs, published by the compaction controller
    /// (design M3): read pre-insert; 0 ⇒ no delay
    pub(crate) slowdown_us: Arc<AtomicU64>,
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

        // 3. Check L0-L7 via VersionManager (no state lock)
        {
            let version = self.version_manager.current();

            // Check L0 (newest to oldest - reverse chronological)
            // L0 must be checked sequentially because newer segments override older ones
            // We need to search by key prefix (ns + key) to find any version
            // Since timestamps are stored as (u128::MAX - ts), newest=0, oldest=u128::MAX

            // Prepare key without timestamp for bloom filter checks.
            // Use SmallVec to avoid heap allocation for typical key sizes.
            let mut key_for_bloom =
                smallvec::SmallVec::<[u8; 64]>::with_capacity(8 + user_key.len());
            key_for_bloom.extend_from_slice(&ns.to_le_bytes());
            key_for_bloom.extend_from_slice(user_key);

            // Check L0 segments in reverse chronological order (newest first).
            // A bloom-miss probe is ~100ns, while dispatching into the read
            // pool costs a task round trip (~20-30us under load) — stay
            // sequential until the fan-out genuinely amortizes (measured
            // 2026-09-25: a threshold of 2 put point reads ~3x behind
            // RocksDB on fillrandom-workload reads).
            if version.l0.len() <= L0_PARALLEL_THRESHOLD {
                for segment in version.l0.iter().rev() {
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
                let l0_results: Vec<Result<Option<Bytes>, crate::errs::SegmentError>> =
                    self.read_pool.install(|| {
                        version
                            .l0
                            .par_iter()
                            .map(|segment| segment.get(&key_for_bloom))
                            .collect()
                    });
                // Results are in forward order (oldest first), so iterate backwards
                // to preserve newest-first semantics.
                for result in l0_results.into_iter().rev() {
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

            // Check L1-L7 sequentially from newest level to oldest.
            for level in &version.levels {
                if level.strategy.allows_overlaps() {
                    for segment in &level.segments {
                        self.ln_reads.fetch_add(1, Ordering::Relaxed);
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
                    // key_ranges and segments are permuted in lockstep, so
                    // the range search lands on the segment directly — no
                    // by-id re-scan of the level.
                    if let Some(segment) = level.find_segment_for_key(&key_for_bloom) {
                        self.ln_reads.fetch_add(1, Ordering::Relaxed);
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
                }
            }
        }

        // 4. Not found anywhere
        Ok(None)
    }

    pub(crate) fn scan(
        &self,
        ns: u64,
        lower: std::ops::Bound<&[u8]>,
        upper: std::ops::Bound<&[u8]>,
    ) -> Result<DbScanIterator, CesiumError> {
        use std::ops::Bound;

        // Convert bounds to KeyBytes format (with namespace and timestamp)
        // For namespace isolation, we need to ensure we only scan within the given
        // namespace
        //
        // IMPORTANT: KeyBytes serializes timestamps as `u128::MAX - ts`, so:
        // - ts=0 (newest) serializes to MAX (sorts LAST in byte order)
        // - ts=MAX (oldest) serializes to 0 (sorts FIRST in byte order)
        // Therefore, to scan forward seeing newest versions first, we need ts=MAX in
        // lower bound.
        let lower_key = match lower {
            | Bound::Included(k) => {
                // Start with oldest version (ts=MAX serializes to 0, sorts first)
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
                // Exclude all versions (ts=MAX serializes to 0, sorts first, so excluded bound
                // excludes all)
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

        // 3. Add L0-L7 segment iterators under state lock
        {
            let version = self.version_manager.current();

            // Add L0 segments (can overlap, so all must be scanned)
            for segment in &version.l0 {
                let iter = match segment.scan(lower_key.clone(), upper_key.clone()) {
                    | Ok(i) => i,
                    | Err(e) => return Err(CesiumError::SegmentError(e)),
                };
                iters
                    .push(Box::new(iter)
                        as Box<dyn Iterator<Item = (KeyBytes, ValueBytes)> + Send>);
            }

            // Add segments from L1-L7. Overlap-allowed levels must open every
            // segment; leveled levels contribute one lazy chaining iterator
            // that opens each segment only when the scan reaches it.
            for level in &version.levels {
                if level.strategy.allows_overlaps() {
                    for segment in &level.segments {
                        let iter = match segment.scan(lower_key.clone(), upper_key.clone()) {
                            | Ok(i) => i,
                            | Err(e) => return Err(CesiumError::SegmentError(e)),
                        };
                        iters
                            .push(Box::new(iter)
                                as Box<dyn Iterator<Item = (KeyBytes, ValueBytes)> + Send>);
                    }
                } else {
                    let iter = level.scan(lower_key.clone(), upper_key.clone());
                    iters
                        .push(Box::new(iter)
                            as Box<dyn Iterator<Item = (KeyBytes, ValueBytes)> + Send>);
                }
            }
        }

        // Create merge iterator
        let merge_iter = merge::MergeIterator::new(iters);

        Ok(DbScanIterator {
            inner: merge_iter,
            last_key: None,
        })
    }

    /// Block until the compaction manager indicates writes may proceed.
    /// Stall telemetry enters/exits here: the L0-stop gate is one of the two
    /// distinct stall sources (the other is frozen-memtable capacity). The
    /// gate is checked BEFORE entering the telemetry scope — a pass-through
    /// check is not a stall, and counting it as one buried the real signal
    /// under one event per operation.
    fn stall_if_needed(&self) {
        let should_stall = {
            let guard = self.state.lock();
            guard.should_stall_writes()
        };
        if !should_stall {
            return;
        }
        let guard = self.stalls.enter(crate::compaction::stall::StallSource::L0Stop);
        loop {
            let should_stall = {
                let guard = self.state.lock();
                guard.should_stall_writes()
            };
            if !should_stall {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        drop(guard);
    }

    /// Graded writer throttle (M3): the compaction coordinator publishes a
    /// slowdown in microseconds that ramps with L0 backlog from the trigger
    /// toward the stop rail. Consuming it HERE — before the hard gate —
    /// shapes the write tail: many writes delayed tens-to-hundreds of
    /// microseconds instead of a few writers stalled for tens of
    /// milliseconds at the rail.
    fn apply_write_slowdown(&self) {
        let us = self.slowdown_us.load(Ordering::Relaxed);
        if us == 0 {
            return;
        }
        if us < 400 {
            // microsecond-scale waits spin: sleep granularity on this
            // platform is coarser than the graded levels themselves
            let deadline = Instant::now() + Duration::from_micros(us);
            while Instant::now() < deadline {
                std::hint::spin_loop();
            }
        } else {
            thread::sleep(Duration::from_micros(us));
        }
    }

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
            self.wait_for_frozen_capacity();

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
        self.apply_write_slowdown();
        self.stall_if_needed();

        // SmallVec: the dominant single-op put allocates nothing here — the
        // batch shell lives on the stack and every remaining allocation in
        // the put path is the persisted copy (key/value bytes + memtable
        // entries), never transient scaffolding.
        let mut _batch = smallvec::SmallVec::<[(KeyBytes, ValueBytes); 4]>::with_capacity(
            ops.len().min(4),
        );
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
            wal.append_batch(tag, &_batch)?;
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
                        // First entry doesn't fit - same logic as partial write loop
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
        insert_result?;

        // duplicate-on-crossing: if the batch straddled a memtable
        // boundary, ops live in a generation newer than `tag`'s file. Append
        // an idempotent duplicate tagged `max_touched` so at least one record
        // is durable in a file ≥ T(B) (placement invariant P1). The
        // duplicate is free on replay: (ns, key, ts) identifies the op and
        // replay writes byte-identical values.
        if max_touched > tag &&
            let Some(wal) = self.wal.as_ref()
        {
            wal.append_batch(max_touched, &_batch)?;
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
            wal.sync_tail()?;
        }
        let mut guard = self.state.lock();
        guard.sync()?;
        // Update cached curr_memtable to match the new empty memtable
        // created by sync(). Without this, db.get would continue reading
        // from the old (flushed) memtable via the stale cache.
        let new_mtable = guard.current_memtable();
        *self.curr_memtable.write() = new_mtable;
        Ok(())
    }

    /// Block until frozen memtables are below the limit.
    /// This prevents unbounded memory growth when the flusher can't keep up.
    pub(crate) fn wait_for_frozen_capacity(&self) {
        let limit = {
            let guard = self.state.lock();
            guard.memtable_limit()
        };
        // If limit is 0, disable backpressure (default behavior)
        if limit == 0 {
            return;
        }
        let frozen = {
            let guard = self.state.lock();
            guard.frozen_count()
        };
        if frozen < limit as usize {
            return;
        }
        let guard = self.stalls.enter(crate::compaction::stall::StallSource::Frozen);
        loop {
            let frozen = {
                let guard = self.state.lock();
                guard.frozen_count()
            };
            if frozen < limit as usize {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        drop(guard);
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

    pub(crate) fn stall_snapshot(&self) -> crate::compaction::StallSnapshot {
        self.stalls.snapshot()
    }

    pub(crate) fn frozen_memtable_count(&self) -> usize {
        self.state.lock().frozen_count()
    }
}

