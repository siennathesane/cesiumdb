// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

#![doc = include_str!("../README.md")]
#![feature(sync_unsafe_cell)]
#![cfg_attr(target_arch = "aarch64", feature(integer_atomics))]
#![deny(dead_code)]
#![deny(unused)]
#![deny(unused_mut)]
#![deny(clippy::missing_safety_doc)]
#![deny(clippy::undocumented_unsafe_blocks)]
#![cfg_attr(not(test), deny(clippy::expect_used))]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
// for @siennathesane's sanity and to make it clear the scope of error handling. and because it's
// super fucking subtle and i'll miss it in code reviews sorry not sorry
#![deny(clippy::question_mark_used)]
// just keeps syntax consistent
#![deny(clippy::needless_borrow)]
// personal preference.
#![allow(bindings_with_variant_name)]

#[cfg(not(unix))]
compile_warn!("cesiumdb is not tested on windows");
#[cfg(not(target_pointer_width = "64"))]
compile_error!("cesiumdb is not supported on 32-bit systems");

// `count_allocs` swaps the mimalloc global allocator for a counting
// allocator (src/count_alloc.rs) so regression gates can assert
// allocation counts. Inert by default.
#[cfg(feature = "count_allocs")]
pub mod count_alloc;

#[cfg(not(feature = "count_allocs"))]
mod count_alloc {}

#[cfg(not(feature = "count_allocs"))]
use mimalloc::MiMalloc;

#[cfg(not(feature = "count_allocs"))]
#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[cfg(feature = "count_allocs")]
#[global_allocator]
static COUNTING: crate::count_alloc::CountingAlloc = crate::count_alloc::CountingAlloc;

#[allow(
    unused,
    reason = "Not actually unused, but the compiler can't see that the `benchmarks` feature is enabled in some contexts."
)]
use std::sync::Arc;
use std::{
    collections::BTreeSet,
    ops::Bound,
    path::Path,
};

use bytes::Bytes;
use tracing::error;

use crate::{
    Batch::{
        Delete,
        DeleteNs,
        Put,
        PutNs,
    },
    db::{
        inner::DbInner,
        state::DEFAULT_NUM_LEVELS,
    },
    metadata::reader::ManifestReader,
};

// ============================================================================
// Module tree
// ============================================================================
// Groups, dependency order bottom-up: infra → encoding → memtable/segment →
// merge → wal → metadata → db. lib.rs is the ONLY facade: everything below
// uses direct last-mile paths (crate::db::state::…), and the public API +
// benchmark surface are re-exported here, flat.

// ---- primitives ----
pub(crate) mod infra;

// ---- representation ----
pub(crate) mod encoding;

// ---- record layers ----
pub(crate) mod memtable;
pub(crate) mod merge;
pub(crate) mod segment;
pub mod wal;

// ---- metadata: versions + manifest + registry ----
pub(crate) mod metadata;

// ---- engine ----
pub(crate) mod db;

// ---- feature surfaces ----
pub mod autoconfig;
#[cfg(feature = "telemetry")]
pub mod telemetry;

// ============================================================================
// The facade: public API + benchmark surface. The only re-export layer.
// ============================================================================

// --- public API ---
pub use db::{
    compaction::{
        CompactionStats,
        SchedulerConfig,
        StallSnapshot,
    },
    options::{
        Batch,
        DbOptions,
    },
    scan::{
        DbScanIterator,
        OwnedSegmentIterator,
        ReadAmpStats,
    },
};
pub use encoding::{
    hlc::{
        HLC,
        HybridLogicalClock,
    },
    keypair::{
        DEFAULT_NS,
        KeyBytes,
        ValueBytes,
    },
};
// --- benchmark surface ---
pub use infra::block::BLOCK_SIZE;
pub use infra::{
    errs::{
        BlockError,
        CesiumError,
        CompactionError,
        FsError,
        ManifestError,
        MemtableError,
        SegmentError,
        WalError,
    },
    map::Map,
    stats::{
        IoStatsSnapshot,
        io_stats_snapshot,
    },
    utils::Serializer,
};
pub use memtable::Memtable;
pub use merge::MergeIterator;
pub use metadata::version::VersionStats;
pub use segment::{
    Segment,
    writer::SegmentWriter,
};
pub use wal::{
    WalManager,
    WalMetricsSnapshot,
    WalSyncMode,
};

/// Test/diagnostic census of the on-disk manifest: `(l0_ids, l0_ranges,
/// level_ids)`. Hidden from docs; used by shutdown-census and recovery
/// integration tests.
/// `(l0_ids, l0_ranges, level_ids)` triple returned by [`manifest_census`].
#[doc(hidden)]
pub type ManifestCensus = (BTreeSet<u64>, Vec<(Vec<u8>, Vec<u8>)>, Vec<(u8, Vec<u64>)>);

#[doc(hidden)]
pub fn manifest_census(path: &Path) -> Result<ManifestCensus, CesiumError> {
    let recovered = match ManifestReader::recover_with_quality(path, DEFAULT_NUM_LEVELS) {
        | Ok(r) => r,
        | Err(e) => return Err(CesiumError::ManifestError(e)),
    };
    let mut l0_ids = BTreeSet::new();
    let mut l0_ranges = Vec::new();
    // third slot kept: per-level id lists — always empty in the flat model
    let level_ids: Vec<(u8, Vec<u64>)> = Vec::new();
    if let Some(vs) = recovered.version_set {
        // Flat version set: every segment reports as "L0"; level_ids stays
        // empty while compaction is being redesigned.
        for r in &vs.key_ranges {
            l0_ids.insert(r.segment_id);
            l0_ranges.push((r.start.clone(), r.end.clone()));
        }
    }
    Ok((l0_ids, l0_ranges, level_ids))
}

/// The core CesiumDB API. Use this to create or open a database, and perform
/// point lookups and batch operations.
pub struct Db {
    pub(crate) inner: Arc<DbInner>,
    clock: Arc<dyn HLC>,
}

impl Drop for Db {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

impl Db {
    /// Create or open an existing database.
    pub fn open(opts: DbOptions) -> Result<Arc<Self>, CesiumError> {
        opts.build()
    }

    /// Fetches the current time according to the clock. This is designed to be
    /// used for batch operations so callers can set the order of updates.
    /// This provides a bit of determinism for callers and allows for a lot
    /// of different use cases.
    pub fn time(&self) -> u128 {
        self.clock.time()
    }

    /// Put a key into a specific namespace.
    pub fn put_ns(&self, ns: u64, key: &[u8], value: &[u8]) -> Result<(), CesiumError> {
        self.inner
            .batch(&[PutNs(ns, key, value, self.clock.time())])
    }

    /// Get a key from a specific namespace.
    pub fn get_ns(&self, ns: u64, key: &[u8]) -> Result<Option<Bytes>, CesiumError> {
        match self
            .inner
            .get(KeyBytes::new(ns, Bytes::copy_from_slice(key), 0))
        {
            | Ok(v) => match v {
                | None => Ok(None),
                | Some(v) => Ok(Some(v.as_bytes())),
            },
            | Err(e) => {
                error!(error = ?e, "db get failed");
                Err(e)
            },
        }
    }

    /// Delete a key from a specific namespace.
    pub fn delete_ns(&self, ns: u64, key: &[u8]) -> Result<(), CesiumError> {
        self.inner
            .batch::<&[u8], &[u8]>(&[DeleteNs(ns, key, self.clock.time())])
    }

    /// Put a key.
    pub fn put(&self, key: &[u8], value: &[u8]) -> Result<(), CesiumError> {
        self.put_ns(DEFAULT_NS, key, value)
    }

    /// Get a key.
    pub fn get(&self, key: &[u8]) -> Result<Option<Bytes>, CesiumError> {
        self.get_ns(DEFAULT_NS, key)
    }

    /// Delete a key.
    pub fn delete(&self, key: &[u8]) -> Result<(), CesiumError> {
        self.delete_ns(DEFAULT_NS, key)
    }

    /// Scan a range of keys in a specific namespace.
    ///
    /// Returns an iterator over key-value pairs within the specified bounds.
    /// The iterator merges results from memtables and all LSM levels,
    /// automatically handling deduplication and tombstone filtering.
    ///
    /// # Arguments
    ///
    /// * `ns` - The namespace to scan
    /// * `lower` - Lower bound (Unbounded, Included, or Excluded)
    /// * `upper` - Upper bound (Unbounded, Included, or Excluded)
    ///
    /// # Example
    ///
    /// ```no_run
    /// use std::ops::Bound;
    ///
    /// use cesiumdb::{
    ///     Db,
    ///     DbOptions,
    /// };
    ///
    /// let db = Db::open(DbOptions::default()).unwrap();
    /// let start = b"key-00000".to_vec();
    /// let end = b"key-99999".to_vec();
    ///
    /// for (key, value) in db.scan_ns(0, Bound::Included(&start), Bound::Excluded(&end)) {
    ///     println!("Key: {:?}, Value: {:?}", key, value);
    /// }
    /// ```
    pub fn scan_ns(
        &self,
        ns: u64,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
    ) -> Result<DbScanIterator, CesiumError> {
        self.inner.scan(ns, lower, upper)
    }

    /// Scan a range of keys in the default namespace.
    ///
    /// See [`scan_ns`](Self::scan_ns) for more details.
    pub fn scan(
        &self,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
    ) -> Result<DbScanIterator, CesiumError> {
        self.scan_ns(DEFAULT_NS, lower, upper)
    }

    /// Write a batch of records to the database. It is safe to mix namespaced
    /// and un-namespaced records.
    pub fn batch<K: AsRef<[u8]>, V: AsRef<[u8]>>(
        &self,
        ops: &[Batch<K, V>],
    ) -> Result<(), CesiumError> {
        let _ops = ops
            .iter()
            .map(|b| match b {
                | Put(k, v, ts) => PutNs(DEFAULT_NS, k, v, *ts),
                | PutNs(ns, k, v, ts) => PutNs(*ns, k, v, *ts),
                | Delete(k, ts) => DeleteNs(DEFAULT_NS, k, *ts),
                | DeleteNs(ns, k, ts) => DeleteNs(*ns, k, *ts),
            })
            .collect::<Vec<_>>();
        self.inner.batch(&_ops)
    }

    /// Sync the database to disk. This is a blocking operation and will cause
    /// delays under heavy write scenarios.
    pub fn sync(&self) -> Result<(), CesiumError> {
        self.inner.sync()
    }

    /// Snapshot of the write-ahead log telemetry counters.
    /// `None` when the WAL is disabled (in-memory database or
    /// `wal_enabled(false)`).
    pub fn wal_metrics(&self) -> Option<WalMetricsSnapshot> {
        self.inner.wal.as_ref().map(|wal| wal.metrics_snapshot())
    }

    /// Durability barrier for the write-ahead log: forces
    /// an fsync of the WAL tail and returns once every previously-acked write
    /// is durable. Cheap compared to [`Db::sync`] — no memtable freeze, no
    /// flush, no rotation. No-op when the WAL is disabled.
    pub fn sync_wal(&self) -> Result<(), CesiumError> {
        match self.inner.wal.as_ref() {
            | Some(wal) => wal.sync_tail(),
            | None => Ok(()),
        }
    }

    /// Close the database. This performs an orderly shutdown:
    /// 1. Freezes the current memtable
    /// 2. Waits for background flusher to drain all frozen memtables
    /// 3. Shuts down the compaction manager
    pub fn close(&self) -> Result<(), CesiumError> {
        self.inner.state.lock().shutdown()
    }

    /// Triggers a manual compaction of the entire database.
    ///
    /// Compaction is being redesigned from the ground up; the engine is
    /// removed. This entry point remains for API compatibility and panics
    /// until the new implementation lands.
    ///
    /// # Panics
    /// Always — `todo!` until the compaction redesign lands.
    pub fn compact(&self) -> Result<(), CesiumError> {
        todo!("compaction is being redesigned from the ground up")
    }

    /// Returns current compaction statistics.
    ///
    /// Compaction is being redesigned from the ground up; the engine is
    /// removed. This entry point remains for API compatibility and panics
    /// until the new implementation lands.
    ///
    /// # Panics
    /// Always — `todo!` until the compaction redesign lands.
    pub fn compaction_stats(&self) -> Result<CompactionStats, CesiumError> {
        todo!("compaction is being redesigned from the ground up")
    }

    /// Returns current version statistics.
    ///
    /// Provides:
    /// - Segment count (the version set is flat)
    /// - Total database size in bytes
    /// - Current sequence number
    pub fn version_stats(&self) -> VersionStats {
        self.inner.version_stats()
    }

    /// Snapshot of cumulative engine I/O: flush bytes and per-level
    /// compaction byte counters (all zero while compaction is being
    /// redesigned — the counters stay for API compatibility). Combined with
    /// the WAL byte counter this yields write amplification: total bytes
    /// written to storage per byte of user data.
    pub fn io_stats(&self) -> IoStatsSnapshot {
        io_stats_snapshot()
    }

    /// Returns read amplification statistics.
    pub fn read_amp_stats(&self) -> ReadAmpStats {
        self.inner.read_amp_stats()
    }

    /// Snapshot of write-stall telemetry: entry counts, cumulative stalled
    /// time, and currently-blocked writers, split by gate. The
    /// compaction-driven L0 rail no longer fires (compaction is being
    /// redesigned); the frozen-memtable-capacity gate is live.
    pub fn stall_stats(&self) -> StallSnapshot {
        self.inner.stall_snapshot()
    }

    /// Returns the number of frozen memtables waiting to be flushed.
    pub fn frozen_memtable_count(&self) -> usize {
        self.inner.frozen_memtable_count()
    }
}

#[cfg(test)]
mod tests;
