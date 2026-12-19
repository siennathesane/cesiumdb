// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

use std::{
    array::from_fn,
    sync::{
        LazyLock,
        atomic::{
            AtomicU64,
            AtomicUsize,
            Ordering,
        },
    },
};

pub(crate) static STATS: LazyLock<Stats> = LazyLock::new(Stats::default);

#[derive(Debug, Default)]
pub(crate) struct Stats {
    pub(crate) current_threads: AtomicUsize,
}

/// Deepest level the per-level byte counters track. The counters are kept
/// for `IoStatsSnapshot` API compatibility while compaction is being
/// redesigned; nothing books into them, so every cell reads zero.
pub(crate) const MAX_TRACKED_LEVEL: usize = 8;

/// Cumulative bytes written by memtable flushes — the flushed segment's
/// final on-disk size, recorded once per successful flush.
pub(crate) static FLUSH_BYTES_WRITTEN: AtomicU64 = AtomicU64::new(0);

/// Cumulative number of successful memtable flushes.
pub(crate) static FLUSH_COUNT: AtomicU64 = AtomicU64::new(0);

/// Per-level compaction byte counters. KEPT FOR API COMPATIBILITY ONLY:
/// compaction is being redesigned and nothing books into these — every
/// cell stays zero ([`IoStatsSnapshot::compact_by_level`]).
pub(crate) static COMPACT_WRITE_BYTES_BY_LEVEL: [AtomicU64; MAX_TRACKED_LEVEL + 1] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Per-level compaction read counter twin (kept for API compatibility).
pub(crate) static COMPACT_READ_BYTES_BY_LEVEL: [AtomicU64; MAX_TRACKED_LEVEL + 1] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Quarantined-orphan census (A9/D5/R6-14): set by the open-time walk of
/// `orphans/` (block truth via `st_blocks` — quarantined dirs are not open
/// Segments), decremented by aging deletion. The operator alarm is the
/// `orphan_bytes` slope.
pub(crate) static ORPHAN_DIRS: AtomicU64 = AtomicU64::new(0);
pub(crate) static ORPHAN_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn record_orphans(dirs: u64, bytes: u64) {
    ORPHAN_DIRS.store(dirs, Ordering::Relaxed);
    ORPHAN_BYTES.store(bytes, Ordering::Relaxed);
}

#[allow(dead_code)]
pub(crate) fn orphan_census() -> (u64, u64) {
    (
        ORPHAN_DIRS.load(Ordering::Relaxed),
        ORPHAN_BYTES.load(Ordering::Relaxed),
    )
}

/// Shadow IO: real device bytes written by producer classes that never
/// became visible data — abandoned seal pairs (§16 rollback). The session
/// producer and the shadow-read ledger died with the compaction engine;
/// the `IoStatsSnapshot` fields stay for API compatibility and read zero.
pub(crate) static SHADOW_BYTES_FLUSH: AtomicU64 = AtomicU64::new(0);

/// Shadow byte producer tags.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ShadowProducer {
    /// abandoned seal pairs (§16 rollback) — the only live producer while
    /// compaction is being redesigned
    Flush,
}

pub(crate) fn record_shadow(_producer: ShadowProducer, bytes: u64) {
    SHADOW_BYTES_FLUSH.fetch_add(bytes, Ordering::Relaxed);
}

pub(crate) fn shadow_bytes() -> (u64, u64) {
    // (session, flush): the session slot is always zero while compaction is
    // being redesigned — the field shape is part of IoStatsSnapshot's API.
    (0, SHADOW_BYTES_FLUSH.load(Ordering::Relaxed))
}

/// Records one flush completion's on-disk size.
pub(crate) fn record_flush(bytes_written: u64) {
    FLUSH_COUNT.fetch_add(1, Ordering::Relaxed);
    FLUSH_BYTES_WRITTEN.fetch_add(bytes_written, Ordering::Relaxed);
}

/// Point-in-time engine I/O totals for write-amplification accounting.
#[derive(Debug, Clone, Copy, Default)]
pub struct IoStatsSnapshot {
    pub flush_count: u64,
    pub flush_bytes_written: u64,
    /// `(bytes_read, bytes_written)` per level; index = level number.
    /// All zeros while compaction is being redesigned — the field is part
    /// of the public API shape.
    pub compact_by_level: [(u64, u64); MAX_TRACKED_LEVEL + 1],
    /// shadow IO by producer: `(session, flush)` — real device bytes that
    /// never became visible data (seal rollbacks); excluded from productive
    /// WA by declaration. The session slot reads zero while compaction is
    /// being redesigned.
    pub shadow_bytes: (u64, u64),
    /// shadow READS of sessions that never committed — always zero while
    /// compaction is being redesigned (field kept for API compatibility).
    pub shadow_reads: u64,
    /// orphan census (R10-10): quarantined dirs + their block-truth bytes —
    /// the operator alarm is the orphan_bytes slope.
    pub orphan_dirs: u64,
    pub orphan_bytes: u64,
}

impl IoStatsSnapshot {
    /// Total compaction bytes written across all levels.
    pub fn compact_bytes_written(&self) -> u64 {
        self.compact_by_level.iter().map(|(_, w)| w).sum()
    }

    /// Total compaction bytes read across all levels.
    pub fn compact_bytes_read(&self) -> u64 {
        self.compact_by_level.iter().map(|(r, _)| r).sum()
    }
}

/// Snapshots the cumulative engine I/O counters.
pub fn io_stats_snapshot() -> IoStatsSnapshot {
    IoStatsSnapshot {
        flush_count: FLUSH_COUNT.load(Ordering::Relaxed),
        flush_bytes_written: FLUSH_BYTES_WRITTEN.load(Ordering::Relaxed),
        compact_by_level: from_fn(|i| {
            (
                COMPACT_READ_BYTES_BY_LEVEL[i].load(Ordering::Relaxed),
                COMPACT_WRITE_BYTES_BY_LEVEL[i].load(Ordering::Relaxed),
            )
        }),
        shadow_bytes: shadow_bytes(),
        shadow_reads: 0,
        orphan_dirs: ORPHAN_DIRS.load(Ordering::Relaxed),
        orphan_bytes: ORPHAN_BYTES.load(Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The per-level compaction counters stay pinned at zero while
    /// compaction is being redesigned — a nonzero cell means a booking
    /// site came back without the engine.
    #[test]
    fn compaction_counters_stay_zero() {
        let snapshot = io_stats_snapshot();
        assert!(
            snapshot
                .compact_by_level
                .iter()
                .all(|(r, w)| *r == 0 && *w == 0)
        );
        assert_eq!(snapshot.shadow_reads, 0);
        assert_eq!(snapshot.shadow_bytes.0, 0);
    }

    /// Shadow booking round-trips through the snapshot (R10-10).
    #[test]
    fn shadow_and_orphan_census_surface() {
        let s0 = io_stats_snapshot();
        record_shadow(ShadowProducer::Flush, 200);
        record_orphans(4, 8000);
        let s1 = io_stats_snapshot();
        assert_eq!(s1.shadow_bytes.1 - s0.shadow_bytes.1, 200);
        assert_eq!(s1.orphan_dirs, 4);
        assert_eq!(s1.orphan_bytes, 8000);
    }
}
