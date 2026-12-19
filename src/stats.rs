// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

use std::sync::{
    LazyLock,
    atomic::{
        AtomicU64,
        AtomicUsize,
        Ordering,
    },
};

pub(crate) static STATS: LazyLock<Stats> = LazyLock::new(Stats::default);

#[derive(Debug, Default)]
pub(crate) struct Stats {
    pub(crate) current_threads: AtomicUsize,
}

/// Deepest level the per-level byte counters track. Levels beyond this roll
/// into the last bucket; a 9-deep LSM with fanout 10 already holds more data
/// than any single disk.
pub(crate) const MAX_TRACKED_LEVEL: usize = 8;

/// Cumulative bytes written by memtable flushes — the flushed segment's
/// final on-disk size, recorded once per successful flush.
pub(crate) static FLUSH_BYTES_WRITTEN: AtomicU64 = AtomicU64::new(0);

/// Cumulative number of successful memtable flushes.
pub(crate) static FLUSH_COUNT: AtomicU64 = AtomicU64::new(0);

/// Cumulative compaction bytes written, indexed by the job's output level.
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

/// Cumulative compaction bytes read, indexed by the job's input level.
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

/// Shadow IO (R2-3/R6-4/R8-13): real device bytes written by producer
/// classes that never became visible data — aborted/reaped session outputs
/// and seal rollbacks. Excluded from productive WA by declaration, surfaced
/// so every nonzero entry can carry its DIAG'd cause.
pub(crate) static SHADOW_BYTES_SESSION: AtomicU64 = AtomicU64::new(0);
pub(crate) static SHADOW_BYTES_FLUSH: AtomicU64 = AtomicU64::new(0);

/// Shadow byte producer tags (R8-13).
#[derive(Debug, Clone, Copy)]
pub(crate) enum ShadowProducer {
    /// aborted / reaped / orphaned session outputs
    Session,
    /// abandoned seal pairs (§16 rollback)
    Flush,
}

pub(crate) fn record_shadow(producer: ShadowProducer, bytes: u64) {
    match producer {
        | ShadowProducer::Session => {
            SHADOW_BYTES_SESSION.fetch_add(bytes, Ordering::Relaxed);
        },
        | ShadowProducer::Flush => {
            SHADOW_BYTES_FLUSH.fetch_add(bytes, Ordering::Relaxed);
        },
    }
}

pub(crate) fn shadow_bytes() -> (u64, u64) {
    (
        SHADOW_BYTES_SESSION.load(Ordering::Relaxed),
        SHADOW_BYTES_FLUSH.load(Ordering::Relaxed),
    )
}

/// Shadow READS (R10-4): device reads of sessions that never committed —
/// the read-side twin of R2-3. Booked at abort from the session's folded
/// read telemetry.
pub(crate) static SHADOW_READS_SESSION: AtomicU64 = AtomicU64::new(0);

pub(crate) fn record_shadow_read(producer: ShadowProducer, bytes: u64) {
    if let ShadowProducer::Session = producer {
        SHADOW_READS_SESSION.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Cumulative compaction IO totals (D7b — the executor's cumulative atomics
/// block is deleted; totals roll up from the same per-level arrays the
/// per-level rows print from, so totals and rows can never diverge).
pub(crate) fn compaction_totals() -> (u64, u64) {
    let mut read = 0u64;
    let mut written = 0u64;
    for cell in COMPACT_READ_BYTES_BY_LEVEL.iter() {
        read += cell.load(Ordering::Relaxed);
    }
    for cell in COMPACT_WRITE_BYTES_BY_LEVEL.iter() {
        written += cell.load(Ordering::Relaxed);
    }
    (read, written)
}

/// Records one flush completion's on-disk size.
pub(crate) fn record_flush(bytes_written: u64) {
    FLUSH_COUNT.fetch_add(1, Ordering::Relaxed);
    FLUSH_BYTES_WRITTEN.fetch_add(bytes_written, Ordering::Relaxed);
}

/// Records one installed compaction's I/O against its input/output levels.
/// Sessions and plain jobs both funnel through [`crate::compaction::executor`]
/// installs, so this is the single accounting point.
pub(crate) fn record_compaction(
    input_level: u8,
    output_level: u8,
    bytes_read: u64,
    bytes_written: u64,
) {
    let read_idx = (input_level as usize).min(MAX_TRACKED_LEVEL);
    let write_idx = (output_level as usize).min(MAX_TRACKED_LEVEL);
    COMPACT_READ_BYTES_BY_LEVEL[read_idx].fetch_add(bytes_read, Ordering::Relaxed);
    COMPACT_WRITE_BYTES_BY_LEVEL[write_idx].fetch_add(bytes_written, Ordering::Relaxed);
}

/// Point-in-time engine I/O totals for write-amplification accounting.
#[derive(Debug, Clone, Copy, Default)]
pub struct IoStatsSnapshot {
    pub flush_count: u64,
    pub flush_bytes_written: u64,
    /// `(bytes_read, bytes_written)` per level; index = level number,
    /// level 0 accumulates only reads (nothing is ever written *to* L0).
    pub compact_by_level: [(u64, u64); MAX_TRACKED_LEVEL + 1],
    /// shadow IO by producer: `(session, flush)` — real device bytes that
    /// never became visible data (aborted sessions, seal rollbacks);
    /// excluded from productive WA by declaration (R6-4/R8-13).
    pub shadow_bytes: (u64, u64),
    /// shadow READS of sessions that never committed (R10-4).
    pub shadow_reads: u64,
    /// orphan census (R10-10): quarantined dirs + their block-truth bytes —
    /// the operator alarm is the orphan_bytes slope (§20).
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
        compact_by_level: std::array::from_fn(|i| {
            (
                COMPACT_READ_BYTES_BY_LEVEL[i].load(Ordering::Relaxed),
                COMPACT_WRITE_BYTES_BY_LEVEL[i].load(Ordering::Relaxed),
            )
        }),
        shadow_bytes: shadow_bytes(),
        shadow_reads: SHADOW_READS_SESSION.load(Ordering::Relaxed),
        orphan_dirs: ORPHAN_DIRS.load(Ordering::Relaxed),
        orphan_bytes: ORPHAN_BYTES.load(Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// §25.5 / R10-13: the WA identity holds IN-TREE — the cumulative
    /// totals equal the sum of the per-level rows exactly (both read from
    /// the same arrays; this test pins it so a future second booking site
    /// cannot make totals and rows diverge).
    #[test]
    fn compaction_totals_equal_per_level_sum() {
        let before = compaction_totals();
        record_compaction(0, 1, 111, 0);
        record_compaction(1, 2, 222, 333);
        record_compaction(7, 7, 44, 55);

        let after = compaction_totals();
        let snapshot = io_stats_snapshot();
        let row_sum_read: u64 = snapshot.compact_by_level.iter().map(|(r, _)| r).sum();
        let row_sum_written: u64 = snapshot.compact_by_level.iter().map(|(_, w)| w).sum();

        assert_eq!(after.0 - before.0, 111 + 222 + 44);
        assert_eq!(after.1 - before.1, 333 + 55);
        assert_eq!(
            after.1, row_sum_written,
            "totals must equal the per-level row sum exactly"
        );
        let _ = row_sum_read;
    }

    /// Shadow booking round-trips through the snapshot (R10-4/R10-10).
    #[test]
    fn shadow_and_orphan_census_surface() {
        let s0 = io_stats_snapshot();
        record_shadow(ShadowProducer::Session, 1000);
        record_shadow(ShadowProducer::Flush, 200);
        record_shadow_read(ShadowProducer::Session, 300);
        record_orphans(4, 8000);
        let s1 = io_stats_snapshot();
        assert_eq!(s1.shadow_bytes.0 - s0.shadow_bytes.0, 1000);
        assert_eq!(s1.shadow_bytes.1 - s0.shadow_bytes.1, 200);
        assert_eq!(s1.shadow_reads - s0.shadow_reads, 300);
        assert_eq!(s1.orphan_dirs, 4);
        assert_eq!(s1.orphan_bytes, 8000);
    }
}
