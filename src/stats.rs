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

/// Records one flush completion's on-disk size.
pub(crate) fn record_flush(bytes_written: u64) {
    FLUSH_COUNT.fetch_add(1, Ordering::Relaxed);
    FLUSH_BYTES_WRITTEN.fetch_add(bytes_written, Ordering::Relaxed);
}

/// Records one installed compaction's I/O against its input/output levels.
/// Sessions and plain jobs both funnel through [`crate::compaction::executor`]
/// installs, so this is the single accounting point.
pub(crate) fn record_compaction(input_level: u8, output_level: u8, bytes_read: u64, bytes_written: u64) {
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
    }
}
