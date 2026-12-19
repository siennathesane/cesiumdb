// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Compaction — reserved public surface.
//!
//! The compaction engine (admission, sessions, executor, scheduler,
//! registry, runway, recorder, fence tables) has been removed and is being
//! redesigned from the ground up. What remains here:
//!
//! - the public configuration/statistics types whose shape downstream code
//!   compiles against (`SchedulerConfig`, `CompactionStats`),
//! - write-stall telemetry (`stall`), which is writer backpressure, not
//!   compaction: the frozen-memtable gate stays live.
//!
//! The database currently runs as memtables + segments only: flushes
//! append segments, reads merge newest-first, and nothing ever rewrites
//! them. Every compaction entry point is `todo!` until the new design
//! lands.

mod stall;

#[allow(unused_imports)] // reserved: the redesigned compaction will use StallGuard
pub use stall::{
    StallGuard,
    StallMetrics,
    StallSnapshot,
    StallSource,
};

/// Configuration for the compaction scheduler
///
/// Inert placeholder: the fields and defaults are preserved so existing
/// configuration code keeps compiling, but nothing consumes them until the
/// compaction redesign lands.
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// Trigger L0 compaction when this many files accumulate
    pub l0_compaction_trigger: usize,

    /// Stop writes when L0 reaches this many files
    pub l0_stop_writes_trigger: usize,

    /// Target size for output segments (bytes)
    pub target_segment_size: u64,

    /// Minimum score to trigger a compaction
    pub score_threshold: f64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            l0_compaction_trigger: 8,
            l0_stop_writes_trigger: 16,
            target_segment_size: 64 * 1024 * 1024, // 64 MB
            score_threshold: 1.0,
        }
    }
}

/// Statistics about compaction operations
///
/// Inert placeholder: the field set is preserved so existing code keeps
/// compiling. Every counter reads zero while compaction is being
/// redesigned; `Db::compaction_stats()` is `todo!`.
#[derive(Debug, Clone, Default)]
pub struct CompactionStats {
    /// Number of jobs waiting to be processed
    pub queued_jobs: usize,

    /// Number of jobs currently being processed
    pub in_progress_jobs: usize,

    /// Total number of jobs completed
    pub completed_jobs: u64,

    /// Total number of failed compaction jobs
    pub failed_jobs: u64,

    /// Parallel execution utilization (0.0-1.0)
    pub parallel_utilization: f64,

    /// Number of segments pending deletion
    pub pending_deletion_segments: usize,

    /// Cumulative bytes read by compaction jobs
    pub bytes_compacted_read: u64,

    /// Cumulative bytes written by compaction jobs
    pub bytes_compacted_written: u64,

    /// Benign admission bounces (full runway / shutdown / contention):
    /// retried next tick (R6-12)
    pub admission_bounced: u64,

    /// Acquire-then-abort admissions: nonzero = invariant break (R6-12)
    pub admission_rolled_back: u64,

    /// Tier-1 reaper firings: nonzero = accounting broke somewhere (R6-13)
    pub sessions_reaped: u64,
}
