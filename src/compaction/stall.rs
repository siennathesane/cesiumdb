// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Write-stall telemetry, split by source (design M0 / COMPACTION_REPORT
//! finding F6): the L0-stop gate and the frozen-memtable-capacity gate are
//! different failure modes with different fixes. Conflating them made stall
//! attribution impossible — every conclusion about stalls had to be inferred
//! from tail latencies.

use std::sync::atomic::{
    AtomicU64,
    Ordering,
};

/// Monotone stall counters, per source. All loads are Relaxed — these are
/// telemetry, and each field is individually monotone.
#[derive(Debug, Default)]
pub struct StallMetrics {
    /// L0-stop / rail gate (`stall_if_needed`): entry count, cumulative
    /// stalled time, and a gauge of writers currently blocked.
    pub l0_stop_events: AtomicU64,
    pub l0_stop_ns_total: AtomicU64,
    pub l0_stop_writers: AtomicU64,

    /// Frozen-memtable-capacity gate (`wait_for_frozen_capacity`): same
    /// triple. A second, independent stall source that historically was
    /// invisible.
    pub frozen_events: AtomicU64,
    pub frozen_ns_total: AtomicU64,
    pub frozen_writers: AtomicU64,

    /// Writer demand (COMPACTION_UNIFICATION §4): bytes submitted, counted
    /// PRE-delay at the top of `batch()` — deliberately upstream of the
    /// slowdown actuator so the controller never observes its own braking.
    /// Display/telemetry only: it drives no controller output.
    pub demand_bytes: AtomicU64,
    pub demand_ops: AtomicU64,
}

impl StallMetrics {
    /// Records one entry into a stall gate; returns the instant to hand back
    /// to the matching exit.
    pub fn enter(&self, source: StallSource) -> StallGuard<'_> {
        match source {
            | StallSource::L0Stop => {
                self.l0_stop_events.fetch_add(1, Ordering::Relaxed);
                self.l0_stop_writers.fetch_add(1, Ordering::Relaxed);
            },
            | StallSource::Frozen => {
                self.frozen_events.fetch_add(1, Ordering::Relaxed);
                self.frozen_writers.fetch_add(1, Ordering::Relaxed);
            },
        }
        StallGuard {
            metrics: self,
            source,
            entered: std::time::Instant::now(),
        }
    }

    pub fn record_demand(&self, ops: u64, bytes: u64) {
        self.demand_ops.fetch_add(ops, Ordering::Relaxed);
        self.demand_bytes.fetch_add(bytes, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StallSource {
    L0Stop,
    Frozen,
}

/// Exit bookkeeping for one writer's stay inside a stall gate: decrements
/// the gauge and accumulates the stalled duration.
pub struct StallGuard<'a> {
    metrics: &'a StallMetrics,
    source: StallSource,
    entered: Instant,
}

impl Drop for StallGuard<'_> {
    fn drop(&mut self) {
        let ns = self.entered.elapsed().as_nanos() as u64;
        match self.source {
            | StallSource::L0Stop => {
                self.metrics.l0_stop_writers.fetch_sub(1, Ordering::Relaxed);
                self.metrics.l0_stop_ns_total.fetch_add(ns, Ordering::Relaxed);
            },
            | StallSource::Frozen => {
                self.metrics.frozen_writers.fetch_sub(1, Ordering::Relaxed);
                self.metrics.frozen_ns_total.fetch_add(ns, Ordering::Relaxed);
            },
        }
    }
}

use std::time::Instant;

/// Snapshot for `CompactionStats` / bench output.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StallSnapshot {
    pub l0_stop_events: u64,
    pub l0_stop_ns_total: u64,
    pub l0_stop_writers: u64,
    pub frozen_events: u64,
    pub frozen_ns_total: u64,
    pub frozen_writers: u64,
    pub demand_bytes: u64,
    pub demand_ops: u64,
}

impl StallMetrics {
    pub fn snapshot(&self) -> StallSnapshot {
        StallSnapshot {
            l0_stop_events: self.l0_stop_events.load(Ordering::Relaxed),
            l0_stop_ns_total: self.l0_stop_ns_total.load(Ordering::Relaxed),
            l0_stop_writers: self.l0_stop_writers.load(Ordering::Relaxed),
            frozen_events: self.frozen_events.load(Ordering::Relaxed),
            frozen_ns_total: self.frozen_ns_total.load(Ordering::Relaxed),
            frozen_writers: self.frozen_writers.load(Ordering::Relaxed),
            demand_bytes: self.demand_bytes.load(Ordering::Relaxed),
            demand_ops: self.demand_ops.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enter_exit_accumulates_per_source() {
        let m = StallMetrics::default();
        {
            let g = m.enter(StallSource::L0Stop);
            let _ = &g;
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        {
            let _g = m.enter(StallSource::Frozen);
        }
        let s = m.snapshot();
        assert_eq!(s.l0_stop_events, 1);
        assert_eq!(s.l0_stop_writers, 0, "gauge released on drop");
        assert!(s.l0_stop_ns_total > 0);
        assert_eq!(s.frozen_events, 1);
        assert_eq!(s.frozen_writers, 0);
    }

    #[test]
    fn demand_is_counted() {
        let m = StallMetrics::default();
        m.record_demand(3, 900);
        m.record_demand(2, 100);
        let s = m.snapshot();
        assert_eq!(s.demand_ops, 5);
        assert_eq!(s.demand_bytes, 1000);
    }
}
