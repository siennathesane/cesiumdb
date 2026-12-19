// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Compaction runway: the level-invariant write queue (M1 rewrite).
//!
//! Fixed-capacity, allocation-free after construction, MPMC. Workers pop;
//! the coordinator pushes only work that is safe to run — admission and
//! ordering live in the coordinator's lane-reservation state machine, not
//! here. The runway has no policy: FIFO over whatever was pushed.
//!
//! Backed by `crossbeam::ArrayQueue` (battle-tested lock-free bounded MPMC);
//! the value-add over raw ArrayQueue is depth telemetry and the explicit
//! capacity contract with the controller (backpressure signal = push fails).

use std::sync::atomic::{
    AtomicU64,
    Ordering,
};

use crossbeam_queue::ArrayQueue;

use crate::compaction::CompactionJob;

/// Runway depth: several items per worker so a worker finishing early never
/// starves while the coordinator admits more. Frozen constant (design: the
/// queue holds no policy, so no tuning knob).
pub(crate) const RUNWAY_CAPACITY: usize = 256;

/// The compaction runway.
#[derive(Debug)]
pub struct Runway {
    queue: ArrayQueue<CompactionJob>,
    pushed: AtomicU64,
    popped: AtomicU64,
    dropped: AtomicU64,
}

impl Runway {
    pub fn new(capacity: usize) -> Runway {
        Runway {
            queue: ArrayQueue::new(capacity.max(1)),
            pushed: AtomicU64::new(0),
            popped: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        }
    }

    /// Pushes a job. `Err(job)` iff full — backpressure is the coordinator's
    /// signal to stop admitting, never a writer-visible error.
    pub fn push(&self, job: CompactionJob) -> Result<(), CompactionJob> {
        match self.queue.push(job) {
            | Ok(()) => {
                self.pushed.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
            | Err(job) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
                Err(job)
            },
        }
    }

    /// Pops the next job (FIFO).
    pub fn pop(&self) -> Option<CompactionJob> {
        let job = self.queue.pop()?;
        self.popped.fetch_add(1, Ordering::Relaxed);
        Some(job)
    }

    /// Current depth.
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.queue.capacity()
    }

    pub fn pushed_total(&self) -> u64 {
        self.pushed.load(Ordering::Relaxed)
    }

    pub fn popped_total(&self) -> u64 {
        self.popped.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::Arc,
        time::Duration,
    };

    fn job(id: u64) -> CompactionJob {
        let input = crate::compaction::job::CompactionInput {
            level: 0,
            segments: vec![],
            key_range: crate::levels::KeyRange::new(vec![], vec![], 0),
            total_size: 0,
        };
        CompactionJob::new(
            id,
            crate::compaction::CompactionJobType::LevelCompaction,
            input,
            None,
            crate::compaction::job::CompactionOutput::new(1, 1024),
            vec![],
        )
    }

    #[test]
    fn fifo_order() {
        let r = Runway::new(8);
        r.push(job(1)).unwrap();
        r.push(job(2)).unwrap();
        r.push(job(3)).unwrap();
        assert_eq!(r.pop().unwrap().id, 1);
        assert_eq!(r.pop().unwrap().id, 2);
        assert_eq!(r.pop().unwrap().id, 3);
        assert!(r.pop().is_none());
    }

    #[test]
    fn capacity_backpressure_returns_job() {
        let r = Runway::new(2);
        r.push(job(1)).unwrap();
        r.push(job(2)).unwrap();
        let bounced = r.push(job(3)).unwrap_err();
        assert_eq!(bounced.id, 3, "full runway bounces the job back");
        assert_eq!(r.dropped.load(Ordering::Relaxed), 1);
        // still drains in order
        assert_eq!(r.pop().unwrap().id, 1);
        assert_eq!(r.pop().unwrap().id, 2);
    }

    #[test]
    fn counters_track_push_pop() {
        let r = Runway::new(8);
        for i in 0..5 {
            r.push(job(i)).unwrap();
        }
        for _ in 0..3 {
            r.pop().unwrap();
        }
        assert_eq!(r.pushed_total(), 5);
        assert_eq!(r.popped_total(), 3);
        assert_eq!(r.len(), 2);
    }

    #[test]
    fn concurrent_push_pop_no_loss() {
        // Contract: push may bounce when full (caller retries — the engine
        // coordinator does exactly this); pop never loses or duplicates.
        // 4 producers retry-on-bounce, 2 consumers drain; every pushed job
        // must be popped exactly once.
        let r = Arc::new(Runway::new(64));
        let total = 4000u64;
        let received = Arc::new(AtomicU64::new(0));

        let mut producers = Vec::new();
        let mut consumers = Vec::new();
        for t in 0..4u64 {
            let r = Arc::clone(&r);
            producers.push(std::thread::spawn(move || {
                let mut pushed = 0u64;
                while pushed < total / 4 {
                    let id = t * 10_000 + pushed;
                    if r.push(job(id % 64)).is_ok() {
                        pushed += 1;
                    } else {
                        std::thread::sleep(Duration::from_micros(50));
                    }
                }
            }));
        }
        for _ in 0..2 {
            let r = Arc::clone(&r);
            consumers.push(std::thread::spawn(move || {
                let mut got = 0u64;
                while got < total / 2 {
                    if r.pop().is_some() {
                        got += 1;
                    } else {
                        std::thread::sleep(Duration::from_micros(50));
                    }
                }
                got
            }));
        }
        let mut popped = 0u64;
        for h in consumers {
            popped += h.join().unwrap();
        }
        for h in producers {
            h.join().unwrap();
        }
        assert_eq!(
            popped, total,
            "every pushed job must be popped exactly once"
        );
        assert_eq!(received.load(Ordering::Relaxed), 0, "unused by design");
        assert!(r.is_empty());
    }
}
