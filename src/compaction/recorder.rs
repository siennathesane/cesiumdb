// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Per-slice allocated-id recorder (COMPACTION_DATAFLOW §13, R5-3a/R6-3/R6-4a).
//!
//! One recorder travels with each slice job and is shared with the session
//! state, so every id an output writer allocates is known even when the slice
//! vanishes mid-write (panic, cancel, lost job): the reaper folds the Arcs it
//! holds, the abort path folds the ones in the table — no written dir can
//! escape being marked for deletion.
//!
//! One timing rule (R8-4): `(id, 0)` is recorded at ALLOCATION — before the
//! output dir exists — and the entry's bytes are patched at roll close, at
//! Err, or at cancel. A panic between allocation and close therefore still
//! leaves the id recorded.

use std::sync::{
    Arc,
    atomic::{
        AtomicBool,
        Ordering,
    },
};

use parking_lot::Mutex;

/// `(segment_id, bytes_written)` pairs for one slice's output rolls.
pub(crate) type RollPairs = Vec<(u64, u64)>;

/// Shared per-slice recorder: the Arc IS the id store (R8 completeness — the
/// earlier `allocated_ids: Vec<u64>` session field is superseded by these).
///
/// `retired` is the shadow-ledger's booked-marker (R10-1/R10-3): an abort
/// books a recorder's bytes exactly once, then retires it — a late path
/// (fail_slice / Orphaned) seeing the flag knows the abort's snapshot
/// already covered those bytes and books nothing for them again.
#[derive(Debug, Clone, Default)]
pub(crate) struct RollRecorder {
    pairs: Arc<Mutex<RollPairs>>,
    retired: Arc<AtomicBool>,
}

impl RollRecorder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Records `(id, 0)` at allocation. Idempotent per id: a re-record keeps
    /// the existing entry's byte count.
    pub(crate) fn record_alloc(&self, id: u64) {
        let mut pairs = self.pairs.lock();
        if !pairs.iter().any(|(eid, _)| *eid == id) {
            pairs.push((id, 0));
        }
    }

    /// Patches the bytes of `id` (roll close / Err / cancel).
    pub(crate) fn patch_bytes(&self, id: u64, bytes: u64) {
        let mut pairs = self.pairs.lock();
        if let Some(entry) = pairs.iter_mut().find(|(eid, _)| *eid == id) {
            entry.1 = bytes;
        }
    }

    /// Snapshot of every allocated id.
    pub(crate) fn ids(&self) -> Vec<u64> {
        self.pairs.lock().iter().map(|(id, _)| *id).collect()
    }

    /// Total bytes recorded across all rolls (shadow booking, R6-4).
    pub(crate) fn total_bytes(&self) -> u64 {
        self.pairs.lock().iter().map(|(_, b)| b).sum()
    }

    /// Marks this recorder's bytes as already booked in the shadow ledger.
    pub(crate) fn retire(&self) {
        self.retired.store(true, Ordering::Release);
    }

    /// True once an abort has booked (and retired) this recorder.
    pub(crate) fn is_retired(&self) -> bool {
        self.retired.load(Ordering::Acquire)
    }
}

/// Cancellation flag handed to a slice: abort/reaper paths set it through
/// their own Arc BEFORE touching the sessions table, and the executing slice
/// observes its clone at the next roll boundary — no sessions-mutex traffic
/// on the worker path (R7-7).
pub(crate) type CancelFlag = Arc<AtomicBool>;

pub(crate) fn new_cancel() -> CancelFlag {
    Arc::new(AtomicBool::new(false))
}

pub(crate) fn is_cancelled(cancel: &CancelFlag) -> bool {
    cancel.load(Ordering::Acquire)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_is_idempotent_and_preserves_bytes() {
        let r = RollRecorder::new();
        r.record_alloc(7);
        r.patch_bytes(7, 512);
        r.record_alloc(7);
        assert_eq!(r.ids(), vec![7]);
        assert_eq!(r.pairs.lock().clone(), vec![(7, 512)]);
    }

    #[test]
    fn ids_reflect_patches() {
        let r = RollRecorder::new();
        r.record_alloc(1);
        r.record_alloc(2);
        r.patch_bytes(1, 100);
        r.patch_bytes(2, 250);
        assert_eq!(r.ids(), vec![1, 2]);
        assert_eq!(r.pairs.lock().iter().map(|(_, b)| b).sum::<u64>(), 350);
    }

    #[test]
    fn patch_of_unknown_id_is_a_no_op() {
        let r = RollRecorder::new();
        r.patch_bytes(9, 10);
        assert!(r.ids().is_empty());
    }

    #[test]
    fn cancel_flag_round_trip() {
        let c = new_cancel();
        assert!(!is_cancelled(&c));
        c.store(true, Ordering::Release);
        assert!(is_cancelled(&c));
    }

    #[test]
    fn clones_share_state() {
        let r = RollRecorder::new();
        let c = new_cancel();
        let (r2, c2) = (r.clone(), c.clone());
        r2.record_alloc(3);
        c2.store(true, Ordering::Release);
        assert_eq!(r.ids(), vec![3]);
        assert!(is_cancelled(&c));
    }
}
