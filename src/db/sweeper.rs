// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! IO-X flush sweeper — RECLAIM-ONLY (COMPACTION_DATAFLOW §15.3, R7-4).
//!
//! Durability moved to the seal (state.rs `seal_memtable`): the seal owns
//! the segment-tree fsync and its manifest add lands via `commit_burst`
//! (one sync, truncating containment). This thread therefore owns exactly
//! one step, and only on the seal's explicit post-commit signal:
//!
//! **WAL GC** — HIGHWATER advance + contiguous unlink. Reclaim can never
//! precede durability, because the signal arrives only after the burst is
//! synced. (DC-1 correction: `gc_after_flush` itself fsyncs the flushed
//! segment tree as step 1 — the reclaim-durability backstop for the Off
//! tier, where `flush_attest_required()` is false and the seal skipped the
//! attest; that fsync lives in the WAL GC helper, not here.)
//! The historical sweeper-owned manifest sync is deleted; a sweeper that
//! could fail was a head-of-line poisoner.

use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{
            AtomicBool,
            Ordering,
        },
    },
    thread::{
        JoinHandle,
        spawn,
    },
    time::Duration,
};

use parking_lot::{
    Condvar,
    Mutex,
};

use crate::wal::WalManager;

/// Liveness backstop for the parked sweeper.
const BACKSTOP: Duration = Duration::from_millis(50);

/// Hand-off queue for sealed flush jobs: `(memtable generation, segment dir)`.
/// Unbounded by design — the flusher can only enqueue a memtable that writers
/// have already frozen, so this queue tracks the frozen-memtable bound, never
/// the write rate.
#[derive(Default)]
pub(crate) struct FlushSweeper {
    queue: Mutex<VecDeque<(u64, PathBuf)>>,
    cv: Condvar,
}

impl FlushSweeper {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Hand a sealed flush off to the sweeper. Never blocks on disk — the
    /// caller moves on immediately. Called ONLY after the seal's manifest
    /// burst is durable, so reclaim is always safe to run.
    pub(crate) fn enqueue(&self, memtable_id: u64, segment_dir: PathBuf) {
        self.queue.lock().push_back((memtable_id, segment_dir));
        self.cv.notify_one();
    }

    /// Sweeper loop: parks on the queue, reclaims, and exits only once
    /// `shutdown` is set AND every enqueued job has been reclaimed.
    pub(crate) fn run(&self, wal: Option<Arc<WalManager>>, shutdown: &AtomicBool) {
        loop {
            let job = {
                let mut queue = self.queue.lock();
                loop {
                    if let Some(job) = queue.pop_front() {
                        break Some(job);
                    }
                    if shutdown.load(Ordering::Acquire) {
                        break None;
                    }
                    self.cv.wait_for(&mut queue, BACKSTOP);
                }
            };

            let Some((memtable_id, segment_dir)) = job else {
                return;
            };

            // No WAL ⇒ nothing to reclaim (the seal already made everything
            // durable; L0 segments have no WAL generations).
            if let Some(ref wal) = wal {
                wal.gc_after_flush(memtable_id, &segment_dir);
            }
        }
    }

    /// Spawns the sweeper thread.
    pub(crate) fn spawn(
        self: &Arc<Self>,
        wal: Option<Arc<WalManager>>,
        shutdown: Arc<AtomicBool>,
    ) -> JoinHandle<()> {
        let sweeper = Arc::clone(self);
        spawn(move || {
            sweeper.run(wal, &shutdown);
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        thread,
    };

    use bytes::Bytes;
    use tempfile::tempdir;

    use super::*;
    use crate::wal::format;

    fn put(ns: u64, ts: u128, key: &[u8], val: &[u8]) -> crate::wal::format::WalOp {
        crate::wal::format::WalOp::Put {
            ns,
            ts,
            key: Bytes::copy_from_slice(key),
            value: Bytes::copy_from_slice(val),
        }
    }

    /// A sealed, openable segment dir with one live key, as the seal would
    /// leave behind.
    fn sealed_segment(base: &std::path::Path, id: u64) -> PathBuf {
        use crate::{
            db::flush::flush_memtable,
            encoding::{
                hlc::{
                    HLC,
                    HybridLogicalClock,
                },
                keypair::{
                    DEFAULT_NS,
                    KeyBytes,
                    ValueBytes,
                },
            },
            memtable::Memtable,
        };

        let dir = base.join("segments").join(id.to_string());
        fs::create_dir_all(&dir).unwrap();
        let memtable = Arc::new(Memtable::new(id, 64 * 1024));
        let key = format!("key-{id}");
        memtable
            .put(
                KeyBytes::new(
                    DEFAULT_NS,
                    Bytes::from(key.clone()),
                    HybridLogicalClock::new().time(),
                ),
                ValueBytes::new(DEFAULT_NS, Bytes::from(format!("value-{id}"))),
            )
            .unwrap();
        memtable.freeze();
        flush_memtable(memtable, dir.clone(), id).unwrap();
        dir
    }

    /// The sweeper reclaims the WAL generation after the seal's signal, and
    /// drains before exit even when shutdown is signalled first.
    #[test]
    fn sweeper_reclaims_after_seal_signal() {
        let tmp = tempdir().unwrap();
        let base = tmp.path().to_path_buf();
        let wal_dir = base.join("wal");
        fs::create_dir_all(&wal_dir).unwrap();

        let lock = WalManager::acquire_lock(&wal_dir).unwrap();
        let opts = crate::wal::WalOptions {
            sync_mode: crate::wal::WalSyncMode::Off,
            fsync_interval: Duration::from_millis(20),
            segment_size: 8 * 1024 * 1024,
            buffer_bytes: 64 * 1024 * 1024,
        };
        let wal = Arc::new(WalManager::open(wal_dir.clone(), opts, lock, 0, None).unwrap());

        // generation 0 active; rotate to 1 so generation 0 is reclaimable
        wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
        wal.request_rotate(1);
        wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap();

        let sweeper = Arc::new(FlushSweeper::new());
        let shutdown = Arc::new(AtomicBool::new(false));

        let seg0 = sealed_segment(&base, 0);
        sweeper.enqueue(0, seg0);

        let handle = sweeper.spawn(Some(Arc::clone(&wal)), Arc::clone(&shutdown));
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while wal_dir.join(format::file_name(0)).exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for reclaim"
            );
            thread::sleep(Duration::from_millis(10));
        }
        shutdown.store(true, Ordering::Release);
        handle.join().unwrap();

        assert_eq!(
            WalManager::read_high_water(&wal_dir),
            1,
            "HIGHWATER advanced past the reclaimed generation"
        );
        wal.shutdown_and_join();
    }

    #[test]
    fn sweeper_without_wal_is_a_no_op_drain() {
        let tmp = tempdir().unwrap();
        let base = tmp.path().to_path_buf();
        let sweeper = Arc::new(FlushSweeper::new());
        let shutdown = Arc::new(AtomicBool::new(false));

        let seg = sealed_segment(&base, 3);
        let seg_check = seg.clone();
        sweeper.enqueue(3, seg);
        shutdown.store(true, Ordering::Release);
        sweeper.run(None, &shutdown);

        // no WAL: the segment dir is untouched by the sweeper
        assert!(
            seg_check.exists(),
            "reclaim-only sweeper without a wal does nothing"
        );
    }
}
