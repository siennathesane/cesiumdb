// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! IO-X flush sweeper (IO_LAYERING_DESIGN §4, SM-S + SM-X): the dedicated IO
//! thread that owns every blocking syscall on the flush install path.
//!
//! The background flusher enqueues a sealed segment and moves on; this thread
//! performs, per job and in contract order:
//!
//! 1. **segment-tree fsync** — the durability gate for the WAL reclaim below
//!    (only when a WAL exists: this fsync exists to attest the segment before
//!    its memtable's WAL generation may be reclaimed).
//! 2. **manifest sync** — the flush edit becomes durable BEFORE the reclaim.
//!    The flusher only appends the edit to the manifest's buffer, so without
//!    this step a power loss could durably hold the HIGHWATER advance and the
//!    WAL unlink while the manifest edit was still unsynced bytes: recovery
//!    would find neither the manifest reference nor the WAL to replay.
//! 3. **WAL GC** — HIGHWATER advance + contiguous unlink, via the shared
//!    `gc_after_flush` helper.
//!
//! Foreground threads never issue these syscalls (P1/P2: one blocking call
//! site per pipeline; kernel throttling stalls this thread alone).

use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{
        atomic::{
            AtomicBool,
            Ordering,
        },
        Arc,
    },
    thread,
    time::Duration,
};

use parking_lot::{
    Condvar,
    Mutex,
};

use crate::{
    manifest_writer::ManifestWriter,
    wal::{
        fsync_segment_tree,
        WalManager,
    },
};

/// Liveness backstop for the parked sweeper (P3: timeouts re-evaluate state,
/// they never poll) and the pause between retries of a failing job.
const BACKSTOP: Duration = Duration::from_millis(50);

/// Hand-off queue for sealed flush jobs: `(memtable generation, segment dir)`.
/// Unbounded by design — the flusher can only enqueue a memtable that writers
/// have already frozen, so this queue tracks the frozen-memtable bound, never
/// the write rate (SM-BP formalizes the zones in M3).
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
    /// caller moves on immediately (Sealed → SyncQueued).
    pub(crate) fn enqueue(&self, memtable_id: u64, segment_dir: PathBuf) {
        self.queue.lock().push_back((memtable_id, segment_dir));
        self.cv.notify_one();
    }

    /// Sweeper loop: parks on the queue, drains jobs, and exits only once
    /// `shutdown` is set AND every enqueued job has been processed (DRAINING:
    /// everything durable before exit).
    pub(crate) fn run(
        &self,
        manifest: Option<Arc<Mutex<ManifestWriter>>>,
        wal: Option<Arc<WalManager>>,
        shutdown: &AtomicBool,
    ) {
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

            // Step 1: segment-tree fsync — the reclaim gate. Skipped when no
            // WAL exists (nothing to attest) and in the Off tier (the WAL
            // there is never fsynced, so the attest buys no guarantee the
            // tier promises — and it is the engine's largest synchronous
            // I/O burst; see WalManager::flush_attest_required).
            if let Some(ref wal) = wal {
                if wal.flush_attest_required() {
                    if let Err(e) = fsync_segment_tree(&segment_dir, wal.io()) {
                        tracing::error!(
                            error = ?e,
                            dir = %segment_dir.display(),
                            "sweeper: segment fsync failed; retaining wal for replay"
                        );
                        self.requeue_or_drop(memtable_id, segment_dir, shutdown);
                        continue;
                    }
                }
            }

            // Step 2: manifest sync — the flush edit is durable before the
            // memtable's WAL generation may be reclaimed. Syncing here covers
            // every edit appended so far, including compaction bursts.
            if let Some(ref manifest) = manifest {
                if let Err(e) = manifest.lock().sync() {
                    tracing::error!(
                        error = ?e,
                        dir = %segment_dir.display(),
                        "sweeper: manifest sync failed; retaining wal for replay"
                    );
                    self.requeue_or_drop(memtable_id, segment_dir, shutdown);
                    continue;
                }
            }

            // Step 3: the reclaim itself. Never fails its caller — internal
            // failures retain the WAL generation and retry on a later pass.
            if let Some(ref wal) = wal {
                wal.gc_after_flush(memtable_id, &segment_dir);
            }
        }
    }

    /// Failure handling for a job whose durability steps did not complete.
    /// While running, retry after a backstop. During shutdown, drop the job:
    /// unsynced manifest edits are covered by `shutdown()`'s final manifest
    /// sync, and a retained WAL generation replays redundantly but safely.
    fn requeue_or_drop(
        &self,
        memtable_id: u64,
        segment_dir: PathBuf,
        shutdown: &AtomicBool,
    ) {
        if shutdown.load(Ordering::Acquire) {
            return;
        }
        self.queue.lock().push_front((memtable_id, segment_dir));
        self.cv.notify_one();
        thread::sleep(BACKSTOP);
    }

    /// Spawns the sweeper thread.
    pub(crate) fn spawn(
        self: &Arc<Self>,
        manifest: Option<Arc<Mutex<ManifestWriter>>>,
        wal: Option<Arc<WalManager>>,
        shutdown: Arc<AtomicBool>,
    ) -> thread::JoinHandle<()> {
        let sweeper = Arc::clone(self);
        thread::spawn(move || {
            sweeper.run(manifest, wal, &shutdown);
        })
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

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

    /// A sealed, openable segment dir with one live key, as the flusher
    /// would leave behind. Recovery replays manifest edits by OPENING the
    /// referenced segment (eager-open integrity check), so the fixture must
    /// produce the real on-disk shape — a fake file here made every recovery
    /// assertion observe a skipped edit.
    fn sealed_segment(base: &std::path::Path, id: u64) -> PathBuf {
        use crate::compact::flush_memtable;
        use crate::hlc::{
            HLC,
            HybridLogicalClock,
        };
        use crate::keypair::{
            KeyBytes,
            ValueBytes,
            DEFAULT_NS,
        };
        use crate::memtable::Memtable;

        let dir = base.join("segments").join(id.to_string());
        fs::create_dir_all(&dir).unwrap();
        let memtable = Arc::new(Memtable::new(id, 64 * 1024));
        let key = format!("key-{id}");
        memtable
            .put(
                KeyBytes::new(DEFAULT_NS, Bytes::from(key.clone()), HybridLogicalClock::new().time()),
                ValueBytes::new(DEFAULT_NS, Bytes::from(format!("value-{id}"))),
            )
            .unwrap();
        memtable.freeze();
        flush_memtable(memtable, dir.clone(), id).unwrap();
        dir
    }

    /// Bounded wait for a predicate: the sweeper runs asynchronously once
    /// spawned, so tests observe completion instead of assuming timing.
    fn wait_for(pred: impl Fn() -> bool, what: &str) {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !pred() {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for {what}"
            );
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn sweeper_syncs_manifest_edit_before_reclaiming_wal() {
        let tmp = tempdir().unwrap();
        let base = tmp.path().to_path_buf();
        let wal_dir = base.join("wal");
        fs::create_dir_all(&wal_dir).unwrap();

        let manifest =
            Arc::new(Mutex::new(ManifestWriter::create(base.clone(), 0).unwrap()));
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

        // A flush of generation 0 lands while the sweeper is not yet running:
        // the manifest edit is appended (buffered only), then the job is
        // enqueued — the flusher-side sequence under test.
        let seg0 = sealed_segment(&base, 0);
        let edit = crate::version::VersionEdit::AddL0Segment {
            segment_id: 0,
            key_range: (b"a".to_vec(), b"b".to_vec()),
            size: 13,
        };
        manifest.lock().append_edit(&edit).unwrap();
        sweeper.enqueue(0, seg0);

        // The spawned-thread path: run() parks until shutdown, so the test
        // observes the reclaim from outside and then drains before exiting.
        let handle = sweeper.spawn(
            Some(Arc::clone(&manifest)),
            Some(Arc::clone(&wal)),
            Arc::clone(&shutdown),
        );
        wait_for(
            || !wal_dir.join(format::file_name(0)).exists(),
            "wal generation 0 reclaim",
        );
        shutdown.store(true, Ordering::Release);
        handle.join().unwrap();

        assert!(
            !wal_dir.join(format::file_name(0)).exists(),
            "wal generation 0 must be reclaimed after tree fsync + manifest sync"
        );
        assert_eq!(
            WalManager::read_high_water(&wal_dir),
            1,
            "HIGHWATER advanced past the reclaimed generation"
        );

        // The manifest edit survived a full reopen (it was synced, not just
        // buffered): recovery must reference segment 0.
        let recovered =
            crate::manifest_reader::ManifestReader::recover_with_quality(&base, 7)
                .unwrap();
        let version_set = recovered.version_set.expect("manifest with one edit");
        assert_eq!(
            version_set.l0.len(),
            1,
            "flush edit durable before wal reclaim"
        );

        wal.shutdown_and_join();
    }

    #[test]
    fn sweeper_without_wal_still_syncs_manifest() {
        let tmp = tempdir().unwrap();
        let base = tmp.path().to_path_buf();

        let manifest =
            Arc::new(Mutex::new(ManifestWriter::create(base.clone(), 0).unwrap()));
        let sweeper = Arc::new(FlushSweeper::new());
        let shutdown = Arc::new(AtomicBool::new(false));

        let seg = sealed_segment(&base, 3);
        let edit = crate::version::VersionEdit::AddL0Segment {
            segment_id: 3,
            key_range: (b"a".to_vec(), b"z".to_vec()),
            size: 13,
        };
        manifest.lock().append_edit(&edit).unwrap();
        sweeper.enqueue(3, seg);

        // run() parks until shutdown; drive it on a thread and observe the
        // synced edit from outside, then drain before exiting.
        let handle = sweeper.spawn(
            Some(Arc::clone(&manifest)),
            None,
            Arc::clone(&shutdown),
        );
        wait_for(
            || {
                crate::manifest_reader::ManifestReader::recover_with_quality(&base, 7)
                    .unwrap()
                    .version_set
                    .is_some_and(|v| !v.l0.is_empty())
            },
            "manifest edit sync",
        );
        shutdown.store(true, Ordering::Release);
        handle.join().unwrap();

        let recovered =
            crate::manifest_reader::ManifestReader::recover_with_quality(&base, 7)
                .unwrap();
        assert_eq!(
            recovered.version_set.expect("edit synced").l0.len(),
            1,
            "no-wal flushes still sync the manifest edit"
        );
    }

    #[test]
    fn sweeper_drains_before_exit_and_survives_failing_job() {
        let tmp = tempdir().unwrap();
        let base = tmp.path().to_path_buf();

        let manifest =
            Arc::new(Mutex::new(ManifestWriter::create(base.clone(), 0).unwrap()));
        let sweeper = Arc::new(FlushSweeper::new());
        let shutdown = Arc::new(AtomicBool::new(false));

        // Job 1 points at a nonexistent segment dir: its tree fsync fails and
        // must not wedge the sweeper — the job is retried while running and
        // dropped under shutdown (retained WAL replays; safe).
        sweeper.enqueue(9, base.join("segments").join("missing"));
        // Job 2 is well-formed and must still complete.
        let seg = sealed_segment(&base, 4);
        sweeper.enqueue(4, seg);
        let edit = crate::version::VersionEdit::AddL0Segment {
            segment_id: 4,
            key_range: (b"a".to_vec(), b"z".to_vec()),
            size: 13,
        };
        manifest.lock().append_edit(&edit).unwrap();

        shutdown.store(true, Ordering::Release);
        sweeper.run(Some(manifest), None, &shutdown);

        let recovered =
            crate::manifest_reader::ManifestReader::recover_with_quality(&base, 7)
                .unwrap();
        assert_eq!(
            recovered.version_set.expect("edit synced").l0.len(),
            1,
            "healthy job behind a failing one still lands"
        );
    }

    #[test]
    fn spawned_sweeper_drains_queue_before_exit() {
        let tmp = tempdir().unwrap();
        let base = tmp.path().to_path_buf();

        let manifest =
            Arc::new(Mutex::new(ManifestWriter::create(base.clone(), 0).unwrap()));
        let sweeper = Arc::new(FlushSweeper::new());
        let shutdown = Arc::new(AtomicBool::new(false));
        let handle = sweeper.spawn(
            Some(Arc::clone(&manifest)),
            None,
            Arc::clone(&shutdown),
        );

        let edit = crate::version::VersionEdit::AddL0Segment {
            segment_id: 1,
            key_range: (b"a".to_vec(), b"z".to_vec()),
            size: 13,
        };
        manifest.lock().append_edit(&edit).unwrap();
        sweeper.enqueue(1, sealed_segment(&base, 1));

        // Signal shutdown BEFORE the sweeper may have seen the job: exit is
        // only legal once the queue is drained, so the edit must be synced.
        shutdown.store(true, Ordering::Release);
        handle.join().unwrap();

        let recovered =
            crate::manifest_reader::ManifestReader::recover_with_quality(&base, 7)
                .unwrap();
        assert_eq!(
            recovered.version_set.expect("edit synced").l0.len(),
            1,
            "job enqueued before shutdown is drained, not dropped"
        );
    }
}
