// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! WAL garbage collection (WAL_DESIGN §7.4): unlink flushed generations
//! contiguously, behind durable HIGHWATER advances. Shared by the background
//! flusher and `drain_frozen_memtables` via [`super::WalManager
//! ::gc_after_flush`]. Split out of the manager module to keep each file
//! under the size budget; the logic is unchanged from the stability design.

use std::{
    collections::BTreeMap,
    io::ErrorKind,
    path::{
        Path,
        PathBuf,
    },
    sync::atomic::Ordering,
};

use super::{
    WalManager,
    fsync_segment_tree,
};
use crate::wal::format::parse_file_name;

impl WalManager {
    /// Queues a flushed memtable generation for GC with its segment dir
    /// (the shared helper used by BOTH
    /// the background flusher and `drain_frozen_memtables`). Runs contiguous
    /// GC passes. Never fails a caller: every abort is a logged liveness retry.
    pub fn gc_after_flush(&self, memtable_id: u64, segment_dir: &Path) {
        self.shared
            .gc_backlog
            .lock()
            .push((memtable_id, segment_dir.to_path_buf()));
        self.run_gc_passes();
    }

    /// All WAL data-file images on disk keyed by parent generation
    /// (`segments/*/` under the wal dir; `.corrupt` never matches —
    fn list_wal_files(&self) -> BTreeMap<u64, Vec<PathBuf>> {
        let mut files: BTreeMap<u64, Vec<PathBuf>> = BTreeMap::new();
        let names = match self.shared.io.read_dir_names(&self.shared.wal_dir) {
            | Ok(names) => names,
            | Err(_) => {
                tracing::error!("wal gc: read_dir failed; treating wal dir as empty");
                Vec::new()
            },
        };
        for name in names {
            if let Some((id, _part)) = parse_file_name(&name) {
                files
                    .entry(id)
                    .or_default()
                    .push(self.shared.wal_dir.join(&name));
            }
        }
        files
    }

    /// GC passes in ascending generation order:
    /// 1. segment durability: fsync the flushed segment's files +
    ///    `segments/<id>/` + `segments/` (dirent durability). Failure ⇒
    ///    liveness: log, retain the WAL file, retry next pass.
    /// 2. contiguity: every generation between gc_next and N must be absent
    ///    (already unlinked or never created) before N may be unlinked; N ≥
    ///    active generation ⇒ defer (liveness guard: the leader may still hold
    ///    the file open for stragglers).
    /// 3. HIGHWATER write + fdatasync + dir fsync — all under the gc mutex so
    ///    HIGHWATER is single-writer end to end. Any error ⇒ keep file, retry
    ///    (correctness-neutral; replay is idempotent).
    /// 4. fdatasync every part of the file (Group/Off tails).
    /// 5. unlink every part; fsync wal dir.
    fn run_gc_passes(&self) {
        loop {
            let next = {
                let mut backlog = self.shared.gc_backlog.lock();
                if backlog.is_empty() {
                    return;
                }
                backlog.sort_by_key(|(id, _)| *id);
                backlog.remove(0)
            };
            let (next_id, segment_dir) = next;

            // step 1: segment + directory durability
            if let Err(e) = fsync_segment_tree(&segment_dir, &*self.shared.io) {
                tracing::error!(
                    error = ?e,
                    dir = %segment_dir.display(),
                    "wal gc: segment fsync failed; retaining wal files for retry"
                );
                self.shared
                    .metrics
                    .gc_retries
                    .fetch_add(1, Ordering::Relaxed);
                self.shared.gc_backlog.lock().push((next_id, segment_dir));
                return;
            }

            // gc_next semantics: every generation < gc_next is attested
            // durably flushed and reclaimed
            let mut gc_next = self.shared.gc_state.lock();

            if next_id < *gc_next {
                // already unlinked (double-flush race): idempotent drop
                continue;
            }

            // step 2: contiguity — an older generation still on disk blocks
            let files = self.list_wal_files();
            let mut blocked = false;
            for g in (*gc_next)..next_id {
                if files.contains_key(&g) {
                    blocked = true;
                    break;
                }
            }
            if blocked {
                self.shared
                    .metrics
                    .gc_retries
                    .fetch_add(1, Ordering::Relaxed);
                self.shared.gc_backlog.lock().push((next_id, segment_dir));
                return;
            }
            if !files.contains_key(&next_id) {
                // nothing on disk for this generation: advance past it
                *gc_next = next_id + 1;
                continue;
            }

            // liveness guard: the committer may still hold this file open
            if next_id >= self.shared.active_generation.load(Ordering::Acquire) {
                self.shared
                    .metrics
                    .gc_deferred
                    .fetch_add(1, Ordering::Relaxed);
                self.shared.gc_backlog.lock().push((next_id, segment_dir));
                return;
            }

            // step 3: advance HIGHWATER durably (gc mutex held: single
            // writer); stores next_id + 1 = the next unlink candidate
            if let Err(e) = self
                .shared
                .io
                .write_highwater(&self.shared.wal_dir, next_id + 1)
            {
                tracing::error!(error = ?e, "wal gc: HIGHWATER write failed; retaining wal files for retry");
                self.shared
                    .metrics
                    .gc_retries
                    .fetch_add(1, Ordering::Relaxed);
                self.shared.gc_backlog.lock().push((next_id, segment_dir));
                return;
            }

            // step 4: fdatasync every part
            if let Some(parts) = files.get(&next_id) {
                for part in parts {
                    if let Ok(f) = self.shared.io.open_rw(part, false) {
                        let _ = self.shared.io.sync_data(&f);
                    }
                }
            }

            // step 5: unlink every part; fsync wal dir
            if let Some(parts) = files.get(&next_id) {
                for part in parts {
                    match self.shared.io.remove(part) {
                        | Ok(()) => {
                            self.shared
                                .metrics
                                .gc_files_unlinked
                                .fetch_add(1, Ordering::Relaxed);
                        },
                        | Err(e) if e.kind() == ErrorKind::NotFound => {},
                        | Err(e) => {
                            tracing::error!(error = ?e, file = %part.display(), "wal gc: unlink failed");
                        },
                    }
                }
            }
            let _ = self.shared.io.fsync_dir(&self.shared.wal_dir);
            *gc_next = next_id + 1;
            self.shared
                .metrics
                .gc_passes
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}
