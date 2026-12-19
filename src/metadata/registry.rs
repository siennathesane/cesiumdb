// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Segment registry for lifecycle tracking.
//!
//! Relocated from the removed compaction module. With compaction removed,
//! the registry never deletes live data — segments are only reclaimed when
//! a seal rolls back (self-deleted inline) or when an orphan sweep
//! quarantines them at open. The registry keeps the flushed segments
//! alive, records their on-disk paths, and drains any pending-deletion
//! entries (reserved for the compaction redesign).

use std::{
    collections::{
        HashMap,
        HashSet,
    },
    fs::remove_dir_all,
    path::PathBuf,
    sync::Arc,
};

use parking_lot::RwLock;

use crate::segment::Segment;

/// Registry for tracking live segments and coordinating safe file deletion
///
/// The registry maintains:
/// - Which segments are currently live (in the current version)
/// - A map of segment ID -> (`Arc<Segment>`, `PathBuf`) keeping them alive
/// - A delete queue for segments that should be removed
/// - Physical file deletion when segments are no longer referenced
pub(crate) struct SegmentRegistry {
    /// Base path for the database (used to compute segment paths if not
    /// explicitly stored)
    base_path: PathBuf,

    /// Currently live segment IDs (in the current version)
    live_segments: RwLock<HashSet<u64>>,

    /// Segment ID -> (`Arc<Segment>`, `PathBuf`) mapping
    ///
    /// Keeps segments alive while they're registered. The path is the
    /// directory containing the segment files, used for physical deletion.
    /// When a segment is removed from here and no other references exist,
    /// the directory is deleted.
    segments: RwLock<HashMap<u64, (Arc<Segment>, PathBuf)>>,

    /// Segments pending deletion
    ///
    /// These segments have been removed from the version but may still
    /// be referenced by in-flight jobs or readers.
    pending_deletion: RwLock<HashSet<u64>>,
}

impl SegmentRegistry {
    /// Creates a new empty registry
    pub(crate) fn new(base_path: PathBuf) -> Self {
        Self {
            base_path,
            live_segments: RwLock::new(HashSet::new()),
            segments: RwLock::new(HashMap::new()),
            pending_deletion: RwLock::new(HashSet::new()),
        }
    }

    /// Registers a segment as live
    ///
    /// This should be called when a segment is added to the version.
    /// The `path` is the directory containing the segment files, used
    /// for physical deletion when the segment becomes obsolete.
    pub(crate) fn register(&self, segment: Arc<Segment>, path: PathBuf) {
        let id = segment.id();

        let mut live = self.live_segments.write();
        let mut segments = self.segments.write();

        live.insert(id);
        segments.insert(id, (segment, path));
    }

    /// Marks a segment for deletion
    ///
    /// The segment is removed from the live set but kept in the registry
    /// until all references are dropped.
    #[allow(dead_code)] // reserved for the compaction redesign
    pub(crate) fn mark_for_deletion(&self, segment_id: u64) {
        let mut live = self.live_segments.write();
        let mut pending = self.pending_deletion.write();

        live.remove(&segment_id);
        pending.insert(segment_id);
    }

    /// Returns the number of live segments
    #[allow(dead_code)]
    pub(crate) fn live_count(&self) -> usize {
        self.live_segments.read().len()
    }

    /// Attempts to delete segments pending deletion
    ///
    /// A segment can be deleted if:
    /// 1. It's marked for deletion
    /// 2. There's only 1 Arc reference (the one in the registry)
    ///
    /// Safety: Holds `segments` write lock during both the reference count
    /// check and removal. This prevents `get()` from cloning an Arc between
    /// the check and the removal (TOCTOU race that previously caused SIGBUS).
    ///
    /// Physical file deletion happens after the Arc is dropped, so no mmap
    /// can reference the file.
    ///
    /// Returns `(segments_deleted, bytes_freed)`.
    pub(crate) fn cleanup(&self) -> (usize, u64) {
        // R9-11/R3-9 (carried from the previous design): the registry locks
        // guard ONLY the collection — the `remove_dir_all` unlink runs
        // OUTSIDE them (a cold unlink held across both write locks stalls
        // every register, mark, and get for the unlink's duration).
        let victims: Vec<(u64, Arc<Segment>, PathBuf)> = {
            let mut pending = self.pending_deletion.write();
            let mut segments = self.segments.write();

            // While we hold segments.write(), no reader can clone Arcs.
            // Pending ids absent from the segments map name already-deleted
            // dirs (zombified entries — R5-10): evicted, never counted.
            let mut zombies: Vec<u64> = Vec::new();
            let collected: Vec<(u64, Arc<Segment>, PathBuf)> = pending
                .iter()
                .filter_map(|id| match segments.get(id) {
                    | Some((seg, path)) if Arc::strong_count(seg) == 1 => {
                        Some((*id, Arc::clone(seg), path.clone()))
                    },
                    | Some(_) => None,
                    | None => {
                        zombies.push(*id);
                        None
                    },
                })
                .collect();
            for id in zombies {
                pending.remove(&id);
            }
            for (id, _, _) in &collected {
                pending.remove(id);
                segments.remove(id);
            }
            collected
        };

        let count = victims.len();
        let mut bytes_freed: u64 = 0;
        for (id, segment, path) in victims {
            bytes_freed += segment.size_in_bytes();
            // Arc drops here, unmapping the file safely
            drop(segment);
            // Delete the physical files — OUTSIDE the registry locks
            if path.exists() {
                if let Err(e) = remove_dir_all(&path) {
                    tracing::error!(
                        segment_id = id,
                        path = ?path,
                        error = ?e,
                        "Failed to delete segment directory"
                    );
                } else {
                    tracing::debug!(segment_id = id, path = ?path, "Deleted segment directory");
                }
            }
        }

        (count, bytes_freed)
    }

    /// Returns the base path for segment files
    #[allow(dead_code)]
    pub(crate) fn base_path(&self) -> &PathBuf {
        &self.base_path
    }
}
