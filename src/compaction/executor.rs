//! Compaction executor
//!
//! Executes compaction jobs by:
//! - Merging input segments
//! - Writing output segments
//! - Updating the version set

use std::{
    ops::Bound,
    path::PathBuf,
    sync::Arc,
};

use parking_lot::Mutex;
use thiserror::Error;

use crate::{
    compact::compact_raw_chopped,
    compaction::{
        SegmentRegistry,
        job::{
            CompactionJob,
            CompactionJobType,
        },
    },
    errs::SegmentError,
    levels::KeyRange,
    manifest_writer::ManifestWriter,
    segment::Segment,
    version::{
        VersionEdit,
        VersionManager,
    },
};

/// Compaction executor errors
#[derive(Error, Debug)]
pub enum ExecutorError {
    #[error("Segment error: {0}")]
    SegmentError(#[from] SegmentError),

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("Manifest error: {0}")]
    Manifest(#[from] crate::errs::ManifestError),

    #[error("Job aborted: version changed")]
    VersionChanged,

    #[error("No input segments")]
    NoInputSegments,

    #[error("Install rejected: outputs violate level disjointness (INV8)")]
    OverlapRejected,

    #[error("Slice cancelled by session abort/reaper")]
    Cancelled,
}

/// Result of a compaction job execution
pub struct CompactionResult {
    /// Output segments created
    pub output_segments: Vec<Arc<Segment>>,

    /// Key ranges of output segments
    pub output_ranges: Vec<KeyRange>,

    /// Segments that were compacted (to be deleted)
    pub inputs_to_delete: Vec<u64>,

    /// Bytes read (total, and the source / base-level split for per-level
    /// attribution — D7/R6-10; R10-5)
    pub bytes_read: u64,
    pub bytes_read_source: u64,
    pub bytes_read_base: u64,

    /// Bytes written
    pub bytes_written: u64,
}

/// Compaction executor
///
/// Executes compaction jobs and updates the version set.
/// One finished slice: its (possibly chopped) output segments with their
/// key ranges, plus the slice's byte accounting for the session roll-up.
pub struct SliceOutputs {
    pub outputs: Vec<(Arc<Segment>, KeyRange)>,
    pub bytes_read: u64,
    /// of `bytes_read`, what was read from the SOURCE level and from the
    /// base level, with those levels — per-level attribution (D7/R6-10;
    /// R10-5: a level merge's source is Ln, not L0)
    pub bytes_read_source: u64,
    pub source_level: u8,
    pub bytes_read_base: u64,
    pub base_level: u8,
    pub bytes_written: u64,
}

pub struct CompactionExecutor {
    /// Version manager for atomic updates
    version_manager: Arc<VersionManager>,

    /// Manifest writer for crash recovery
    manifest: Option<Arc<Mutex<ManifestWriter>>>,

    /// Base directory for segment files
    base_path: PathBuf,

    /// Segment registry for reference tracking and file deletion
    registry: Arc<SegmentRegistry>,

    /// The INSTALL mutex (§15.1): serializes every producer's install —
    /// check → burst → sync → version update — across ALL levels. Every
    /// LEVEL-mutating producer (session installs) runs its version update
    /// inside this mutex, so the disjointness check runs against a version
    /// that cannot move under it (no TOCTOU — R7-2). DC-2: the flush seal's
    /// L0 add runs OUTSIDE (add-only to overlap-tolerant L0; final sets are
    /// order-independent — INV8's argument is unaffected).
    install: Mutex<()>,
}

impl CompactionExecutor {
    pub fn new(
        version_manager: Arc<VersionManager>,
        base_path: PathBuf,
        manifest: Option<Arc<Mutex<ManifestWriter>>>,
        registry: Arc<SegmentRegistry>,
    ) -> Self {
        Self {
            version_manager,
            manifest,
            base_path,
            registry,
            install: Mutex::new(()),
        }
    }

    /// Checks whether all input segments for a job still exist in the
    /// current version set.  Used after a (potentially long) merge to
    /// decide whether the result is still safe to install.
    fn inputs_still_valid(&self, job: &CompactionJob) -> bool {
        let version = self.version_manager.current();
        match job.job_type {
            | CompactionJobType::L0Compaction => {
                let l0_ids: std::collections::HashSet<u64> =
                    version.l0.iter().map(|s| s.id()).collect();
                job.input.segments.iter().all(|s| l0_ids.contains(&s.id()))
            },
            | CompactionJobType::LevelCompaction | CompactionJobType::TrivialMove => {
                let level_idx = job.input.level as usize;
                if level_idx == 0 {
                    let l0_ids: std::collections::HashSet<u64> =
                        version.l0.iter().map(|s| s.id()).collect();
                    let inputs_ok = job.input.segments.iter().all(|s| l0_ids.contains(&s.id()));
                    let next_ok = job.next_level_input.as_ref().is_none_or(|next| {
                        let next_idx = next.level as usize - 1;
                        if next_idx < version.levels.len() {
                            let next_ids: std::collections::HashSet<u64> = version.levels[next_idx]
                                .segments
                                .iter()
                                .map(|s| s.id())
                                .collect();
                            next.segments.iter().all(|s| next_ids.contains(&s.id()))
                        } else {
                            false
                        }
                    });
                    inputs_ok && next_ok
                } else {
                    let level_idx = level_idx - 1;
                    if level_idx >= version.levels.len() {
                        return false;
                    }
                    let level_ids: std::collections::HashSet<u64> = version.levels[level_idx]
                        .segments
                        .iter()
                        .map(|s| s.id())
                        .collect();
                    let inputs_ok = job
                        .input
                        .segments
                        .iter()
                        .all(|s| level_ids.contains(&s.id()));
                    let next_ok = job.next_level_input.as_ref().is_none_or(|next| {
                        let next_idx = next.level as usize - 1;
                        if next_idx < version.levels.len() {
                            let next_ids: std::collections::HashSet<u64> = version.levels[next_idx]
                                .segments
                                .iter()
                                .map(|s| s.id())
                                .collect();
                            next.segments.iter().all(|s| next_ids.contains(&s.id()))
                        } else {
                            false
                        }
                    });
                    inputs_ok && next_ok
                }
            },
        }
    }

    /// Executes the slice step of a TRIVIAL-MOVE session (§13.1): the
    /// rename loop, no merge, no I/O. Dest dirs are unreferenced shadows
    /// until the version update; a partial rename is NOT rolled back in
    /// place — the abandoned dest dirs are shadows the next open's sweep
    /// quarantines, exactly like a merge abort (one recovery story).
    pub(crate) fn execute_trivial_move_slice(
        &self,
        job: &CompactionJob,
    ) -> Result<Vec<(Arc<Segment>, KeyRange)>, ExecutorError> {
        if job.input.segments.is_empty() {
            return Err(ExecutorError::NoInputSegments);
        }

        // Physically relocate each segment directory to the destination
        // level. Recovery replays `AddSegment { level }` by opening
        // `L{level}/segments/{id}` — a move that only edits the version
        // strands the files in the source level and the replayed segment
        // silently vanishes (measured: the dominant read-miss bug,
        // 2026-09-25). A directory rename is atomic and cheap; a cross-
        // device failure surfaces as an error rather than a silent loss.
        for segment in &job.input.segments {
            let source_dir = if job.input.level == 0 {
                self.base_path
                    .join("segments")
                    .join(segment.id().to_string())
            } else {
                self.base_path
                    .join(format!("L{}", job.input.level))
                    .join("segments")
                    .join(segment.id().to_string())
            };
            let dest_dir = if job.output.level == 0 {
                self.base_path
                    .join("segments")
                    .join(segment.id().to_string())
            } else {
                self.base_path
                    .join(format!("L{}", job.output.level))
                    .join("segments")
                    .join(segment.id().to_string())
            };
            if source_dir != dest_dir && source_dir.exists() {
                if let Some(parent) = dest_dir.parent() {
                    std::fs::create_dir_all(parent).map_err(ExecutorError::IoError)?;
                }
                std::fs::rename(&source_dir, &dest_dir).map_err(ExecutorError::IoError)?;
            }
        }

        // For trivial move, output segments are the same as input segments,
        // paired with their input ranges (relocated, not rewritten).
        let output_ranges: Vec<KeyRange> = job
            .input
            .segments
            .iter()
            .map(|segment| {
                KeyRange::new(
                    job.input.key_range.start.clone(),
                    job.input.key_range.end.clone(),
                    segment.id(),
                )
            })
            .collect();
        let outputs = job
            .input
            .segments
            .iter()
            .cloned()
            .zip(output_ranges.into_iter())
            .collect();
        Ok(outputs)
    }

    /// Executes one range-bounded slice of a session WITHOUT installing:
    /// merge all inputs bounded to the slice range, write the output
    /// segments (chopped at `output_target_size` — disjoint bounded outputs
    /// are what keep L1 partitionable for later sessions), return their
    /// handles + ranges. `is_last` marks the slice containing the hull's
    /// upper edge: its `end` key is INCLUDED (partition_hull's last slice
    /// covers [cursor, hi] inclusive), every interior slice is half-open.
    /// The engine commits all slices' outputs in one
    /// `install_compaction_result` when the last slice lands
    /// (design §3.3: all-or-nothing session commit).
    ///
    /// `allocated` is the slice's recorder: the pre-allocated first id is
    /// recorded at entry (R6-3 — the first dir is created before the merge
    /// loop and never passes the chop closure) and every chop roll records
    /// at allocation (§13's one timing rule). `cancel` is polled before each
    /// roll creation; a cancelled slice stops with `Cancelled` (R7-7).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_slice(
        &self,
        // the SOURCE-level segments (L0 for an L0 session, Ln for a level
        // merge — R10-5: reads book at the level they were read FROM)
        source_segments: &[Arc<crate::segment::Segment>],
        source_level: u8,
        base_segments: &[Arc<crate::segment::Segment>],
        base_level: u8,
        output_level: u8,
        start: &[u8],
        end: &[u8],
        is_last: bool,
        segment_id: u64,
        output_target_size: u64,
        allocated: &crate::compaction::recorder::RollRecorder,
        cancel: &crate::compaction::recorder::CancelFlag,
    ) -> Result<SliceOutputs, ExecutorError> {
        let range = crate::levels::KeyRange::new(start.to_vec(), end.to_vec(), segment_id);

        // Bounded readers — the slice only reads keys in its range
        let readers: Vec<_> = match source_segments
            .iter()
            .chain(base_segments.iter())
            .map(|seg| seg.reader())
            .collect::<Result<Vec<_>, _>>()
        {
            | Ok(v) => v,
            | Err(e) => return Err(ExecutorError::SegmentError(e)),
        };
        let start_bound = Bound::Included(range.start.as_slice());
        let end_bound = if is_last {
            // the hull's upper edge key belongs to the last slice
            // (partition_hull: [cursor, hi] inclusive)
            Bound::Included(range.end.as_slice())
        } else {
            Bound::Excluded(range.end.as_slice())
        };
        let iterators: Vec<_> = readers
            .into_iter()
            .map(|reader| reader.scan_raw(start_bound, end_bound))
            .collect();

        // R2-1 fix (§17.1): per-slice read booking = the slice's ACTUAL
        // range bytes from the input fence tables — key side block-granular,
        // value side from the back-pointer block spans, BOTH sides counted
        // (same basis as bytes_written). The historical whole-input-set
        // total overbooked k-slice sessions k×.
        let mut bytes_read_source: u64 = 0;
        for seg in source_segments {
            let (k, v) = crate::fence::fence_for(seg).range_bytes(start, end);
            bytes_read_source += k + v;
        }
        let mut bytes_read_base: u64 = 0;
        for seg in base_segments {
            let (k, v) = crate::fence::fence_for(seg).range_bytes(start, end);
            bytes_read_base += k + v;
        }
        let bytes_read = bytes_read_source + bytes_read_base;
        // 0 target = no chopping (single whole-range output, legacy shape)
        let chop = if output_target_size == 0 {
            u64::MAX
        } else {
            output_target_size
        };
        let base_path = self.base_path.clone();
        let outputs = compact_raw_chopped(
            iterators,
            &|id| {
                base_path
                    .join(format!("L{}", output_level))
                    .join("segments")
                    .join(id.to_string())
            },
            || self.version_manager.next_segment_id(),
            segment_id,
            chop,
            Some(allocated),
            Some(cancel),
        )
        .map_err(|e| match e {
            | SegmentError::Cancelled => ExecutorError::Cancelled,
            | other => ExecutorError::SegmentError(other),
        })?;

        let bytes_written: u64 = outputs.iter().map(|o| o.segment.size_in_bytes()).sum();
        let outs = outputs
            .into_iter()
            .map(|o| {
                let range = KeyRange::new(o.min_key, o.max_key, o.segment.id());
                (o.segment, range)
            })
            .collect();
        Ok(SliceOutputs {
            outputs: outs,
            bytes_read,
            bytes_read_source,
            source_level,
            bytes_read_base,
            base_level,
            bytes_written,
        })
    }

    /// Installs a session's outputs: manifest burst (removes for every input,
    /// adds for every output) + fsync + one atomic version update (INV3).
    pub fn install_session_outputs(
        &self,
        job: &CompactionJob,
        outputs: &[(Arc<Segment>, KeyRange)],
        bytes_read: u64,
        bytes_read_source: u64,
        bytes_read_base: u64,
        bytes_written: u64,
    ) -> Result<(), ExecutorError> {
        let result = CompactionResult {
            output_segments: outputs.iter().map(|(s, _)| Arc::clone(s)).collect(),
            output_ranges: outputs.iter().map(|(_, r)| r.clone()).collect(),
            inputs_to_delete: job
                .input
                .segments
                .iter()
                .chain(
                    job.next_level_input
                        .as_ref()
                        .map(|n| n.segments.iter())
                        .into_iter()
                        .flatten(),
                )
                .map(|s| s.id())
                .collect(),
            bytes_read,
            bytes_read_source,
            bytes_read_base,
            bytes_written,
        };
        self.install_compaction_result(job, &result)
    }

    /// Installs compaction result into the version set — the ONE install
    /// funnel (U5, §15): under the INSTALL mutex, in order
    ///
    /// 1. empty-output parity (§15.4): degenerate `["",""]` outputs are never
    ///    installed;
    /// 2. validity (§15.5): every install runs `inputs_still_valid`;
    /// 3. disjointness (§15.1/INV8): outputs pairwise disjoint AND disjoint
    ///    from the target level's surviving ranges — checked PRE-append against
    ///    a version that cannot move;
    /// 4. manifest burst (§15.3): removes + adds via `commit_burst` (removes
    ///    fail the install exactly like adds — R1-9), one sync, truncating
    ///    containment on failure;
    /// 5. one atomic version update.
    ///
    /// Any failure before the version update is `Err` — the caller's abort
    /// path marks outputs and releases inputs; the manifest is untouched
    /// (burst containment) or holds a complete synced burst only.
    fn install_compaction_result(
        &self,
        job: &CompactionJob,
        result: &CompactionResult,
    ) -> Result<(), ExecutorError> {
        let _install = self.install.lock();

        // R9-17: the funnel registers/deletes at L{n}/segments (or segments/
        // for level 0) — a level-0-targeting session would write one path and
        // register another. No producer emits it; make it loud if one ever
        // appears.
        debug_assert!(
            job.output.level >= 1 || result.output_segments.is_empty(),
            "install funnel: level-0 session outputs would split the path scheme"
        );

        // §15.4: empty-output parity for every producer — the degenerate
        // ["",""] range (empty or all-tombstone output) installs nowhere.
        let outputs: Vec<(&Arc<Segment>, &KeyRange)> = result
            .output_segments
            .iter()
            .zip(result.output_ranges.iter())
            .filter(|(_, r)| !(r.start.is_empty() && r.end.is_empty()))
            .collect();

        // §15.5: no stale-snapshot install for ANY job type.
        if !self.inputs_still_valid(job) {
            return Err(ExecutorError::VersionChanged);
        }

        // §15.1: disjointness pre-append (INV8). L0 is overlap-tolerant by
        // design; every leveled target is checked.
        if job.output.level >= 1 {
            let version = self.version_manager.current();
            let out_level_idx = job.output.level as usize - 1;
            let survivors: Vec<&KeyRange> = version
                .levels
                .get(out_level_idx)
                .map(|l| {
                    l.key_ranges
                        .iter()
                        .filter(|r| !result.inputs_to_delete.contains(&r.segment_id))
                        .collect()
                })
                .unwrap_or_default();
            for (i, (_s, r)) in outputs.iter().enumerate() {
                for survivor in &survivors {
                    if r.overlaps(survivor) {
                        tracing::error!(
                            output_level = job.output.level,
                            output_segment = r.segment_id,
                            survivor_segment = survivor.segment_id,
                            "INSTALL REJECTED: output overlaps a surviving range"
                        );
                        return Err(ExecutorError::OverlapRejected);
                    }
                }
                for (_s2, r2) in outputs.iter().skip(i + 1) {
                    if r.overlaps(r2) {
                        tracing::error!(
                            output_level = job.output.level,
                            a = r.segment_id,
                            b = r2.segment_id,
                            "INSTALL REJECTED: outputs overlap each other"
                        );
                        return Err(ExecutorError::OverlapRejected);
                    }
                }
            }
        }

        // Build the burst: removes for every input, then adds for every
        // (non-degenerate) output. Both arms fail the install (R1-9).
        let mut edits: Vec<VersionEdit> = Vec::new();
        match job.job_type {
            | CompactionJobType::L0Compaction => {
                for segment_id in job.input.segments.iter().map(|s| s.id()) {
                    edits.push(VersionEdit::RemoveL0Segment { segment_id });
                }
                if let Some(ref next) = job.next_level_input {
                    for segment_id in next.segments.iter().map(|s| s.id()) {
                        edits.push(VersionEdit::RemoveSegment {
                            level: next.level,
                            segment_id,
                        });
                    }
                }
            },
            | CompactionJobType::LevelCompaction | CompactionJobType::TrivialMove => {
                for segment_id in job.input.segments.iter().map(|s| s.id()) {
                    edits.push(VersionEdit::RemoveSegment {
                        level: job.input.level,
                        segment_id,
                    });
                }
                if let Some(ref next_input) = job.next_level_input {
                    for segment_id in next_input.segments.iter().map(|s| s.id()) {
                        edits.push(VersionEdit::RemoveSegment {
                            level: next_input.level,
                            segment_id,
                        });
                    }
                }
            },
        }
        for (segment, range) in outputs.iter() {
            if job.output.level == 0 {
                edits.push(VersionEdit::AddL0Segment {
                    segment_id: segment.id(),
                    key_range: (range.start.to_vec(), range.end.to_vec()),
                    size: segment.size_in_bytes(),
                });
            } else {
                edits.push(VersionEdit::AddSegment {
                    level: job.output.level,
                    segment_id: segment.id(),
                    key_range: (range.start.to_vec(), range.end.to_vec()),
                    size: segment.size_in_bytes(),
                });
            }
        }

        // The burst: appends + ONE sync under one lock, truncating
        // containment on failure (R3-2/R7-1).
        if let Some(ref manifest_writer) = self.manifest {
            manifest_writer
                .lock()
                .commit_burst(&edits)
                .map_err(ExecutorError::Manifest)?;
        }

        // The version moved only after the burst is durable.
        let outputs_to_install: Vec<(&Arc<Segment>, &KeyRange)> = outputs;
        self.version_manager.update(|version| {
            // Remove input segments
            match job.job_type {
                | CompactionJobType::L0Compaction => {
                    let l0_ids: std::collections::HashSet<u64> =
                        job.input.segments.iter().map(|s| s.id()).collect();
                    version.l0.retain(|s| !l0_ids.contains(&s.id()));
                    // R9-5: the parallel ranges array must lose the same
                    // entries — stale ranges shielded consumed inputs from
                    // every later orphan sweep (a permanent cross-restart
                    // disk ratchet).
                    version
                        .l0_key_ranges
                        .retain(|r| !l0_ids.contains(&r.segment_id));

                    if let Some(ref next) = job.next_level_input {
                        let l1_idx = next.level as usize - 1;
                        if l1_idx < version.levels.len() {
                            for seg in &next.segments {
                                version.levels[l1_idx].remove_segment(seg.id());
                            }
                        }
                    }
                },
                | CompactionJobType::LevelCompaction | CompactionJobType::TrivialMove => {
                    let level_idx = job.input.level as usize - 1;
                    if level_idx < version.levels.len() {
                        for seg in &job.input.segments {
                            version.levels[level_idx].remove_segment(seg.id());
                        }
                    }
                    if let Some(ref next_input) = job.next_level_input {
                        let next_level_idx = next_input.level as usize - 1;
                        if next_level_idx < version.levels.len() {
                            for seg in &next_input.segments {
                                version.levels[next_level_idx].remove_segment(seg.id());
                            }
                        }
                    }
                },
            }

            // Add output segments to target level
            if job.output.level == 0 {
                for (segment, range) in outputs_to_install.iter() {
                    version.add_to_l0((*segment).clone(), (*range).clone());
                }
            } else {
                let output_level_idx = job.output.level as usize - 1;
                if output_level_idx < version.levels.len() {
                    for (segment, range) in outputs_to_install.iter() {
                        version.levels[output_level_idx]
                            .add_segment((*segment).clone(), (*range).clone());
                    }
                }
            }
        });

        // Engine-level I/O accounting — the SINGLE funnel (D7/D7b/R6-10):
        // reads attributed to the level they were read FROM (L0 side and
        // base-level side separately), writes to the output level. The
        // per-level table is reconstructible from these three calls.
        // R10-5: reads book at the level they were read FROM — the split's
        // own levels, not a hardcoded L0.
        let source_read_level = job.input.level;
        let base_read_level = job
            .next_level_input
            .as_ref()
            .map(|n| n.level)
            .unwrap_or(job.input.level);
        debug_assert_eq!(source_read_level, job.input.level);
        let _ = source_read_level;
        crate::stats::record_compaction(
            job.input.level,
            job.output.level,
            result.bytes_read_source,
            0,
        );
        crate::stats::record_compaction(
            base_read_level,
            job.output.level,
            result.bytes_read_base,
            0,
        );
        crate::stats::record_compaction(job.input.level, job.output.level, 0, result.bytes_written);

        // Mark input segments for deletion (merge compactions only)
        // Trivial moves reuse the same segments in a different level,
        // so they must NOT be marked for deletion.
        match job.job_type {
            | CompactionJobType::L0Compaction | CompactionJobType::LevelCompaction => {
                for id in &result.inputs_to_delete {
                    self.registry.mark_for_deletion(*id);
                }
            },
            | _ => {},
        }

        // Register output segments with the registry (merge compactions only)
        // Trivial moves RELOCATE their (reused) segments to the destination
        // level dir, so they must re-register at the new path — otherwise the
        // registry later deletes a stale path and the live file lingers.
        match job.job_type {
            | CompactionJobType::L0Compaction |
            CompactionJobType::LevelCompaction |
            CompactionJobType::TrivialMove => {
                for segment in &result.output_segments {
                    let path = if job.output.level == 0 {
                        self.base_path
                            .join("segments")
                            .join(segment.id().to_string())
                    } else {
                        self.base_path
                            .join(format!("L{}", job.output.level))
                            .join("segments")
                            .join(segment.id().to_string())
                    };
                    self.registry.register(segment.clone(), path);
                }
            },
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use tempfile::TempDir;

    use super::*;
    use crate::{
        compact::flush_memtable,
        compaction::job::CompactionOutput,
        hlc::HybridLogicalClock,
        keypair::{
            DEFAULT_NS,
            KeyBytes,
            ValueBytes,
        },
        memtable::Memtable,
        version::VersionManager,
    };

    #[test]
    fn test_trivial_move_no_inputs() {
        let temp_dir = TempDir::new().unwrap();
        let vm = Arc::new(VersionManager::new(7));
        let registry = Arc::new(SegmentRegistry::new(temp_dir.path().to_path_buf()));
        let executor = CompactionExecutor::new(vm, temp_dir.path().to_path_buf(), None, registry);

        let input = crate::compaction::job::CompactionInput {
            level: 1,
            segments: vec![], // Empty
            key_range: KeyRange::new(vec![], vec![], 0),
            total_size: 0,
        };

        let output = CompactionOutput::new(2, 64 * 1024 * 1024);

        let job = CompactionJob::new(
            1,
            CompactionJobType::TrivialMove,
            input,
            None,
            output,
            vec![],
        );

        let result = executor.execute_trivial_move_slice(&job);
        assert!(result.is_err());
        if let Err(e) = result {
            assert!(matches!(e, ExecutorError::NoInputSegments));
        }
    }

    /// A real L0→L1 merge flows through `execute_slice` — the ONE merge
    /// implementation (U2; the plain `execute` path is deleted) — and its
    /// install moves the version: inputs leave L0, the (chopped) output
    /// lands in L1, and GC deletes the inputs once refs drop.
    #[test]
    fn slice_merge_deletes_input_files() {
        let temp_dir = TempDir::new().unwrap();
        let base_path = temp_dir.path().to_path_buf();
        use crate::hlc::HLC;
        let clock = HybridLogicalClock::new();

        let mk = |id: u64, from: usize, to: usize| {
            let memtable = Arc::new(Memtable::new(id, 1024 * 1024));
            for i in from..to {
                let key = KeyBytes::new(
                    DEFAULT_NS,
                    Bytes::from(format!("key_{:02}", i)),
                    clock.time(),
                );
                let val = ValueBytes::new(DEFAULT_NS, Bytes::from(format!("value_{:02}", i)));
                memtable.put(key, val).unwrap();
            }
            memtable.freeze();
            let path = base_path.join("segments").join(id.to_string());
            flush_memtable(memtable, path, id).unwrap()
        };
        let (segment1, lo1, hi1) = mk(1, 0, 10);
        let (segment2, _lo2, hi2) = mk(3, 10, 20);

        let version_manager = Arc::new(VersionManager::new(7));
        version_manager.update(|version| {
            version.add_to_l0(
                Arc::clone(&segment1),
                KeyRange::new(lo1.clone(), hi1.clone(), segment1.id()),
            );
            version.add_to_l0(
                Arc::clone(&segment2),
                KeyRange::new(lo1.clone(), hi2.clone(), segment2.id()),
            );
        });

        let registry = Arc::new(SegmentRegistry::new(base_path.clone()));
        registry.register(Arc::clone(&segment1), base_path.join("segments").join("1"));
        registry.register(Arc::clone(&segment2), base_path.join("segments").join("3"));

        let seg1_id = segment1.id();
        let total_size = segment1.size_in_bytes() + segment2.size_in_bytes();
        let input = crate::compaction::job::CompactionInput {
            level: 0,
            segments: vec![Arc::clone(&segment1), Arc::clone(&segment2)],
            key_range: KeyRange::new(lo1.clone(), hi2.clone(), seg1_id),
            total_size,
        };

        let output = CompactionOutput::new(1, 64 * 1024 * 1024);
        let job = CompactionJob::new(
            1,
            CompactionJobType::L0Compaction,
            input,
            None,
            output,
            vec![5],
        );

        let executor = CompactionExecutor::new(
            Arc::clone(&version_manager),
            base_path.clone(),
            None,
            Arc::clone(&registry),
        );

        let recorder = crate::compaction::recorder::RollRecorder::new();
        let cancel = crate::compaction::recorder::new_cancel();
        let result = executor
            .execute_slice(
                &job.input.segments.clone(),
                0,
                &[],
                1,
                1,
                &lo1,
                &hi2,
                true,
                5,
                64 * 1024 * 1024,
                &recorder,
                &cancel,
            )
            .unwrap();

        assert!(!result.outputs.is_empty());
        let outputs = result.outputs.clone();
        executor
            .install_session_outputs(
                &job,
                &outputs,
                result.bytes_read,
                result.bytes_read_source,
                result.bytes_read_base,
                result.bytes_written,
            )
            .unwrap();

        // output directory exists at L1
        let output_path = base_path.join("L1").join("segments").join("5");
        assert!(
            output_path.exists(),
            "output segment directory should exist"
        );

        // version moved: L0 empty, L1 has the output
        let version = version_manager.current();
        assert_eq!(version.l0.len(), 0);
        assert!(version.levels[0].segments.iter().any(|s| s.id() == 5));

        // inputs marked; once refs drop, GC deletes them
        drop(job);
        drop(segment1);
        drop(segment2);
        let (deleted, _bytes_freed) = registry.cleanup();
        assert_eq!(deleted, 2, "both input segments should be deleted");
        assert!(!base_path.join("segments").join("1").exists());
        assert!(!base_path.join("segments").join("3").exists());
        assert_eq!(registry.live_count(), 1);
        assert_eq!(registry.pending_deletion_count(), 0);
    }

    /// §21 Invariant P: every session output except ONE tail per slice
    /// meets the chop target. Sub-target outputs are slice tails, full
    /// stop — the M10 tiny-output explosion (median 12 KB L7 segments) is
    /// unconstructible through the merge path.
    #[test]
    fn packing_invariant_all_but_tail_meet_chop_target() {
        let temp_dir = TempDir::new().unwrap();
        let base_path = temp_dir.path().to_path_buf();
        let vm = Arc::new(VersionManager::new(7));
        let registry = Arc::new(SegmentRegistry::new(base_path.clone()));
        let executor = CompactionExecutor::new(
            Arc::clone(&vm),
            base_path.clone(),
            None,
            Arc::clone(&registry),
        );

        // ~3 chop-targets of payload spread over several L0 segments
        let chop: u64 = 256 * 1024;
        let mut segments = Vec::new();
        let mut lo = None;
        let mut hi = None;
        for seg_i in 0..6u64 {
            let memtable = Arc::new(Memtable::new(seg_i + 1, u64::MAX));
            for i in 0..4000u64 {
                let user = format!("s{seg_i}user{:017}", i);
                let key = KeyBytes::new(
                    DEFAULT_NS,
                    Bytes::from(user),
                    1_000_000u128 + seg_i as u128 * 100_000 + i as u128,
                );
                let val = ValueBytes::new(DEFAULT_NS, Bytes::from(vec![7u8; 100]));
                memtable.put(key, val).unwrap();
            }
            memtable.freeze();
            let (seg, l, h) = flush_memtable(
                memtable,
                base_path.join("segments").join(format!("{}", seg_i + 1)),
                seg_i + 1,
            )
            .unwrap();
            if lo.is_none() {
                lo = Some(l.clone());
            }
            hi = Some(h);
            segments.push(seg);
        }
        let lo = lo.unwrap();
        let hi = hi.unwrap();

        let recorder = crate::compaction::recorder::RollRecorder::new();
        let cancel = crate::compaction::recorder::new_cancel();
        let result = executor
            .execute_slice(
                &segments,
                0,
                &[],
                1,
                1,
                &lo,
                &hi,
                true,
                900,
                chop,
                &recorder,
                &cancel,
            )
            .unwrap();

        assert!(
            result.outputs.len() >= 2,
            "fixture must produce multiple chops (got {})",
            result.outputs.len()
        );
        // file size ≈ payload + index/metadata overhead; every roll except
        // the last closed at >= chop payload bytes
        for (i, (seg, _r)) in result.outputs.iter().enumerate() {
            let is_tail = i == result.outputs.len() - 1;
            if !is_tail {
                assert!(
                    seg.size_in_bytes() >= chop * 9 / 10,
                    "non-tail output {} below the chop target: {} bytes",
                    i,
                    seg.size_in_bytes()
                );
            }
        }
    }
}
