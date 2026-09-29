// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Unified compaction engine (COMPACTION_UNIFICATION §3, M1).
//!
//! One pool, one queue, one acquisition path. This replaces three
//! disconnected parallelism mechanisms:
//! - `AdaptiveExecutor`'s monitor (dead scale-up: queue cap 8 < threshold 20)
//! - intra-job scoped-thread subcompaction (uncoordinated with the pool)
//! - `ParallelCompactionManager` (constructed, never executed anything)
//!
//! Invariants carried by this module:
//! - INV1 (input exclusion, design §3.5): `try_acquire` is the ONLY path
//!   that marks segments in-flight — one mutex-held check-then-act,
//!   replacing the three historical racing entry points. The historical
//!   `queue.is_empty() ⇒ in_flight.clear()` sledgehammer is gone: releases
//!   happen only via `release`, so a spurious empty queue can never let a
//!   second job acquire live inputs.
//! - Generation gate: at most one uncommitted L0 generation (§3.3 — the
//!   inter-generation serialization invariant, preserved verbatim).
//! - Width: workers above the AIMD target park; every work item is one
//!   queue item, so total thread fan-out equals pool width by construction.

use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::{
        atomic::{
            AtomicBool,
            AtomicU64,
            AtomicUsize,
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
    compaction::{
        executor::CompactionExecutor,
        registry::SegmentRegistry,
        CompactionJob,
        CompactionJobType,
    },
    levels::KeyRange,
    version::VersionManager,
};

/// Accumulated state of one in-flight L0 session (design §3.1/§3.3): the
/// slices run concurrently; when the LAST slice completes, the engine
/// commits all outputs in a single install (INV3 all-or-nothing). A slice
/// failure aborts: no manifest edits, no version update, outputs deleted.
pub struct SessionState {
    /// slices not yet completed
    pub remaining: usize,
    /// outputs (segment, range) from completed slices, in slice order
    pub outputs: Vec<(Arc<crate::segment::Segment>, KeyRange)>,
    /// byte totals for telemetry, aggregated at commit
    pub bytes_read: u64,
    pub bytes_written: u64,
    /// l0 generation gate is held by this session
    pub holds_generation: bool,
    /// the originating job's input segments (released at commit/abort)
    pub input_ids: Vec<u64>,
    /// the original whole-batch job: supplies inputs_to_delete + levels for
    /// the single install at commit
    pub install_job: CompactionJob,
}

/// Outcome of recording a completed slice.
pub enum SliceOutcome {
    /// session still has pending slices
    Pending,
    /// last slice landed: install these outputs against this job
    Commit(
        Vec<(Arc<crate::segment::Segment>, KeyRange)>,
        CompactionJob,
        u64,
        u64,
    ),
    /// the session was already aborted (a sibling slice failed): discard
    Orphaned,
}

impl std::fmt::Debug for SliceOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            | SliceOutcome::Pending => write!(f, "Pending"),
            | SliceOutcome::Commit(outputs, _job, br, bw) => write!(
                f,
                "Commit({} outputs, {br} read, {bw} written)",
                outputs.len()
            ),
            | SliceOutcome::Orphaned => write!(f, "Orphaned"),
        }
    }
}

/// Frozen pool bounds (design §4.1: derived from hardware, not configured).
pub(crate) fn min_workers() -> usize {
    2
}

pub(crate) fn max_workers() -> usize {
    thread::available_parallelism()
        .map(|n| n.get().saturating_sub(1).max(min_workers()))
        .unwrap_or(min_workers())
}

/// Shared engine state.
pub struct EngineShared {
    pub runway: Arc<crate::compaction::runway::Runway>,
    pub executor: Arc<CompactionExecutor>,
    pub version_manager: Arc<VersionManager>,
    /// output registration + deletion on abort
    pub registry: Arc<SegmentRegistry>,
    pub base_path: PathBuf,

    /// INV1 gate: in-flight segment ids. `try_acquire`/`release` are the only
    /// mutators.
    pub in_flight: Mutex<HashSet<u64>>,
    /// generation gate: at most one uncommitted L0 generation
    pub l0_generation_active: AtomicBool,
    /// in-flight L0 sessions keyed by session id
    pub sessions: Mutex<HashMap<u64, SessionState>>,
    pub next_session_id: AtomicU64,

    /// AIMD-driven width target; workers above target park
    pub desired_workers: AtomicUsize,
    pub active_workers: AtomicUsize,
    pub worker_count: AtomicUsize,

    pub shutdown: AtomicBool,
    /// park state for width control and idle waits
    pub park: Mutex<()>,
    pub worker_cv: Condvar,

    pub jobs_completed: AtomicU64,
    pub jobs_failed: AtomicU64,
}

impl EngineShared {
    pub fn try_acquire(&self, segment_ids: &[u64], l0_generation: bool) -> Result<bool, ()> {
        if std::env::var("CESIUMDB_TRACE").is_ok() {
            eprintln!(
                "DIAG acquire: ids={:?} gen={} in_flight_now={:?}",
                segment_ids,
                l0_generation,
                self.in_flight.lock()
            );
        }
        let mut in_flight = self.in_flight.lock();
        if segment_ids.iter().any(|id| in_flight.contains(id)) {
            if std::env::var("CESIUMDB_TRACE").is_ok() {
                eprintln!("DIAG acquire REFUSED: {:?}", segment_ids);
            }
            return Ok(false);
        }
        if l0_generation && self.l0_generation_active.load(Ordering::Acquire) {
            return Ok(false);
        }
        for id in segment_ids {
            in_flight.insert(*id);
        }
        if l0_generation {
            self.l0_generation_active.store(true, Ordering::Release);
        }
        Ok(true)
    }

    pub fn release(&self, segment_ids: &[u64], l0_generation: bool) {
        if std::env::var("CESIUMDB_TRACE").is_ok() {
            eprintln!("DIAG release: {:?}", segment_ids);
        }
        let mut in_flight = self.in_flight.lock();
        for id in segment_ids {
            in_flight.remove(id);
        }
        if l0_generation {
            self.l0_generation_active.store(false, Ordering::Release);
        }
        self.worker_cv.notify_all();
    }

    pub fn in_flight_ids(&self) -> Vec<u64> {
        let in_flight = self.in_flight.lock();
        in_flight.iter().copied().collect()
    }

    pub fn open_session(
        &self,
        total_slices: usize,
        input_ids: Vec<u64>,
        install_job: CompactionJob,
    ) -> u64 {
        let sid = self.next_session_id.fetch_add(1, Ordering::AcqRel);
        let state = SessionState {
            remaining: total_slices,
            outputs: Vec::new(),
            bytes_read: 0,
            bytes_written: 0,
            holds_generation: true,
            input_ids,
            install_job,
        };
        self.sessions.lock().insert(sid, state);
        sid
    }

    pub fn complete_slice(
        &self,
        session_id: u64,
        outputs: Vec<(Arc<crate::segment::Segment>, KeyRange)>,
        bytes_read: u64,
        bytes_written: u64,
    ) -> SliceOutcome {
        let mut sessions = self.sessions.lock();
        let Some(state) = sessions.get_mut(&session_id) else {
            return SliceOutcome::Orphaned;
        };
        state.outputs.extend(outputs);
        state.bytes_read += bytes_read;
        state.bytes_written += bytes_written;
        state.remaining -= 1;
        if state.remaining == 0 {
            let state = sessions.remove(&session_id).expect("checked above");
            SliceOutcome::Commit(
                state.outputs,
                state.install_job,
                state.bytes_read,
                state.bytes_written,
            )
        } else {
            SliceOutcome::Pending
        }
    }

    pub fn abort_session(&self, session_id: u64) -> Option<SessionState> {
        if let Some(state) = self.sessions.lock().remove(&session_id) {
            // INV1 release on abort: inputs become re-acquirable. Without
            // this, an aborted session's ids stay in in_flight forever and
            // the same L0 merge can never be scheduled again.
            self.release(&state.input_ids, state.holds_generation);
            Some(state)
        } else {
            None
        }
    }

    pub fn try_acquire_job(&self, job: &CompactionJob) -> Result<bool, ()> {
        let mut ids: Vec<u64> = job.input.segments.iter().map(|s| s.id()).collect();
        if let Some(next) = &job.next_level_input {
            ids.extend(next.segments.iter().map(|s| s.id()));
        }
        let l0 = job.job_type == CompactionJobType::L0Compaction;
        self.try_acquire(&ids, l0)
    }

    pub fn release_job(&self, job: &CompactionJob) {
        let mut ids: Vec<u64> = job.input.segments.iter().map(|s| s.id()).collect();
        if let Some(next) = &job.next_level_input {
            ids.extend(next.segments.iter().map(|s| s.id()));
        }
        let l0 = job.job_type == CompactionJobType::L0Compaction;
        self.release(&ids, l0)
    }

    pub fn enqueue(&self, job: CompactionJob) {
        let _ = self.runway.push(job);
    }
}

/// The unified engine handle. Cloneable; all methods thread-safe.
#[derive(Clone)]
pub struct CompactionEngine {
    pub(crate) shared: Arc<EngineShared>,
    handles: Arc<Mutex<Vec<thread::JoinHandle<()>>>>,
}

impl CompactionEngine {
    /// Creates the engine. Call `start_workers` to spawn the pool.
    pub fn new(
        executor: Arc<CompactionExecutor>,
        version_manager: Arc<VersionManager>,
        registry: Arc<SegmentRegistry>,
        base_path: PathBuf,
    ) -> CompactionEngine {
        let shared = Arc::new(EngineShared {
            runway: Arc::new(crate::compaction::runway::Runway::new(
                crate::compaction::runway::RUNWAY_CAPACITY,
            )),
            executor,
            version_manager,
            registry,
            base_path,
            in_flight: Mutex::new(HashSet::new()),
            l0_generation_active: AtomicBool::new(false),
            sessions: Mutex::new(HashMap::new()),
            next_session_id: AtomicU64::new(1),
            desired_workers: AtomicUsize::new(min_workers()),
            active_workers: AtomicUsize::new(0),
            worker_count: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            park: Mutex::new(()),
            worker_cv: Condvar::new(),
            jobs_completed: AtomicU64::new(0),
            jobs_failed: AtomicU64::new(0),
        });
        CompactionEngine { shared, handles: Arc::new(Mutex::new(Vec::new())) }
    }

    pub fn start_workers(&self) {
        let mut handles = self.handles.lock();
        if !handles.is_empty() {
            return;
        }
        // The pool spawns at full width; AIMD `desired_workers` gates who
        // parks (worker_loop), never how many threads exist. Spawning only
        // min_workers here made desired decorative above 2 and capped total
        // drain capacity at 2 threads (measured 2.6× slower than the
        // historical fixed pool under fillrandom).
        for i in 0..max_workers() {
            let shared = Arc::clone(&self.shared);
            let handle = thread::Builder::new()
                .name(format!("compaction-worker-{i}"))
                .spawn(move || Self::worker_loop(Arc::clone(&shared)))
                .expect("cannot spawn compaction worker");
            handles.push(handle);
        }
        self.shared
            .worker_count
            .store(handles.len(), Ordering::Release);
    }

    pub fn shutdown(&self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.worker_cv.notify_all();
        let handles = self.handles.lock().drain(..).collect::<Vec<_>>();
        for h in handles {
            let _ = h.join();
        }
    }

    pub fn try_acquire(&self, segment_ids: &[u64], l0_generation: bool) -> Result<bool, ()> {
        self.shared.try_acquire(segment_ids, l0_generation)
    }

    pub fn release(&self, segment_ids: &[u64], l0_generation: bool) {
        self.shared.release(segment_ids, l0_generation)
    }

    pub fn try_acquire_job(&self, job: &CompactionJob) -> Result<bool, ()> {
        self.shared.try_acquire_job(job)
    }

    pub fn release_job(&self, job: &CompactionJob) {
        self.shared.release_job(job)
    }

    pub fn in_flight_ids(&self) -> Vec<u64> {
        self.shared.in_flight_ids()
    }

    pub fn open_session(
        &self,
        total_slices: usize,
        input_ids: Vec<u64>,
        install_job: CompactionJob,
    ) -> u64 {
        self.shared
            .open_session(total_slices, input_ids, install_job)
    }

    pub fn complete_slice(
        &self,
        session_id: u64,
        outputs: Vec<(Arc<crate::segment::Segment>, KeyRange)>,
        bytes_read: u64,
        bytes_written: u64,
    ) -> SliceOutcome {
        self.shared
            .complete_slice(session_id, outputs, bytes_read, bytes_written)
    }

    pub fn abort_session(
        &self,
        session_id: u64,
    ) -> Option<crate::compaction::engine::SessionState> {
        self.shared.abort_session(session_id)
    }

    pub fn is_shutdown(&self) -> bool {
        self.shared.shutdown.load(Ordering::Acquire)
    }

    pub fn enqueue(&self, job: CompactionJob) {
        let _ = self.shared.runway.push(job);
    }

    pub fn runway_handle(&self) -> Arc<crate::compaction::runway::Runway> {
        Arc::clone(&self.shared.runway)
    }

    /// Diagnostic snapshot: session table + gate + width state.
    pub fn debug_state(&self) -> String {
        let sessions = self.shared.sessions.lock();
        let mut out = format!(
            "runway={} active={} desired={} in_flight={} gen={} sessions=[",
            self.shared.runway.len(),
            self.shared.active_workers.load(Ordering::Relaxed),
            self.shared.desired_workers.load(Ordering::Acquire),
            self.shared.in_flight.lock().len(),
            self.shared.l0_generation_active.load(Ordering::Acquire),
        );
        for (sid, st) in sessions.iter() {
            out.push_str(&format!(
                "(sid={sid} remaining={} outputs={})",
                st.remaining,
                st.outputs.len()
            ));
        }
        out.push(']');
        out
    }

    pub fn desired_workers(&self) -> usize {
        self.shared.desired_workers.load(Ordering::Acquire)
    }

    pub fn set_desired_workers(&self, target: usize) {
        let clamped = target.clamp(min_workers(), max_workers());
        self.shared.desired_workers.store(clamped, Ordering::Release);
        self.shared.worker_cv.notify_all();
    }

    pub fn active_workers(&self) -> usize {
        self.shared.active_workers.load(Ordering::Relaxed)
    }

    pub fn worker_count(&self) -> usize {
        self.shared.worker_count.load(Ordering::Relaxed)
    }

    pub fn jobs_completed(&self) -> u64 {
        self.shared.jobs_completed.load(Ordering::Relaxed)
    }

    pub fn jobs_failed(&self) -> u64 {
        self.shared.jobs_failed.load(Ordering::Relaxed)
    }

    fn worker_loop(shared: Arc<EngineShared>) {
        crate::utils::become_background_thread();
        loop {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }

            let active = shared.active_workers.load(Ordering::Acquire);
            let desired = shared.desired_workers.load(Ordering::Acquire);
            if active >= desired.max(1) && shared.runway.is_empty() {
                let mut park = shared.park.lock();
                let _ = shared.worker_cv.wait_for(&mut park, Duration::from_millis(25));
                drop(park);
                if shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                continue;
            }

            let Some(job) = shared.runway.pop() else {
                let mut park = shared.park.lock();
                let _ = shared.worker_cv.wait_for(&mut park, Duration::from_millis(25));
                drop(park);
                if shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                continue;
            };

            shared.active_workers.fetch_add(1, Ordering::Relaxed);

            if let Some(slice) = &job.session {
                let result = shared.executor.execute_slice(
                    &job.input.segments,
                    &job.next_level_input
                        .as_ref()
                        .map(|n| n.segments.clone())
                        .unwrap_or_default(),
                    job.output.level,
                    slice.start.as_ref(),
                    slice.end.as_ref(),
                    slice.is_last,
                    slice.output_segment_id,
                    job.output.target_segment_size,
                );
                match result {
                    | Ok(slice_out) => {
                        match shared.complete_slice(
                            slice.session_id,
                            slice_out.outputs,
                            slice_out.bytes_read,
                            slice_out.bytes_written,
                        ) {
                        | SliceOutcome::Pending => {},
                        | SliceOutcome::Commit(outputs, install_job, tbr, tbw) => {
                            let install = shared.executor.install_session_outputs(
                                &install_job,
                                &outputs,
                                tbr,
                                tbw,
                            );
                            match install {
                                | Ok(()) => {
                                    shared.jobs_completed.fetch_add(1, Ordering::Relaxed);
                                    for (seg, _r) in &outputs {
                                        // register at the OUTPUT level's dir —
                                        // session outputs live in L{n}/segments
                                        // (level 0 outputs in segments/), and the
                                        // registry path is what GC deletes by
                                        let path = if install_job.output.level == 0 {
                                            shared
                                                .base_path
                                                .join("segments")
                                                .join(seg.id().to_string())
                                        } else {
                                            shared
                                                .base_path
                                                .join(format!("L{}", install_job.output.level))
                                                .join("segments")
                                                .join(seg.id().to_string())
                                        };
                                        shared.registry.register(Arc::clone(seg), path);
                                    }
                                    let ids: Vec<u64> = install_job
                                        .input
                                        .segments
                                        .iter()
                                        .chain(
                                            install_job
                                                .next_level_input
                                                .as_ref()
                                                .map(|n| n.segments.iter())
                                                .into_iter()
                                                .flatten(),
                                        )
                                        .map(|s| s.id())
                                        .collect();
                                    shared.release(&ids, true);
                                },
                                | Err(e) => {
                                    shared.jobs_failed.fetch_add(1, Ordering::Relaxed);
                                    tracing::error!(error = ?e, "session install failed");
                                    shared.abort_session(slice.session_id);
                                },
                            }
                        },
                        | SliceOutcome::Orphaned => {},
                        }
                    },
                    | Err(e) => {
                        shared.jobs_failed.fetch_add(1, Ordering::Relaxed);
                        tracing::error!(job_id = job.id, error = ?e, "slice failed; aborting session");
                        if let Some(state) = shared.sessions.lock().remove(&slice.session_id) {
                            shared.release(&state.input_ids, state.holds_generation);
                            for (seg, _r) in &state.outputs {
                                shared.registry.mark_for_deletion(seg.id());
                            }
                        }
                    },
                }
                // runway pop == completion bookkeeping; nothing to mark
                shared.active_workers.fetch_sub(1, Ordering::Relaxed);
                shared.worker_cv.notify_all();
                if shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                continue;
            }

            eprintln!("DIAG worker: plain job id={} type={:?} segs={}", job.id, job.job_type, job.input.segments.len());
            match shared.executor.execute(&job) {
                | Ok(_) => {
                    shared.jobs_completed.fetch_add(1, Ordering::Relaxed);
                },
                | Err(e) => {
                    shared.jobs_failed.fetch_add(1, Ordering::Relaxed);
                    tracing::error!(job_id = job.id, error = ?e, "compaction job failed");
                },
            }
            // INV1: the plain path acquires inputs itself, so it must release
            // them here — a plain L0 job that skips this wedges the
            // generation flag shut and strands its input ids in-flight
            // forever (no L0 compaction ever again; L0 grows every cycle).
            shared.release_job(&job);
            // INV1 release: plain-job inputs free for re-admission. Workers
            // own release on both paths — the coordinator never clears.
            shared.release_job(&job);
            shared.worker_cv.notify_all();
            shared.active_workers.fetch_sub(1, Ordering::Relaxed);
            shared.worker_cv.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;

    use crate::{
        compaction::job::CompactionOutput,
        keypair::{
            DEFAULT_NS,
            KeyBytes,
            ValueBytes,
        },
        memtable::Memtable,
        segment::Segment,
    };

    fn make_segment(dir: &std::path::Path, id: u64, keys: &[&str]) -> Arc<Segment> {
        let mem = Arc::new(Memtable::new(id, u64::MAX));
        for (i, k) in keys.iter().enumerate() {
            let key = KeyBytes::new(DEFAULT_NS, Bytes::copy_from_slice(k.as_bytes()), 1000 + i as u128);
            let val = ValueBytes::new(DEFAULT_NS, Bytes::copy_from_slice(k.as_bytes()));
            let _ = mem.put(key, val);
        }
        let path = dir.join(format!("segtest-{id}"));
        let (seg, _lo, _hi) =
            crate::compact::flush_memtable(mem, path, id).expect("flush fixture");
        seg
    }

    fn test_engine() -> (CompactionEngine, tempfile::TempDir) {
        let dir = tempfile::TempDir::new().unwrap();
        let vm = Arc::new(VersionManager::new(7));
        let registry =
            Arc::new(crate::compaction::registry::SegmentRegistry::new(dir.path().to_path_buf()));
        let executor = Arc::new(CompactionExecutor::with_planner(
            Arc::clone(&vm),
            dir.path().to_path_buf(),
            None,
            Arc::clone(&registry),
            crate::compaction::SubcompactionPlanner::new(),
        ));
        let engine = CompactionEngine::new(
            executor,
            vm,
            registry,
            dir.path().to_path_buf(),
        );
        (engine, dir)
    }

    #[test]
    fn width_bounds_frozen() {
        assert!(min_workers() >= 2);
        assert!(max_workers() >= min_workers());
    }

    #[test]
    fn aimd_target_clamps() {
        let (engine, _dir) = test_engine();
        engine.set_desired_workers(usize::MAX);
        assert_eq!(engine.desired_workers(), max_workers());
        engine.set_desired_workers(0);
        assert_eq!(engine.desired_workers(), min_workers());
    }

    #[test]
    fn gate_excludes_overlapping_inputs() {
        let (engine, _dir) = test_engine();
        assert!(engine.try_acquire(&[1, 2, 3], false).unwrap_or(false));
        assert!(!engine.try_acquire(&[2, 9], false).unwrap_or(true));
        assert!(engine.try_acquire(&[8, 9], false).unwrap_or(true));
        engine.release(&[1, 2, 3], false);
        assert!(engine.try_acquire(&[2], false).unwrap_or(false));
        let ids = engine.in_flight_ids();
        assert!(ids.contains(&2) && ids.contains(&8) && ids.contains(&9));
    }

    #[test]
    fn generation_gate_serializes_l0() {
        let (engine, _dir) = test_engine();
        assert!(engine.try_acquire(&[1], true).unwrap_or(false));
        assert!(!engine.try_acquire(&[2], true).unwrap_or(true));
        engine.release(&[1], true);
        assert!(engine.try_acquire(&[2], true).unwrap_or(false));
        engine.release(&[2], true);
    }

    #[test]
    fn session_lifecycle() {
        let (engine, dir) = test_engine();
        let seg_a = make_segment(dir.path(), 900, &["a", "b"]);
        let seg_b = make_segment(dir.path(), 901, &["c", "d"]);
        let _ = seg_a.clone();

        let sid = engine.open_session(2, vec![900, 901], dummy_job());
        let r1 = crate::levels::KeyRange::new(b"a".to_vec(), b"m".to_vec(), 100);
        assert!(matches!(
            engine.complete_slice(
                sid,
                vec![(Arc::clone(&seg_a), r1)],
                10,
                5
            ),
            SliceOutcome::Pending
        ));
        let r2 = crate::levels::KeyRange::new(b"m".to_vec(), b"z".to_vec(), 101);
        match engine.complete_slice(sid, vec![(seg_b, r2)], 8, 4) {
            | SliceOutcome::Commit(outputs, install_job, br, bw) => {
                assert_eq!(outputs.len(), 2);
                assert_eq!(br, 18);
                assert_eq!(bw, 9);
                assert_eq!(install_job.input.segments.len(), 0);
            },
            | other => panic!("expected Commit, got {other:?}"),
        }
        let _ = dir;
    }

    #[test]
    fn abort_releases_inputs() {
        let (engine, _dir) = test_engine();
        let sid = engine.open_session(3, vec![30, 31], dummy_job());
        engine.abort_session(sid);
        assert!(engine.try_acquire(&[30, 31], false).unwrap_or(false));
        assert!(matches!(
            engine.complete_slice(sid, vec![(dummy_segment(), dummy_range())], 0, 0),
            SliceOutcome::Orphaned
        ));
    }

    fn dummy_job() -> CompactionJob {
        let input = crate::compaction::job::CompactionInput {
            level: 0,
            segments: vec![],
            key_range: crate::levels::KeyRange::new(vec![], vec![], 0),
            total_size: 0,
        };
        let output = CompactionOutput::new(1, 1024 * 1024);
        CompactionJob {
            id: 1,
            job_type: CompactionJobType::L0Compaction,
            input,
            next_level_input: None,
            output,
            score: 1.0,
            can_parallelize: false,
            allocated_segment_ids: vec![1],
            session: None,
        }
    }

    fn dummy_segment() -> Arc<Segment> {
        let mem = Arc::new(Memtable::new(999, u64::MAX));
        let dir = std::env::temp_dir().join(format!("cesiumdb_dummy_seg_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (seg, _lo, _hi) =
            crate::compact::flush_memtable(mem, dir.join("dummy"), 9999).expect("flush");
        seg
    }

    fn dummy_range() -> crate::levels::KeyRange {
        crate::levels::KeyRange::new(vec![], vec![], 0)
    }

}

#[cfg(test)]
mod worker_tests {
    use bytes::Bytes;

    use super::*;
    use crate::{
        compaction::job::{
            CompactionInput,
            CompactionOutput,
        },
        keypair::{
            DEFAULT_NS,
            KeyBytes,
            ValueBytes,
        },
        memtable::Memtable,
    };

    fn flush_seg(dir: &std::path::Path, id: u64, keys: &[&str]) -> Arc<crate::segment::Segment> {
        let mem = Arc::new(Memtable::new(id, u64::MAX));
        for (i, k) in keys.iter().enumerate() {
            let key = KeyBytes::new(DEFAULT_NS, Bytes::copy_from_slice(k.as_bytes()), 100 + i as u128);
            let val = ValueBytes::new(DEFAULT_NS, Bytes::copy_from_slice(k.as_bytes()));
            let _ = mem.put(key, val);
        }
        let (seg, _lo, _hi) =
            crate::compact::flush_memtable(mem, dir.join(format!("wt-{id}")), id)
                .expect("flush fixture");
        seg
    }

    /// End-to-end: a real L0→L1 merge flows through the engine worker
    /// (dequeue → execute_slice-less single path → install), with graceful
    /// shutdown so worker profiling data flushes.
    #[test]
    fn engine_executes_real_level_compaction() {
        let dir = tempfile::TempDir::new().unwrap();
        let vm = Arc::new(VersionManager::new(7));
        let registry = Arc::new(crate::compaction::registry::SegmentRegistry::new(
            dir.path().to_path_buf(),
        ));
        let manifest = None;
        let executor = Arc::new(CompactionExecutor::with_planner(
            Arc::clone(&vm),
            dir.path().to_path_buf(),
            manifest.clone(),
            Arc::clone(&registry),
            crate::compaction::SubcompactionPlanner::new(),
        ));
        let engine = CompactionEngine::new(
            Arc::clone(&executor),
            Arc::clone(&vm),
            Arc::clone(&registry),
            dir.path().to_path_buf(),
        );
        engine.start_workers();

        // two L0 segments with disjoint keys
        let seg_a = flush_seg(dir.path(), 1, &["apple", "banana"]);
        let seg_b = flush_seg(dir.path(), 2, &["cherry", "date"]);

        let input = CompactionInput::with_key_range(
            0,
            vec![Arc::clone(&seg_a), Arc::clone(&seg_b)],
            &[
                crate::levels::KeyRange::new(b"apple".to_vec(), b"banana".to_vec(), 1),
                crate::levels::KeyRange::new(b"cherry".to_vec(), b"date".to_vec(), 2),
            ],
        );
        // the executor indexes allocated_segment_ids[0] for the output
        let job = CompactionJob::new(
            1,
            CompactionJobType::L0Compaction,
            input,
            None,
            CompactionOutput::new(1, 1024 * 1024),
            vec![10],
        );

        engine.enqueue(job);
        // wait for the worker to complete it
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while engine.jobs_completed() == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(engine.jobs_completed(), 1, "worker executed the job");

        engine.shutdown();
    }
}

#[cfg(test)]
mod session_worker_tests {
    use bytes::Bytes;

    use super::*;
    use crate::{
        compaction::job::{
            CompactionInput,
            CompactionOutput,
        },
        keypair::{
            DEFAULT_NS,
            KeyBytes,
            ValueBytes,
        },
        memtable::Memtable,
    };

    /// Serialized key form: ns(u64 LE) ‖ key ‖ (u128::MAX − ts) — the same
    /// bytes the executor's scan bounds expect.
    fn ser(ns: u64, key: &[u8], ts: u128) -> Vec<u8> {
        let mut v = Vec::with_capacity(8 + key.len() + 16);
        v.extend_from_slice(&ns.to_le_bytes());
        v.extend_from_slice(key);
        v.extend_from_slice(&(u128::MAX - ts).to_be_bytes());
        v
    }

    fn flush_seg(
        dir: &std::path::Path,
        id: u64,
        keys: &[&str],
    ) -> Arc<crate::segment::Segment> {
        let mem = Arc::new(Memtable::new(id, u64::MAX));
        for (i, k) in keys.iter().enumerate() {
            let key = KeyBytes::new(
                DEFAULT_NS,
                Bytes::copy_from_slice(k.as_bytes()),
                100 + i as u128,
            );
            let val = ValueBytes::new(DEFAULT_NS, Bytes::copy_from_slice(k.as_bytes()));
            let _ = mem.put(key, val);
        }
        let (seg, _lo, _hi) =
            crate::compact::flush_memtable(mem, dir.join(format!("sw-{id}")), id)
                .expect("flush fixture");
        seg
    }

    fn test_engine(dir: &std::path::Path) -> CompactionEngine {
        let vm = Arc::new(VersionManager::new(7));
        let registry = Arc::new(crate::compaction::registry::SegmentRegistry::new(
            dir.to_path_buf(),
        ));
        let executor = Arc::new(CompactionExecutor::with_planner(
            Arc::clone(&vm),
            dir.to_path_buf(),
            None,
            Arc::clone(&registry),
            crate::compaction::SubcompactionPlanner::new(),
        ));
        CompactionEngine::new(
            executor,
            vm,
            registry,
            dir.to_path_buf(),
        )
    }

    /// Two-slice L0 session end-to-end through the worker pool: slices run
    /// concurrently, the last one commits for the whole session (INV3).
    #[test]
    fn two_slice_session_commits_atomically() {
        let dir = tempfile::TempDir::new().unwrap();
        let engine = test_engine(dir.path());

        let seg_l0a = flush_seg(dir.path(), 1, &["apple", "avocado"]);
        let seg_l0b = flush_seg(dir.path(), 2, &["mango", "melon"]);
        let seg_l1a = flush_seg(dir.path(), 3, &["banana"]);
        let seg_l1b = flush_seg(dir.path(), 4, &["peach"]);
        let l1_a = vec![Arc::clone(&seg_l1a)];
        let l1_b = vec![Arc::clone(&seg_l1b)];

        let input_ids: Vec<u64> = [
            seg_l0a.id(),
            seg_l0b.id(),
            seg_l1a.id(),
            seg_l1b.id(),
        ]
        .into_iter()
        .collect();
        let broad = |id: u64| crate::levels::KeyRange::new(vec![], vec![0xFF; 8], id);
        let install_job = crate::compaction::CompactionJob::new(
            1,
            CompactionJobType::L0Compaction,
            CompactionInput::with_key_range(
                0,
                vec![Arc::clone(&seg_l0a), Arc::clone(&seg_l0b)],
                &[broad(seg_l0a.id()), broad(seg_l0b.id())],
            ),
            Some(CompactionInput::with_key_range(
                1,
                vec![Arc::clone(&seg_l1a), Arc::clone(&seg_l1b)],
                &[broad(seg_l1a.id()), broad(seg_l1b.id())],
            )),
            CompactionOutput::new(1, 1024 * 1024),
            vec![],
        );
        let sid = engine.open_session(2, input_ids, install_job);
        engine.start_workers();

        // slice jobs: all L0 inputs shared; L1 subset per slice. Bounds are
        // serialized keys spanning both namespaces (DEFAULT_NS=0).
        let (lo, mid, hi) = (
            ser(DEFAULT_NS, b"a", 0),
            ser(DEFAULT_NS, b"m", u128::MAX),
            ser(DEFAULT_NS, b"z", u128::MAX),
        );
        for (i, (start, end, l1segs)) in [
            (lo.clone(), mid.clone(), &l1_a),
            (mid.clone(), hi.clone(), &l1_b),
        ]
        .into_iter()
        .enumerate()
        {
            let out_id = 100 + i as u64;
            let broad = |id: u64| crate::levels::KeyRange::new(vec![], vec![0xFF; 8], id);
            let mut slice_job = crate::compaction::CompactionJob::new(
                100 + i as u64,
                CompactionJobType::L0Compaction,
                CompactionInput::with_key_range(
                    0,
                    all_l0_snapshot(&seg_l0a, &seg_l0b),
                    &[broad(seg_l0a.id()), broad(seg_l0b.id())],
                ),
                Some(CompactionInput::with_key_range(
                    1,
                    l1segs.clone(),
                    &l1segs.iter().map(|s| broad(s.id())).collect::<Vec<_>>(),
                )),
                CompactionOutput::new(1, 1024 * 1024),
                vec![out_id],
            );
            slice_job.session = Some(SessionSlice {
                session_id: sid,
                output_segment_id: out_id,
                start: Bytes::copy_from_slice(&start),
                end: Bytes::copy_from_slice(&end),
                is_last: true,
            });
            engine.enqueue(slice_job);
        }

        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while engine.jobs_completed() < 1 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(engine.jobs_completed() >= 1, "session install must complete");
        assert!(
            engine.shared.sessions.lock().is_empty(),
            "session table empty after commit"
        );

        engine.shutdown();
    }

    fn all_l0_snapshot(
        a: &Arc<crate::segment::Segment>,
        b: &Arc<crate::segment::Segment>,
    ) -> Vec<Arc<crate::segment::Segment>> {
        vec![Arc::clone(a), Arc::clone(b)]
    }

    /// INV7 abort path: inputs released, generation gate opens.
    #[test]
    fn aborted_session_releases_inputs_and_generation() {
        let dir = tempfile::TempDir::new().unwrap();
        let engine = test_engine(dir.path());

        let ids = vec![30u64, 31];
        let sid = engine.open_session(2, ids.clone(), dummy_install_job());
        engine.abort_session(sid);

        assert!(engine.try_acquire(&ids, true).unwrap_or(false));
        assert!(!engine.is_shutdown());
        engine.shutdown();
    }

    fn dummy_install_job() -> crate::compaction::CompactionJob {
        crate::compaction::CompactionJob::new(
            1,
            CompactionJobType::L0Compaction,
            CompactionInput {
                level: 0,
                segments: vec![],
                key_range: crate::levels::KeyRange::new(vec![], vec![], 0),
                total_size: 0,
            },
            None,
            crate::compaction::job::CompactionOutput::new(1, 1024 * 1024),
            vec![],
        )
    }

    use crate::compaction::job::SessionSlice;
}
