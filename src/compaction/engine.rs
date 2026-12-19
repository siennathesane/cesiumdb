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
//! - INV1 (input exclusion, design §3.5): `try_acquire` is the ONLY path that
//!   marks segments in-flight — one mutex-held check-then-act, replacing the
//!   three historical racing entry points. The historical `queue.is_empty() ⇒
//!   in_flight.clear()` sledgehammer is gone: releases happen only via
//!   `release`, so a spurious empty queue can never let a second job acquire
//!   live inputs.
//! - Generation gate: at most one uncommitted L0 generation (§3.3 — the
//!   inter-generation serialization invariant, preserved verbatim).
//! - Width: workers above the AIMD target park; every work item is one queue
//!   item, so total thread fan-out equals pool width by construction.

use std::{
    collections::{
        HashMap,
        HashSet,
    },
    path::PathBuf,
    sync::{
        Arc,
        atomic::{
            AtomicBool,
            AtomicU64,
            AtomicUsize,
            Ordering,
        },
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
        CompactionJob,
        CompactionJobType,
        executor::{
            CompactionExecutor,
            ExecutorError,
        },
        registry::SegmentRegistry,
    },
    levels::KeyRange,
    version::VersionManager,
};

/// Lifecycle phase of one in-flight session (design §13). Transitions are
/// mutex-ordered under the sessions lock — there is no CAS (R5-12).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionPhase {
    /// slices still running
    Running,
    /// last slice landed; install in progress (the session STAYS in the
    /// table so an install failure can always find it — R3-1)
    Committing,
    /// abort in progress; outputs are being marked
    Aborting,
}

/// Accumulated state of one in-flight L0 session (design §13): the
/// slices run concurrently; when the LAST slice completes, the engine
/// commits all outputs in a single install (INV3 all-or-nothing). A slice
/// failure aborts: no manifest edits, no version update, outputs deleted.
pub struct SessionState {
    /// lifecycle phase
    pub phase: SessionPhase,
    /// slices admitted but not yet popped
    pub pending: usize,
    /// slices popped and executing
    pub executing: usize,
    /// slices not yet completed (invariant: pending + executing == remaining
    /// while the session is Running)
    pub remaining: usize,
    /// last pop or completion — the Tier-2 slow-session DIAG input
    pub last_progress: std::time::Instant,
    /// outputs (segment, range) from completed slices, in slice order
    pub outputs: Vec<(Arc<crate::segment::Segment>, KeyRange)>,
    /// byte totals for telemetry, aggregated at commit (with the per-side
    /// read split for per-level attribution — D7/R6-10; R10-5)
    pub bytes_read: u64,
    pub bytes_read_source: u64,
    pub bytes_read_base: u64,
    pub bytes_written: u64,
    /// l0 generation gate is held by this session
    pub holds_generation: bool,
    /// the originating job's input segments (released at commit/abort)
    pub input_ids: Vec<u64>,
    /// the original whole-batch job: supplies inputs_to_delete + levels for
    /// the single install at commit
    pub install_job: CompactionJob,
    /// one recorder Arc per slice, shared with the slice jobs (R7-6: the
    /// reaper can fold recorders of slices that never completed)
    pub(crate) recorders: Vec<crate::compaction::recorder::RollRecorder>,
    /// set before abort/reaper mutates anything; executing slices observe
    /// their clone and stop producing rolls
    pub cancel: crate::compaction::recorder::CancelFlag,
}

impl SessionState {
    /// Every segment id this session has written or holds: completed-slice
    /// outputs ∪ every recorder's allocated ids (R5-3a/R8-14).
    pub fn written_ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.outputs.iter().map(|(s, _)| s.id()).collect();
        for rec in &self.recorders {
            for id in rec.ids() {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        ids
    }
}

/// Outcome of recording a completed slice.
pub enum SliceOutcome {
    /// session still has pending slices
    Pending,
    /// last slice landed: install these outputs against this job. The
    /// session STAYS in the table in the Committing phase — the install
    /// outcome must be reported back via [`EngineShared::finish_install`]
    /// so both paths can always find their session (R3-1).
    Commit(
        Vec<(Arc<crate::segment::Segment>, KeyRange)>,
        CompactionJob,
        u64,
        u64,
        u64,
        u64,
        u64,
    ),
    /// the session was already aborted (a sibling slice failed): discard.
    /// The late slice marks its OWN outputs from its recorder before
    /// dropping them (D1 fix) — done by the caller, which holds the job.
    Orphaned,
}

impl std::fmt::Debug for SliceOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            | SliceOutcome::Pending => write!(f, "Pending"),
            | SliceOutcome::Commit(outputs, _job, br, _, _, bw, sid) => write!(
                f,
                "Commit(sid={sid}, {} outputs, {br} read, {bw} written)",
                outputs.len()
            ),
            | SliceOutcome::Orphaned => write!(f, "Orphaned"),
        }
    }
}

/// Handles handed back from `open_session`: the session id plus the
/// per-slice recorder/cancel clones that go into the slice jobs.
pub struct SessionHandles {
    pub session_id: u64,
    pub(crate) recorders: Vec<crate::compaction::recorder::RollRecorder>,
    pub cancel: crate::compaction::recorder::CancelFlag,
}

/// Drop guard for the pop-site `executing` counter (§13, R5-3c): decrements
/// exactly once — at completion (armed `done`) or at drop (panic/unwind), so
/// the counters can never lie about who owns a slice.
pub struct SliceExecGuard {
    shared: Arc<EngineShared>,
    session_id: u64,
    done: bool,
}

impl SliceExecGuard {
    /// Arms the guard: the completion path already decremented `executing`.
    pub fn disarm(&mut self) {
        self.done = true;
    }
}

impl Drop for SliceExecGuard {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let mut sessions = self.shared.sessions.lock();
        if let Some(state) = sessions.get_mut(&self.session_id) {
            state.executing = state.executing.saturating_sub(1);
            state.last_progress = std::time::Instant::now();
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
///
/// Global lock order (design §13 / R7-10, DC-4): admission → {in_flight,
/// sessions, runway}; sessions → registry → in_flight (reaper/abort — and
/// every abort path runs its marks + `remove_dir_all` AFTER the sessions
/// guard drops); install → manifest-writer (the install funnel takes the
/// registry locks inside the install mutex, executor.rs marks/registers) —
/// all acyclic; no other nesting is permitted.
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
    /// Tier-1 reaper firings: every nonzero value is a residual-bug signal
    /// (accounting broke somewhere — S1 soak gate asserts silence, R6-13)
    pub sessions_reaped: AtomicU64,
    /// benign admission bounces (full runway / shutdown / contention):
    /// retried next tick
    pub admission_bounced: AtomicU64,
    /// acquire-then-abort admissions: a nonzero value is an invariant-break
    /// signal and must page someone (design §12)
    pub admission_rolled_back: AtomicU64,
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

    /// Opens a session: allocates the id, installs the phase machine with
    /// `pending = total_slices`, and creates one recorder Arc per slice plus
    /// the cancel flag (shared clones go into both the table and the slice
    /// jobs — §13).
    pub fn open_session(
        &self,
        total_slices: usize,
        input_ids: Vec<u64>,
        install_job: CompactionJob,
    ) -> SessionHandles {
        let sid = self.next_session_id.fetch_add(1, Ordering::AcqRel);
        let recorders: Vec<crate::compaction::recorder::RollRecorder> = (0..total_slices)
            .map(|_| crate::compaction::recorder::RollRecorder::new())
            .collect();
        let cancel = crate::compaction::recorder::new_cancel();
        // R9-1: only an L0 session holds the L0 generation gate. A level or
        // trivial-move session releasing `true` unconditionally would OPEN
        // the gate while an L0 session is still in flight — INV4 broken.
        let holds_generation = install_job.job_type == CompactionJobType::L0Compaction;
        let state = SessionState {
            phase: SessionPhase::Running,
            pending: total_slices,
            executing: 0,
            remaining: total_slices,
            last_progress: std::time::Instant::now(),
            outputs: Vec::new(),
            bytes_read: 0,
            bytes_read_source: 0,
            bytes_read_base: 0,
            bytes_written: 0,
            holds_generation,
            input_ids,
            install_job,
            recorders: recorders.clone(),
            cancel: Arc::clone(&cancel),
        };
        self.sessions.lock().insert(sid, state);
        SessionHandles {
            session_id: sid,
            recorders,
            cancel,
        }
    }

    /// Pop-site accounting (§13, R5-3c): `pending -= 1; executing += 1` and
    /// `last_progress = now`, under the sessions mutex. Returns a guard that
    /// decrements `executing` on drop, so a panic between pop and completion
    /// routes through the catch-unwind handler with truthful counters.
    pub fn slice_popped(self: &Arc<Self>, session_id: u64) -> Option<SliceExecGuard> {
        {
            let mut sessions = self.sessions.lock();
            let state = sessions.get_mut(&session_id)?;
            if state.pending == 0 {
                return None;
            }
            state.pending -= 1;
            state.executing += 1;
            state.last_progress = std::time::Instant::now();
        }
        Some(SliceExecGuard {
            shared: Arc::clone(self),
            session_id,
            done: false,
        })
    }

    /// Records a completed slice. `allocated` is the slice's own recorder —
    /// its pairs are authoritative for the slice's rolls, so the fold into
    /// the session's telemetry covers exactly what the slice wrote.
    pub fn complete_slice(
        &self,
        session_id: u64,
        outputs: Vec<(Arc<crate::segment::Segment>, KeyRange)>,
        bytes_read: u64,
        bytes_read_source: u64,
        bytes_read_base: u64,
        bytes_written: u64,
    ) -> SliceOutcome {
        let mut sessions = self.sessions.lock();
        let Some(state) = sessions.get_mut(&session_id) else {
            return SliceOutcome::Orphaned;
        };
        state.outputs.extend(outputs);
        state.bytes_read += bytes_read;
        state.bytes_read_source += bytes_read_source;
        state.bytes_read_base += bytes_read_base;
        state.bytes_written += bytes_written;
        state.executing = state.executing.saturating_sub(1);
        state.remaining = state.remaining.saturating_sub(1);
        state.last_progress = std::time::Instant::now();
        if state.remaining == 0 {
            // Committing keeps the session in the table (R3-1): both install
            // outcomes must find it.
            state.phase = SessionPhase::Committing;
            let sid = session_id;
            SliceOutcome::Commit(
                state.outputs.clone(),
                state.install_job.clone(),
                state.bytes_read,
                state.bytes_read_source,
                state.bytes_read_base,
                state.bytes_written,
                sid,
            )
        } else {
            SliceOutcome::Pending
        }
    }

    /// Reports the install outcome for a Committing session (§13).
    /// Ok → remove session, release inputs (the caller registers outputs
    /// BEFORE calling this, so registration precedes the id release).
    /// Err → Aborting: mark every id in the slice recorders ∪ outputs,
    /// remove, release. Both outcomes always find their session; the strand
    /// shape is unreachable.
    pub fn finish_install(&self, session_id: u64, outcome: Result<(), ()>) -> bool {
        let state = {
            let mut sessions = self.sessions.lock();
            let Some(state) = sessions.get_mut(&session_id) else {
                return false;
            };
            if outcome.is_ok() {
                sessions.remove(&session_id).expect("checked above")
            } else {
                state.phase = SessionPhase::Aborting;
                let state = sessions.remove(&session_id).expect("checked above");
                state
            }
        };
        if outcome.is_err() {
            let ids = state.written_ids();
            for id in &ids {
                self.registry.mark_for_deletion(*id);
            }
            // Shadow booking (R6-4, corrected per R10-1 — see abort_session).
            let mut shadow: u64 = state
                .outputs
                .iter()
                .map(|(s, _)| s.size_in_bytes())
                .sum::<u64>();
            for rec in &state.recorders {
                if !rec.is_retired() {
                    shadow += rec.total_bytes();
                    rec.retire();
                }
            }
            crate::stats::record_shadow(crate::stats::ShadowProducer::Session, shadow);
            crate::stats::record_shadow_read(
                crate::stats::ShadowProducer::Session,
                state.bytes_read,
            );
            // R9-3: the level-dir candidate deletes only the (unreferenced)
            // dest shadow; the source dir lives at the INPUT level's path,
            // never at the two candidates, unless output == input level
            // (impossible: a trivial move changes levels).
            self.delete_shadow_dirs(state.install_job.output.level, &ids);
        }
        self.release(&state.input_ids, state.holds_generation);
        true
    }

    /// Aborts a session: cancel flag first (in-flight slices stop producing
    /// rolls), then every written id is marked from the recorders ∪ outputs
    /// (R1-7: the failing slice's own rolls included — its recorder is in
    /// the table), then remove + release. Idempotent: a missing session
    /// returns None.
    pub fn abort_session(&self, session_id: u64) -> Option<Vec<u64>> {
        let state = {
            let mut sessions = self.sessions.lock();
            let mut state = sessions.remove(&session_id)?;
            state.cancel.store(true, Ordering::Release);
            state.phase = SessionPhase::Aborting;
            state
        };
        let marked = state.written_ids();
        for id in &marked {
            self.registry.mark_for_deletion(*id);
        }
        // Shadow booking (R6-4, corrected per R10-1): completed slices'
        // bytes are their OUTPUT file sizes; UNRETIRED recorders' bytes are
        // the never-finished slices' payloads. Retire as booked — a late
        // path seeing the flag knows the snapshot covered it (R10-3).
        let mut shadow: u64 = state
            .outputs
            .iter()
            .map(|(s, _)| s.size_in_bytes())
            .sum::<u64>();
        for rec in &state.recorders {
            if !rec.is_retired() {
                shadow += rec.total_bytes();
                rec.retire();
            }
        }
        crate::stats::record_shadow(crate::stats::ShadowProducer::Session, shadow);
        // R10-4: the failed session's device READS book to the shadow-read
        // ledger — the read-side twin of R2-3.
        crate::stats::record_shadow_read(crate::stats::ShadowProducer::Session, state.bytes_read);
        // R9-3: unregistered shadows are physically reclaimed NOW — the
        // mark alone zombifies (cleanup evicts ids absent from the map).
        self.delete_shadow_dirs(state.install_job.output.level, &marked);
        // INV1 release on abort: inputs become re-acquirable. Without
        // this, an aborted session's ids stay in in_flight forever and
        // the same L0 merge can never be scheduled again.
        self.release(&state.input_ids, state.holds_generation);
        Some(marked)
    }

    /// The slice-Err path (§13): marks the failing slice's own rolls from
    /// its recorder, then aborts the session if it still exists. When the
    /// session is already gone (late-Err after a sibling's abort — R5-3c)
    /// the marks STILL land, because the recorder travels with the slice
    /// job. Returns the ids marked from this slice's recorder.
    pub(crate) fn fail_slice(
        &self,
        session_id: u64,
        allocated: &crate::compaction::recorder::RollRecorder,
        output_level: u8,
    ) -> Vec<u64> {
        let mut marked: Vec<u64> = Vec::new();
        for id in allocated.ids() {
            self.registry.mark_for_deletion(id);
            marked.push(id);
        }
        // abort the (possible) session; its release is idempotent and its
        // own marks skip ids already marked
        if self.abort_session(session_id).is_none() {
            // session gone (late-Err twin, R5-3c). R10-3: the abort's
            // snapshot booked this recorder IF it existed in the table and
            // was unretired then — the retire flag is the booked-marker;
            // an unretired recorder here books exactly once now.
            if !allocated.is_retired() {
                crate::stats::record_shadow(
                    crate::stats::ShadowProducer::Session,
                    allocated.total_bytes(),
                );
                allocated.retire();
            }
            self.delete_shadow_dirs(output_level, &marked);
        }
        marked
    }

    /// The reaper tick (§13, R5-1): called from the coordinator. Tier 1 —
    /// residual-bug abort for the lost-after-pop shape (phase-guarded per
    /// R7-8). Tier 2 — slow-session DIAG only, never abort (a slice genuinely
    /// mid-write must not be killed). Also asserts the live accounting
    /// invariant per session.
    pub fn reap_tick(&self) {
        let now = std::time::Instant::now();
        const SLOW_REPORT: std::time::Duration = std::time::Duration::from_secs(60);
        let victims: Vec<u64> = {
            let sessions = self.sessions.lock();
            let mut v = Vec::new();
            for (sid, st) in sessions.iter() {
                if st.phase != SessionPhase::Running {
                    continue;
                }
                if st.pending + st.executing != st.remaining {
                    tracing::error!(
                        session_id = sid,
                        pending = st.pending,
                        executing = st.executing,
                        remaining = st.remaining,
                        "SESSION ACCOUNTING BROKEN: pending+executing != remaining"
                    );
                }
                if st.remaining > 0 && st.pending == 0 && st.executing == 0 {
                    v.push(*sid);
                } else if st.executing > 0 && now.duration_since(st.last_progress) > SLOW_REPORT {
                    tracing::warn!(
                        session_id = sid,
                        executing = st.executing,
                        stalled_for_s = now.duration_since(st.last_progress).as_secs(),
                        "slow session (DIAG only, never aborted)"
                    );
                }
            }
            v
        };
        for sid in victims {
            // R11-8: count only a reap that actually reaped.
            if self.abort_session(sid).is_some() {
                self.sessions_reaped.fetch_add(1, Ordering::Relaxed);
                tracing::error!(
                    session_id = sid,
                    "TIER-1 REAPER: lost-slice session aborted"
                );
            }
        }
    }

    /// Physically deletes the shadow output dirs of an aborted session
    /// (R9-3) — see the CompactionEngine facade comment.
    pub fn delete_shadow_dirs(&self, output_level: u8, ids: &[u64]) {
        for id in ids {
            let candidates = [
                self.base_path.join("segments").join(id.to_string()),
                self.base_path
                    .join(format!("L{}", output_level))
                    .join("segments")
                    .join(id.to_string()),
            ];
            for dir in candidates {
                if dir.exists() {
                    let _ = std::fs::remove_dir_all(&dir);
                }
            }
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

    /// Releases a JOB's input ids WITHOUT touching the L0 generation gate
    /// (R11-2): slice-level exits (late pop, slice Err, Orphaned) run under
    /// a session whose gate ownership is handled by the SESSION's exits
    /// (`finish_install`/`abort_session` via `holds_generation`). The
    /// gate is a boolean, not a refcount — a value-typed release from a
    /// slice job opened it while another L0 session was in flight.
    pub fn release_job_ids_only(&self, job: &CompactionJob) {
        let mut ids: Vec<u64> = job.input.segments.iter().map(|s| s.id()).collect();
        if let Some(next) = &job.next_level_input {
            ids.extend(next.segments.iter().map(|s| s.id()));
        }
        self.release(&ids, false)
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
            sessions_reaped: AtomicU64::new(0),
            admission_bounced: AtomicU64::new(0),
            admission_rolled_back: AtomicU64::new(0),
        });
        CompactionEngine {
            shared,
            handles: Arc::new(Mutex::new(Vec::new())),
        }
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

    /// Physically deletes the shadow output dirs of an aborted session
    /// (R9-3): aborted outputs are NEVER registered (registration happens
    /// only on install success), so marking alone zombifies — the dirs must
    /// be unlinked here or they ratchet until the next open's sweep. Safe:
    /// no manifest entry, no version reference, no reader can reach them.
    pub fn delete_shadow_dirs(&self, output_level: u8, ids: &[u64]) {
        self.shared.delete_shadow_dirs(output_level, ids)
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
    ) -> SessionHandles {
        self.shared
            .open_session(total_slices, input_ids, install_job)
    }

    pub fn slice_popped(&self, session_id: u64) -> Option<SliceExecGuard> {
        self.shared.slice_popped(session_id)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn complete_slice(
        &self,
        session_id: u64,
        outputs: Vec<(Arc<crate::segment::Segment>, KeyRange)>,
        bytes_read: u64,
        bytes_read_source: u64,
        bytes_read_base: u64,
        bytes_written: u64,
    ) -> SliceOutcome {
        self.shared.complete_slice(
            session_id,
            outputs,
            bytes_read,
            bytes_read_source,
            bytes_read_base,
            bytes_written,
        )
    }

    pub fn finish_install(&self, session_id: u64, outcome: Result<(), ()>) -> bool {
        self.shared.finish_install(session_id, outcome)
    }

    pub fn abort_session(&self, session_id: u64) -> Option<Vec<u64>> {
        self.shared.abort_session(session_id)
    }

    /// Test-only handle: production paths mark via `EngineShared::fail_slice`
    /// inside `worker_pass`; the termination tests drive the late-Err twin
    /// directly through this wrapper.
    #[cfg(test)]
    pub(crate) fn fail_slice(
        &self,
        session_id: u64,
        allocated: &crate::compaction::recorder::RollRecorder,
        output_level: u8,
    ) -> Vec<u64> {
        self.shared.fail_slice(session_id, allocated, output_level)
    }

    pub fn reap_tick(&self) {
        self.shared.reap_tick()
    }

    pub fn sessions_reaped(&self) -> u64 {
        self.shared.sessions_reaped.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn sessions_table(&self) -> parking_lot::MutexGuard<'_, HashMap<u64, SessionState>> {
        self.shared.sessions.lock()
    }

    #[cfg(test)]
    pub(crate) fn session_phase(&self, session_id: u64) -> Option<SessionPhase> {
        self.shared
            .sessions
            .lock()
            .get(&session_id)
            .map(|s| s.phase)
    }

    pub fn admission_bounced(&self) -> u64 {
        self.shared.admission_bounced.load(Ordering::Relaxed)
    }

    pub fn admission_rolled_back(&self) -> u64 {
        self.shared.admission_rolled_back.load(Ordering::Relaxed)
    }

    pub fn is_shutdown(&self) -> bool {
        self.shared.shutdown.load(Ordering::Acquire)
    }

    /// Counted runway push — the ONLY push path admission uses. Errors are
    /// returned, never swallowed (§12).
    pub fn push(&self, job: CompactionJob) -> Result<(), CompactionJob> {
        self.shared.runway.push(job)
    }

    pub fn runway_len(&self) -> usize {
        self.shared.runway.len()
    }

    /// True while any session is in the table (Running/Committing/Aborting).
    pub fn has_live_sessions(&self) -> bool {
        !self.shared.sessions.lock().is_empty()
    }

    /// Live session count — the `in_progress` half of the stats partition.
    pub fn live_sessions(&self) -> usize {
        self.shared.sessions.lock().len()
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
                "(sid={sid} phase={:?} remaining={} pending={} executing={} outputs={} rec_ids={})",
                st.phase,
                st.remaining,
                st.pending,
                st.executing,
                st.outputs.len(),
                st.recorders.iter().map(|r| r.ids().len()).sum::<usize>(),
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
        self.shared
            .desired_workers
            .store(clamped, Ordering::Release);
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
        // Supervisor loop (§13, R1-13/R5-13): a panicking pass must never
        // shrink the pool or skip the job's abort handling — the thread
        // survives and keeps pulling work.
        loop {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            let pass = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Self::worker_pass(Arc::clone(&shared));
            }));
            if pass.is_err() {
                shared.jobs_failed.fetch_add(1, Ordering::Relaxed);
                eprintln!("DIAG worker: pass panicked; supervisor loop continues");
            }
        }
    }

    /// One worker pass: park / pop / execute. Panics propagate to the
    /// supervisor loop; session and counter state stays truthful via the
    /// pop-site Drop guard (`slice_popped`).
    fn worker_pass(shared: Arc<EngineShared>) {
        let active = shared.active_workers.load(Ordering::Acquire);
        let desired = shared.desired_workers.load(Ordering::Acquire);
        if active >= desired.max(1) && shared.runway.is_empty() {
            let mut park = shared.park.lock();
            let _ = shared
                .worker_cv
                .wait_for(&mut park, Duration::from_millis(25));
            drop(park);
            return;
        }

        let Some(job) = shared.runway.pop() else {
            let mut park = shared.park.lock();
            let _ = shared
                .worker_cv
                .wait_for(&mut park, Duration::from_millis(25));
            drop(park);
            return;
        };

        // active_workers increments here and decrements via the Drop guard
        // (R3-10b) — a panic can never leak or underflow the counter.
        shared.active_workers.fetch_add(1, Ordering::Relaxed);
        let _active_guard = ActiveGuard(Arc::clone(&shared));

        let Some(slice) = job.session.clone() else {
            // U2: no non-session shape exists — a sessionless job on the
            // runway is a structural bug; treat it as failed and release.
            shared.jobs_failed.fetch_add(1, Ordering::Relaxed);
            eprintln!("DIAG worker: sessionless job on the runway (structural bug)");
            shared.release_job_ids_only(&job);
            return;
        };

        // Pop-site accounting. A None here means the session left the table
        // before this job popped (reaped/aborted): this is a late slice —
        // mark its recorder ids and drop it.
        let mut guard = match shared.slice_popped(slice.session_id) {
            | Some(g) => g,
            | None => {
                for id in slice.allocated.ids() {
                    shared.registry.mark_for_deletion(id);
                }
                // Late pop: the session is gone — its exit already handled
                // the gate; ids only (R11-2).
                shared.release_job_ids_only(&job);
                return;
            },
        };

        // §13.1: a trivial-move session's slice execution is the rename —
        // no merge, no chop; outputs are the relocated inputs.
        if job.job_type == CompactionJobType::TrivialMove {
            let executed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                shared.executor.execute_trivial_move_slice(&job)
            }));
            let result = match executed {
                | Ok(r) => r,
                | Err(_) => {
                    shared.jobs_failed.fetch_add(1, Ordering::Relaxed);
                    eprintln!(
                        "DIAG worker: trivial-move panicked (sid={}); aborting session",
                        slice.session_id
                    );
                    Err(ExecutorError::Cancelled)
                },
            };
            guard.disarm();
            match result {
                | Ok(outputs) => {
                    let (br, bw) = (0u64, 0u64);
                    match shared.complete_slice(slice.session_id, outputs, br, 0, 0, bw) {
                        | SliceOutcome::Pending => {},
                        | SliceOutcome::Commit(outs, install_job, tbr, tl0, tbase, tbw, sid) => {
                            // R9-2 twin for the trivial-move commit arm.
                            let install =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    shared.executor.install_session_outputs(
                                        &install_job,
                                        &outs,
                                        tbr,
                                        tl0,
                                        tbase,
                                        tbw,
                                    )
                                }))
                                .unwrap_or_else(|_| {
                                    eprintln!(
                                        "DIAG worker: trivial-move install panicked (sid={sid})"
                                    );
                                    Err(ExecutorError::Cancelled)
                                });
                            match install {
                                | Ok(()) => {
                                    shared.jobs_completed.fetch_add(1, Ordering::Relaxed);
                                    shared.finish_install(sid, Ok(()));
                                },
                                | Err(e) => {
                                    shared.jobs_failed.fetch_add(1, Ordering::Relaxed);
                                    tracing::error!(error = ?e, "trivial-move install failed");
                                    // R11-5: a partially-renamed move leaves
                                    // live dirs at the DEST path while the
                                    // registry entry still names the (now
                                    // empty) SOURCE — re-point entries whose
                                    // dest exists so a later cleanup deletes
                                    // the right dir.
                                    for (seg, _r) in &outs {
                                        let dest = shared
                                            .base_path
                                            .join(format!("L{}", install_job.output.level))
                                            .join("segments")
                                            .join(seg.id().to_string());
                                        if dest.exists() {
                                            shared.registry.register(Arc::clone(seg), dest);
                                        }
                                    }
                                    shared.finish_install(sid, Err(()));
                                },
                            }
                        },
                        | SliceOutcome::Orphaned => {
                            // R9-13: a late trivial-move completion marks
                            // NOTHING — its outputs are the relocated INPUT
                            // segments, still version-referenced at their
                            // source paths (marking + deleting would destroy
                            // live data). Abandoned dest dirs are
                            // unreferenced shadows the next open's sweep
                            // quarantines (§13.1's recovery story).
                            shared.release_job(&job);
                        },
                    }
                },
                | Err(e) => {
                    shared.jobs_failed.fetch_add(1, Ordering::Relaxed);
                    tracing::error!(job_id = job.id, error = ?e, "trivial move failed");
                    shared.fail_slice(slice.session_id, &slice.allocated, job.output.level);
                    shared.release_job_ids_only(&job);
                },
            }
            return;
        }

        let l1 = job
            .next_level_input
            .as_ref()
            .map(|n| n.segments.clone())
            .unwrap_or_default();
        // Panic containment at the slice boundary (§13): every panic routes
        // through the slice-Err path — abort session, marks from the
        // recorder, release — instead of waiting for the reaper.
        // R10-5: the source side is the INPUT level's segments (L0 for an
        // L0 session, Ln for a level merge); the base side is the attached
        // target-level overlap.
        let executed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            shared.executor.execute_slice(
                &job.input.segments,
                job.input.level,
                &l1,
                job.next_level_input
                    .as_ref()
                    .map(|n| n.level)
                    .unwrap_or(job.output.level),
                job.output.level,
                slice.start.as_ref(),
                slice.end.as_ref(),
                slice.is_last,
                slice.output_segment_id,
                job.output.target_segment_size,
                &slice.allocated,
                &slice.cancel,
            )
        }));
        let result = match executed {
            | Ok(r) => r,
            | Err(_) => {
                shared.jobs_failed.fetch_add(1, Ordering::Relaxed);
                eprintln!(
                    "DIAG worker: slice panicked (sid={}); aborting session",
                    slice.session_id
                );
                Err(ExecutorError::Cancelled)
            },
        };

        match result {
            | Ok(slice_out) => {
                guard.disarm();
                // Capture the output ids + sizes before the move into
                // complete_slice: the Orphaned path marks and books exactly
                // these.
                let output_ids: Vec<u64> = slice_out.outputs.iter().map(|(s, _)| s.id()).collect();
                let output_bytes: u64 = slice_out
                    .outputs
                    .iter()
                    .map(|(s, _)| s.size_in_bytes())
                    .sum();
                let output_ids_for_delete: Vec<u64> = output_ids.clone();
                match shared.complete_slice(
                    slice.session_id,
                    slice_out.outputs,
                    slice_out.bytes_read,
                    slice_out.bytes_read_source,
                    slice_out.bytes_read_base,
                    slice_out.bytes_written,
                ) {
                    | SliceOutcome::Pending => {},
                    | SliceOutcome::Commit(outputs, install_job, tbr, tl0, tbase, tbw, sid) => {
                        // R9-2: a panic inside the installer is contained
                        // HERE — mapped to Err so the abort path always runs
                        // and the Committing session never strands.
                        let install =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                shared.executor.install_session_outputs(
                                    &install_job,
                                    &outputs,
                                    tbr,
                                    tl0,
                                    tbase,
                                    tbw,
                                )
                            }))
                            .unwrap_or_else(|_| {
                                eprintln!(
                                    "DIAG worker: install panicked (sid={sid}); aborting session"
                                );
                                Err(ExecutorError::Cancelled)
                            });
                        match install {
                            | Ok(()) => {
                                shared.jobs_completed.fetch_add(1, Ordering::Relaxed);
                                // R1-15: exactly ONE register per output —
                                // the install funnel's (trivial-move
                                // relocation included); the historical
                                // worker-side loop double-registered.
                                // Install Ok: the session leaves the table
                                // and its inputs release (R3-1: both
                                // outcomes find their session).
                                shared.finish_install(sid, Ok(()));
                            },
                            | Err(e) => {
                                shared.jobs_failed.fetch_add(1, Ordering::Relaxed);
                                tracing::error!(error = ?e, "session install failed");
                                // bench-visible twin (no tracing subscriber
                                // in bench binaries)
                                eprintln!("DIAG install failed (sid={sid}): {e:?}");
                                // Install Err → Aborting: mark recorders ∪
                                // outputs, remove, release.
                                shared.finish_install(sid, Err(()));
                            },
                        }
                    },
                    | SliceOutcome::Orphaned => {
                        // Late completion against an aborted/reaped session:
                        // mark this slice's own outputs + rolls (D1 fix)
                        // and release the job's inputs (idempotent). R10-2:
                        // the recorder's payload IS these outputs (the slice
                        // returned Ok — every roll closed) — book the OUTPUT
                        // sizes once and retire the recorder; the abort's
                        // snapshot may already have retired it.
                        for id in output_ids {
                            shared.registry.mark_for_deletion(id);
                        }
                        for id in slice.allocated.ids() {
                            shared.registry.mark_for_deletion(id);
                        }
                        if !slice.allocated.is_retired() {
                            crate::stats::record_shadow(
                                crate::stats::ShadowProducer::Session,
                                output_bytes,
                            );
                            slice.allocated.retire();
                        }
                        shared.delete_shadow_dirs(job.output.level, &output_ids_for_delete);
                        shared.release_job_ids_only(&job);
                    },
                }
            },
            | Err(e) => {
                // Slice Err (or panic mapped above): marks from the slice's
                // own recorder (own rolls included — R1-7), abort the
                // session if present, release this job's inputs (idempotent;
                // covers the late-Err twin R5-3c).
                guard.disarm();
                shared.jobs_failed.fetch_add(1, Ordering::Relaxed);
                tracing::error!(job_id = job.id, error = ?e, "slice failed; aborting session");
                eprintln!("DIAG slice failed (job={}): {e:?}", job.id);
                shared.fail_slice(slice.session_id, &slice.allocated, job.output.level);
                // Idempotent ids-only release: covers the late-Err twin
                // whose session is gone; the gate was the SESSION's to
                // release (R11-2).
                shared.release_job_ids_only(&job);
            },
        }
    }
}

/// RAII decrement for `active_workers` (R3-10b).
struct ActiveGuard(Arc<EngineShared>);

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.0.active_workers.fetch_sub(1, Ordering::Relaxed);
        self.0.worker_cv.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::*;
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
            let key = KeyBytes::new(
                DEFAULT_NS,
                Bytes::copy_from_slice(k.as_bytes()),
                1000 + i as u128,
            );
            let val = ValueBytes::new(DEFAULT_NS, Bytes::copy_from_slice(k.as_bytes()));
            let _ = mem.put(key, val);
        }
        let path = dir.join(format!("segtest-{id}"));
        let (seg, _lo, _hi) = crate::compact::flush_memtable(mem, path, id).expect("flush fixture");
        seg
    }

    fn test_engine() -> (CompactionEngine, tempfile::TempDir) {
        let dir = tempfile::TempDir::new().unwrap();
        let vm = Arc::new(VersionManager::new(7));
        let registry = Arc::new(crate::compaction::registry::SegmentRegistry::new(
            dir.path().to_path_buf(),
        ));
        let executor = Arc::new(CompactionExecutor::new(
            Arc::clone(&vm),
            dir.path().to_path_buf(),
            None,
            Arc::clone(&registry),
        ));
        let engine = CompactionEngine::new(executor, vm, registry, dir.path().to_path_buf());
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

        let handles = engine.open_session(2, vec![900, 901], dummy_job());
        let sid = handles.session_id;
        let r1 = crate::levels::KeyRange::new(b"a".to_vec(), b"m".to_vec(), 100);
        assert!(matches!(
            engine.complete_slice(sid, vec![(Arc::clone(&seg_a), r1)], 10, 10, 0, 5),
            SliceOutcome::Pending
        ));
        let r2 = crate::levels::KeyRange::new(b"m".to_vec(), b"z".to_vec(), 101);
        match engine.complete_slice(sid, vec![(seg_b, r2)], 8, 8, 0, 4) {
            | SliceOutcome::Commit(outputs, install_job, br, _, _, bw, commit_sid) => {
                assert_eq!(outputs.len(), 2);
                assert_eq!(br, 18);
                assert_eq!(bw, 9);
                assert_eq!(commit_sid, sid);
                assert_eq!(install_job.input.segments.len(), 0);
                // the session stays in the table at Committing until the
                // install outcome is reported (R3-1)
                assert!(engine.has_live_sessions());
                assert!(engine.finish_install(sid, Ok(())));
                assert!(!engine.has_live_sessions());
            },
            | other => panic!("expected Commit, got {other:?}"),
        }
        let _ = dir;
    }

    #[test]
    fn abort_releases_inputs() {
        let (engine, _dir) = test_engine();
        let handles = engine.open_session(3, vec![30, 31], dummy_job());
        let sid = handles.session_id;
        assert!(engine.abort_session(sid).is_some());
        assert!(engine.try_acquire(&[30, 31], false).unwrap_or(false));
        assert!(matches!(
            engine.complete_slice(sid, vec![(dummy_segment(), dummy_range())], 0, 0, 0, 0),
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
            let key = KeyBytes::new(
                DEFAULT_NS,
                Bytes::copy_from_slice(k.as_bytes()),
                100 + i as u128,
            );
            let val = ValueBytes::new(DEFAULT_NS, Bytes::copy_from_slice(k.as_bytes()));
            let _ = mem.put(key, val);
        }
        let (seg, _lo, _hi) = crate::compact::flush_memtable(mem, dir.join(format!("wt-{id}")), id)
            .expect("flush fixture");
        seg
    }

    /// End-to-end: a real L0→L1 merge flows through the engine worker as a
    /// ONE-SLICE session (U2 — the plain job shape is deleted): dequeue →
    /// execute_slice (chopped output) → install, with graceful shutdown.
    #[test]
    fn engine_executes_real_level_compaction() {
        let dir = tempfile::TempDir::new().unwrap();
        let vm = Arc::new(VersionManager::new(7));
        let registry = Arc::new(crate::compaction::registry::SegmentRegistry::new(
            dir.path().to_path_buf(),
        ));
        let executor = Arc::new(CompactionExecutor::new(
            Arc::clone(&vm),
            dir.path().to_path_buf(),
            None,
            Arc::clone(&registry),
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
        let install_job = CompactionJob::new(
            1,
            CompactionJobType::L0Compaction,
            input,
            None,
            CompactionOutput::new(1, 64 * 1024 * 1024),
            vec![10],
        );

        // register the inputs in the version — the install-funnel validity
        // check requires live inputs (real admissions guarantee it)
        vm.update(|version| {
            version.add_to_l0(
                Arc::clone(&seg_a),
                crate::levels::KeyRange::new(b"apple".to_vec(), b"banana".to_vec(), seg_a.id()),
            );
            version.add_to_l0(
                Arc::clone(&seg_b),
                crate::levels::KeyRange::new(b"cherry".to_vec(), b"date".to_vec(), seg_b.id()),
            );
        });

        // open a one-slice session spanning the hull and push the slice
        let handles = engine.open_session(1, vec![seg_a.id(), seg_b.id()], install_job);
        let mut slice_job = CompactionJob::new(
            100,
            CompactionJobType::L0Compaction,
            CompactionInput::with_key_range(
                0,
                vec![Arc::clone(&seg_a), Arc::clone(&seg_b)],
                &[
                    crate::levels::KeyRange::new(b"apple".to_vec(), b"banana".to_vec(), 1),
                    crate::levels::KeyRange::new(b"cherry".to_vec(), b"date".to_vec(), 2),
                ],
            ),
            None,
            CompactionOutput::new(1, 64 * 1024 * 1024),
            vec![10],
        );
        slice_job.session = Some(crate::compaction::job::SessionSlice {
            session_id: handles.session_id,
            output_segment_id: 10,
            start: Bytes::copy_from_slice(b"apple"),
            end: Bytes::copy_from_slice(b"date"),
            is_last: true,
            allocated: handles.recorders[0].clone(),
            cancel: Arc::clone(&handles.cancel),
        });
        engine.push(slice_job).expect("push");

        // wait for the worker to complete the session install
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while engine.jobs_completed() == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(engine.jobs_completed(), 1, "worker executed the session");
        assert!(
            !engine.has_live_sessions(),
            "session table empty after commit"
        );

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

    fn flush_seg(dir: &std::path::Path, id: u64, keys: &[&str]) -> Arc<crate::segment::Segment> {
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
        let (seg, _lo, _hi) = crate::compact::flush_memtable(mem, dir.join(format!("sw-{id}")), id)
            .expect("flush fixture");
        seg
    }

    fn test_engine(dir: &std::path::Path) -> CompactionEngine {
        let vm = Arc::new(VersionManager::new(7));
        let registry = Arc::new(crate::compaction::registry::SegmentRegistry::new(
            dir.to_path_buf(),
        ));
        let executor = Arc::new(CompactionExecutor::new(
            Arc::clone(&vm),
            dir.to_path_buf(),
            None,
            Arc::clone(&registry),
        ));
        CompactionEngine::new(executor, vm, registry, dir.to_path_buf())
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

        let input_ids: Vec<u64> = [seg_l0a.id(), seg_l0b.id(), seg_l1a.id(), seg_l1b.id()]
            .into_iter()
            .collect();
        let broad = |id: u64| crate::levels::KeyRange::new(vec![], vec![0xff; 8], id);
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
        // register the inputs in the version (the validity check at install
        // requires it — real sessions' inputs are always live)
        engine.shared.version_manager.update(|version| {
            version.add_to_l0(
                Arc::clone(&seg_l0a),
                crate::levels::KeyRange::new(vec![], vec![0xff; 8], seg_l0a.id()),
            );
            version.add_to_l0(
                Arc::clone(&seg_l0b),
                crate::levels::KeyRange::new(vec![], vec![0xff; 8], seg_l0b.id()),
            );
            // strictly disjoint L1 ranges — leveled levels hold disjoint
            // segments (KeyRange::overlaps is inclusive at both ends)
            let l1_idx = 1usize;
            version.levels[l1_idx].add_segment(
                Arc::clone(&seg_l1a),
                crate::levels::KeyRange::new(vec![], vec![b'l'; 1], seg_l1a.id()),
            );
            version.levels[l1_idx].add_segment(
                Arc::clone(&seg_l1b),
                crate::levels::KeyRange::new(vec![b'm'; 1], vec![0xff; 8], seg_l1b.id()),
            );
        });
        let sid = engine.open_session(2, input_ids, install_job);
        let session_id = sid.session_id;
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
            let broad = |id: u64| crate::levels::KeyRange::new(vec![], vec![0xff; 8], id);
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
                session_id,
                output_segment_id: out_id,
                start: Bytes::copy_from_slice(&start),
                end: Bytes::copy_from_slice(&end),
                is_last: true,
                allocated: sid.recorders.get(i).cloned().unwrap_or_default(),
                cancel: Arc::clone(&sid.cancel),
            });
            engine.push(slice_job).expect("push");
        }

        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while engine.jobs_completed() < 1 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            engine.jobs_completed() >= 1,
            "session install must complete"
        );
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
        engine.abort_session(sid.session_id);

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
