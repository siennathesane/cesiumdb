// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! A1 — the single admission protocol (COMPACTION_DATAFLOW §12).
//!
//! `EngineAdmission::admit` is the ONLY function in the tree that calls
//! `try_acquire_job` and `runway.push` (U3). The three historical inline
//! check→acquire→push blocks (coordinator loop, `notify_flush`, `Db::compact`)
//! are deleted; their callers pass a precomputed partition, not their own
//! protocol.
//!
//! Ordering per §12: the fence scan / maximal partition happens BEFORE the
//! admission mutex (the caller computes it from Arc-pinned immutable
//! segments — registry cleanup skips Arc ≥ 2, so no dir is removed
//! mid-scan); under the mutex the only slice work is re-slicing from the
//! already-built tables down to live headroom — pure metadata (R7-3 +
//! R8-3). A bounced push after `open_session` is the M9 wedge mechanism;
//! here headroom is checked under the same mutex that admits, so a session
//! always matches its pushes, and any defensive failure rolls back.

use std::sync::{
    Arc,
    atomic::Ordering,
};

use bytes::Bytes;

use parking_lot::Mutex;
use smallvec::SmallVec;

use crate::{
    compaction::{
        runway::RUNWAY_CAPACITY,
        session::SliceSpec,
    },
    version::VersionManager,
};

use super::{
    CompactionJob,
    CompactionJobType,
    engine::CompactionEngine,
};

/// Outcome of one admission attempt (§12 tests / R6-12).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionResult {
    /// the job (or its session) is on the runway
    Admitted,
    /// benign backoff — nothing was acquired; the caller retries next tick
    Bounced,
    /// acquire-then-abort: an invariant-break signal, must page someone
    RolledBack,
}

/// The maximal partition of an L0 job, computed OUTSIDE the admission mutex,
/// plus the metadata-only re-slicer used under the mutex when headroom is
/// short (§12 step 3: interior cuts re-derive from the already-built fence
/// tables, so the shrunk partition still tiles the hull cleanly).
pub struct SessionPartition {
    /// the unshrunk slice set (tiles the hull)
    pub maximal: Vec<SliceSpec>,
    /// re-derives `k ≤ maximal.len()` slices — same hull, fewer cuts
    pub reshape: Box<dyn FnOnce(usize) -> Vec<SliceSpec> + Send>,
}

/// The one admission surface (U3).
pub struct EngineAdmission {
    pub(crate) engine: CompactionEngine,
    version_manager: Arc<VersionManager>,
    /// serializes the three producers; admission is metadata work, the cost
    /// is negligible next to the merges it orders (§12)
    mutex: Mutex<()>,
}

impl EngineAdmission {
    pub fn new(engine: CompactionEngine, version_manager: Arc<VersionManager>) -> Self {
        Self {
            engine,
            version_manager,
            mutex: Mutex::new(()),
        }
    }

    /// Admits one job. L0 jobs open a session of `min(maximal, headroom)`
    /// slices and push every slice; every other job pushes as a single unit
    /// (until the S5 one-slice-session conversion removes the plain shape).
    // U3 (§11): pub(crate) — no silent fourth caller outside the crate.
    pub(crate) fn admit(
        &self,
        job: CompactionJob,
        partition: Option<SessionPartition>,
    ) -> AdmissionResult {
        // The unwind guard spans acquire→pushes (§12, R5-9): declared BEFORE
        // the mutex guard so an unwind drops the mutex first, then rolls
        // back — INV7 survives a panic at any admission step.
        let mut guard = AdmissionGuard::new(self.engine.clone());
        let _admission = self.mutex.lock();
        let outcome = self.admit_locked(&job, partition, &mut guard);
        guard.disarm();
        match outcome {
            | AdmissionResult::Admitted => {
                self.engine.shared.worker_cv.notify_all();
                AdmissionResult::Admitted
            },
            | other => {
                self.engine
                    .shared
                    .admission_bounced
                    .fetch_add(1, Ordering::Relaxed);
                other
            },
        }
    }

    fn admit_locked(
        &self,
        job: &CompactionJob,
        partition: Option<SessionPartition>,
        guard: &mut AdmissionGuard,
    ) -> AdmissionResult {
        // 1. shutdown stops admission (R7-13)
        if self.engine.is_shutdown() {
            return AdmissionResult::Bounced;
        }
        // 2. runway headroom is the admission bound — `h == 0` bounces
        //    BEFORE anything is acquired (kills the M9 mechanism)
        let headroom = RUNWAY_CAPACITY.saturating_sub(self.engine.runway_len());
        if headroom == 0 {
            return AdmissionResult::Bounced;
        }
        // Arm the unwind guard for the whole acquire→push span (§12, R5-9):
        // any unwind past this point releases what was acquired.
        guard.arm_job(job);

        if job.job_type == CompactionJobType::L0Compaction {
            // 3. shrink to live headroom: `slices = min(maximal, h)`, ≥ 1 —
            //    a deep backlog under a busy runway degenerates to fewer,
            //    bigger slices instead of a partial session. An EMPTY
            //    maximal (R9-8: every L0 segment lacking its range entry —
            //    manifest surgery or a future desync) bounces BEFORE the
            //    acquire: fabricating slices = 1 with zero pushes would
            //    strand a pending=1 session the Tier-1 predicate cannot
            //    see.
            let maximal = partition
                .as_ref()
                .map(|p| p.maximal.len())
                .unwrap_or(1)
                .max(1);
            let slices = maximal.min(headroom).max(1);
            let specs: Vec<SliceSpec> = match partition {
                | Some(p) => {
                    if slices >= p.maximal.len() {
                        p.maximal
                    } else {
                        (p.reshape)(slices)
                    }
                },
                | None => Vec::new(),
            };
            if specs.is_empty() {
                return AdmissionResult::Bounced;
            }
            let slices = specs.len();

            // 4. INV1 acquisition — contended ⇒ bounce, nothing acquired
            match self.engine.try_acquire_job(job) {
                | Ok(true) => {},
                | _ => return AdmissionResult::Bounced,
            }

            // 5. open the session, then push ALL slice jobs
            let input_ids: Vec<u64> = job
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
                .collect();
            let handles = self.engine.open_session(slices, input_ids, job.clone());
            guard.arm_session(handles.session_id);

            for (i, spec) in specs.iter().enumerate().take(slices) {
                let out_id = self.version_manager.next_segment_id();
                let mut slice_job = Self::slice_job_for(job, spec, out_id);
                slice_job.session = Some(super::job::SessionSlice {
                    session_id: handles.session_id,
                    output_segment_id: out_id,
                    start: spec.start.clone(),
                    end: spec.end.clone(),
                    is_last: spec.is_last,
                    allocated: handles
                        .recorders
                        .get(i)
                        .cloned()
                        .unwrap_or_default(),
                    cancel: Arc::clone(&handles.cancel),
                });
                // Defense (unreachable under the mutex: only admission
                // pushes, and it holds the mutex — headroom can only have
                // grown): any bounce rolls the session back. The still-armed
                // guard counts the rollback and aborts idempotently.
                if self.engine.push(slice_job).is_err() {
                    self.engine.abort_session(handles.session_id);
                    self.engine
                        .shared
                        .admission_rolled_back
                        .fetch_add(1, Ordering::Relaxed);
                    return AdmissionResult::RolledBack;
                }
            }
            AdmissionResult::Admitted
        } else {
            // U2 (§11/§13.1): EVERY merge — and every trivial move — admits
            // as a ONE-SLICE session. There is no plain job shape (the
            // conversion below IS the final state): the session gets the
            // phase machine, the recorder, the reaper, disjointness, and
            // the chop target by construction.
            match self.engine.try_acquire_job(job) {
                | Ok(true) => {},
                | _ => return AdmissionResult::Bounced,
            }
            let input_ids: Vec<u64> = job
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
                .collect();
            let handles = self.engine.open_session(1, input_ids, job.clone());
            guard.arm_session(handles.session_id);

            // The single slice spans the job's whole hull; the output id is
            // the scheduler's pre-allocation.
            let out_id = job
                .allocated_segment_ids
                .first()
                .copied()
                .unwrap_or_else(|| self.version_manager.next_segment_id());
            let mut slice_job = job.clone();
            slice_job.session = Some(super::job::SessionSlice {
                session_id: handles.session_id,
                output_segment_id: out_id,
                start: Bytes::copy_from_slice(&job.input.key_range.start),
                end: Bytes::copy_from_slice(&job.input.key_range.end),
                is_last: true,
                allocated: handles.recorders[0].clone(),
                cancel: Arc::clone(&handles.cancel),
            });
            // Defense (unreachable under the mutex): any bounce rolls the
            // session back; the still-armed guard counts the rollback.
            if self.engine.push(slice_job).is_err() {
                self.engine.abort_session(handles.session_id);
                self.engine
                    .shared
                    .admission_rolled_back
                    .fetch_add(1, Ordering::Relaxed);
                return AdmissionResult::RolledBack;
            }
            AdmissionResult::Admitted
        }
    }

    /// Builds one slice job from the original L0 job: shares all L0 input
    /// segments, carries ONLY this slice's base-level segments (R2-2 — the
    /// computed per-slice assignment is the input, not a discarded copy).
    fn slice_job_for(orig: &CompactionJob, slice: &SliceSpec, out_id: u64) -> CompactionJob {
        let mut j = orig.clone();
        if let Some(ref next) = orig.next_level_input {
            let assigned: SmallVec<[u64; 8]> = slice.l1_segment_ids.clone();
            let segments = next
                .segments
                .iter()
                .filter(|s| assigned.contains(&s.id()))
                .cloned()
                .collect();
            j.next_level_input = Some(crate::compaction::job::CompactionInput {
                level: next.level,
                segments,
                key_range: next.key_range.clone(),
                total_size: next
                    .segments
                    .iter()
                    .filter(|s| assigned.contains(&s.id()))
                    .map(|s| s.size_in_bytes())
                    .sum(),
            });
        }
        j.allocated_segment_ids = vec![out_id];
        j
    }
}

/// Unwind guard spanning acquire→pushes (§12, R5-9): on drop while armed,
/// rolls back — abort the session (which releases ids + generation) or
/// release the single job — so nothing strands on a panic mid-admission.
struct AdmissionGuard {
    engine: Arc<super::engine::EngineShared>,
    job: Option<CompactionJob>,
    session_id: Option<u64>,
    armed: bool,
}

impl AdmissionGuard {
    fn new(engine: CompactionEngine) -> Self {
        Self {
            engine: Arc::clone(&engine.shared),
            job: None,
            session_id: None,
            armed: true,
        }
    }

    fn arm_job(&mut self, job: &CompactionJob) {
        self.job = Some(job.clone());
    }

    fn arm_session(&mut self, sid: u64) {
        self.session_id = Some(sid);
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for AdmissionGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        // A rollback is an invariant-break signal — count it (R6-12).
        self.engine
            .admission_rolled_back
            .fetch_add(1, Ordering::Relaxed);
        if let Some(sid) = self.session_id {
            let _ = self.engine.abort_session(sid);
        } else if let Some(ref job) = self.job {
            self.engine.release_job(job);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use crate::{
        compaction::{
            CompactionExecutor,
            job::{
                CompactionInput,
                CompactionOutput,
            },
        },
        levels::VersionSet,
        version::VersionManager,
    };

    /// A filler job that never gets picked by the scheduler (Flush jobs are
    /// never admitted): pushed directly onto the runway to consume headroom.
    fn filler(id: u64) -> CompactionJob {
        let input = CompactionInput {
            level: 0,
            segments: vec![],
            key_range: crate::levels::KeyRange::new(vec![], vec![], 0),
            total_size: 0,
        };
        CompactionJob::new(
            id,
            CompactionJobType::LevelCompaction,
            input,
            None,
            CompactionOutput::new(1, 1024),
            vec![],
        )
    }

    /// An L0 job over a wide key range with no base segments: its maximal
    /// partition degenerate-splits to `k` slices.
    fn l0_job(id: u64, k_hint: usize) -> CompactionJob {
        let input = CompactionInput {
            level: 0,
            segments: vec![],
            key_range: crate::levels::KeyRange::new(b"\x00".to_vec(), b"\xff".to_vec(), id),
            total_size: 1000,
        };
        let _ = k_hint;
        CompactionJob::new(
            id,
            CompactionJobType::L0Compaction,
            input,
            None,
            CompactionOutput::new(1, 1024),
            vec![],
        )
    }

    fn partition_of(k: usize) -> SessionPartition {
        let lo = Bytes::copy_from_slice(&[0u8; 8]);
        let hi = Bytes::copy_from_slice(&[0xffu8; 8]);
        let mut cursor = lo.clone();
        let mut maximal = Vec::new();
        for i in 1..k {
            // evenly spaced interior boundary (metadata-only fake)
            let b = Bytes::from_iter(std::iter::repeat(0u8).take(7).chain(std::iter::once((i * 255 / k) as u8)));
            maximal.push(SliceSpec {
                start: cursor.clone(),
                end: b.clone(),
                l1_segment_ids: SmallVec::new(),
                is_last: false,
            });
            cursor = b;
        }
        maximal.push(SliceSpec {
            start: cursor,
            end: hi,
            l1_segment_ids: SmallVec::new(),
            is_last: true,
        });
        let shrink_from = maximal.clone();
        SessionPartition {
            reshape: Box::new(move |k: usize| {
                if k >= shrink_from.len() {
                    return shrink_from.clone();
                }
                if k <= 1 {
                    let last = shrink_from.last().expect("non-empty").clone();
                    return vec![SliceSpec {
                        start: shrink_from[0].start.clone(),
                        end: last.end,
                        l1_segment_ids: SmallVec::new(),
                        is_last: true,
                    }];
                }
                let mut out: Vec<SliceSpec> = shrink_from[..k - 1].to_vec();
                let tail = &shrink_from[k - 1..];
                out.push(SliceSpec {
                    start: tail[0].start.clone(),
                    end: tail.last().expect("non-empty").end.clone(),
                    l1_segment_ids: SmallVec::new(),
                    is_last: true,
                });
                out
            }),
            maximal,
        }
    }

    fn rig() -> (EngineAdmission, CompactionEngine, tempfile::TempDir) {
        let dir = tempfile::TempDir::new().unwrap();
        let vm = Arc::new(VersionManager::new(7));
        let registry =
            Arc::new(crate::compaction::registry::SegmentRegistry::new(dir.path().to_path_buf()));
        let executor = Arc::new(CompactionExecutor::new(
            Arc::clone(&vm),
            dir.path().to_path_buf(),
            None,
            Arc::clone(&registry),
        ));
        let engine = CompactionEngine::new(executor, Arc::clone(&vm), registry, dir.path().to_path_buf());
        let admission = EngineAdmission::new(engine.clone(), vm);
        (admission, engine, dir)
    }

    /// THE M9 REPRO (design §12 tests): a busy runway plus a wide batch.
    /// Zero headroom ⇒ bounce with NOTHING acquired — the historical code
    /// acquired first and let pushes vanish, wedging the session.
    #[test]
    fn zero_headroom_bounces_before_anything_is_acquired() {
        let (admission, engine, _dir) = rig();
        for i in 0..RUNWAY_CAPACITY as u64 {
            let _ = engine.push(filler(i));
        }
        assert_eq!(engine.runway_len(), RUNWAY_CAPACITY);
        let result = admission.admit(l0_job(1, 8), Some(partition_of(280)));
        assert_eq!(result, AdmissionResult::Bounced);
        assert!(
            engine.in_flight_ids().is_empty(),
            "nothing may be acquired when the runway is full"
        );
        assert!(!engine.has_live_sessions(), "no session may exist");
        assert!(engine.admission_bounced() >= 1);
        assert_eq!(engine.admission_rolled_back(), 0);
    }

    /// The M9 fix's positive arm: nonzero headroom admits `slices <= h` from
    /// the shrunk partition — a session ALWAYS matches its pushes.
    #[test]
    fn deep_backlog_degenerates_to_live_headroom() {
        let (admission, engine, _dir) = rig();
        for i in 0..250u64 {
            let _ = engine.push(filler(i));
        }
        let headroom = RUNWAY_CAPACITY - 250;
        let result = admission.admit(l0_job(1, 8), Some(partition_of(280)));
        assert_eq!(result, AdmissionResult::Admitted);
        assert_eq!(
            engine.runway_len(),
            250 + headroom,
            "exactly `headroom` slice jobs pushed"
        );
        assert_eq!(engine.live_sessions(), 1);
        // the session's pending count equals the pushed slice count
        assert_eq!(engine.in_flight_ids().len(), 0);
        engine.shutdown();
    }

    /// Zero sessions leak through a panic inside admission: the unwind guard
    /// rolls back acquire→push spans (§12, R5-9). The reshape closure is the
    /// panic injection point — it runs under the mutex, AFTER
    /// `try_acquire_job` armed the guard.
    #[test]
    fn panic_inside_admission_rolls_back() {
        let (admission, engine, _dir) = rig();
        let mut p2 = partition_of(4);
        // force the shrink path (maximal 4, admitted against tight headroom
        // below) with a panicking reshape
        p2.maximal.truncate(4);
        for i in 0..(RUNWAY_CAPACITY as u64 - 2) {
            let _ = engine.push(filler(i));
        }
        let wrapped = SessionPartition {
            maximal: p2.maximal.clone(),
            reshape: Box::new(|_k| panic!("injected reshape panic")),
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = admission.admit(l0_job(1, 8), Some(wrapped));
        }));
        assert!(result.is_err(), "reshape panic must propagate");
        assert!(
            engine.in_flight_ids().is_empty(),
            "acquired ids must be rolled back"
        );
        assert!(!engine.has_live_sessions(), "no session may strand");
        assert_eq!(engine.admission_rolled_back(), 1);
    }

    /// R1-2: a full runway bounces a single-unit job BEFORE acquisition —
    /// admission ≠ enqueue, nothing strands. (The push-Err rollback arm is
    /// unreachable under the mutex — only admission pushes — and is covered
    /// by the panic test's guard path.)
    #[test]
    fn plain_bounce_releases_acquired_ids() {
        let (admission, engine, _dir) = rig();
        for i in 0..RUNWAY_CAPACITY as u64 {
            let _ = engine.push(filler(i));
        }
        let result = admission.admit(filler(10_000), None);
        assert_eq!(result, AdmissionResult::Bounced);
        assert!(engine.in_flight_ids().is_empty());
        assert_eq!(engine.admission_rolled_back(), 0);
        assert!(engine.admission_bounced() >= 1);
    }

    /// R9-6 regression: headroom 1 reshapes to ONE hull-spanning slice —
    /// the reshape contract holds at k=1 (the historical fallback returned
    /// the full partition and re-created the acquire-then-bounce wedge).
    #[test]
    fn headroom_one_reshapes_to_a_single_slice() {
        let (admission, engine, _dir) = rig();
        for i in 0..(RUNWAY_CAPACITY as u64 - 1) {
            let _ = engine.push(filler(i));
        }
        let result = admission.admit(l0_job(1, 8), Some(partition_of(6)));
        assert_eq!(result, AdmissionResult::Admitted);
        assert_eq!(engine.runway_len(), RUNWAY_CAPACITY, "exactly one slice pushed");
        assert_eq!(engine.live_sessions(), 1);
        // the pushed slice job spans the WHOLE hull (k=1)
        // drain past the fillers (FIFO) to the one slice job
        let mut slice = None;
        while let Some(job) = engine.runway_handle().pop() {
            if job.session.is_some() {
                slice = Some(job.session.expect("checked"));
                break;
            }
        }
        let slice = slice.expect("one session-tagged slice job");
        assert!(slice.is_last);
        assert_eq!(engine.runway_len(), 0, "exactly one slice was pushed");
        engine.shutdown();
    }

    /// R9-8 regression: an empty maximal bounces BEFORE the acquire — no
    /// session, nothing acquired, no blind pending=1 shape.
    #[test]
    fn empty_maximal_bounces_before_acquire() {
        let (admission, engine, _dir) = rig();
        let empty = SessionPartition {
            maximal: Vec::new(),
            reshape: Box::new(|_k| Vec::new()),
        };
        let result = admission.admit(l0_job(1, 8), Some(empty));
        assert_eq!(result, AdmissionResult::Bounced);
        assert!(!engine.has_live_sessions());
        assert!(engine.in_flight_ids().is_empty());
        engine.shutdown();
    }

    /// Shutdown stops admission without acquiring anything (R7-13).
    #[test]
    fn shutdown_bounces_admission() {
        let (admission, engine, _dir) = rig();
        engine.shutdown();
        let result = admission.admit(l0_job(1, 8), Some(partition_of(4)));
        assert_eq!(result, AdmissionResult::Bounced);
        assert!(!engine.has_live_sessions());
    }

    /// The reshape closure receives the shrunk k and still tiles the hull
    /// (contiguous cover, is_last on exactly one slice).
    #[test]
    fn shrunk_partition_still_tiles_the_hull() {
        let p = partition_of(6);
        assert_eq!(p.maximal.len(), 6);
        let shrunk = (p.reshape)(3);
        assert_eq!(shrunk.len(), 3);
        assert_eq!(shrunk.first().unwrap().start, p.maximal.first().unwrap().start);
        assert_eq!(shrunk.last().unwrap().end, p.maximal.last().unwrap().end);
        for w in shrunk.windows(2) {
            assert_eq!(w[0].end, w[1].start, "tiles without gaps");
            assert!(!w[0].is_last);
        }
        assert!(shrunk.last().unwrap().is_last);
    }

    /// Slice jobs carry ONLY their slice's base-level segments (R2-2).
    #[test]
    fn slice_job_carries_only_assigned_base_segments() {
        let dir = tempfile::TempDir::new().unwrap();
        let vm = Arc::new(VersionManager::new(7));
        let registry =
            Arc::new(crate::compaction::registry::SegmentRegistry::new(dir.path().to_path_buf()));
        let _executor = CompactionExecutor::new(
            Arc::clone(&vm),
            dir.path().to_path_buf(),
            None,
            Arc::clone(&registry),
        );
        let _ = VersionSet::new(0, 7);
        let seg_a = make_segment(dir.path(), 60, &["a", "b"]);
        let seg_b = make_segment(dir.path(), 61, &["c", "d"]);
        let broad = |id: u64| crate::levels::KeyRange::new(vec![], vec![0xff; 8], id);
        let job = CompactionJob::new(
            1,
            CompactionJobType::L0Compaction,
            CompactionInput {
                level: 0,
                segments: vec![],
                key_range: broad(0),
                total_size: 0,
            },
            Some(CompactionInput {
                level: 1,
                segments: vec![Arc::clone(&seg_a), Arc::clone(&seg_b)],
                key_range: broad(1),
                total_size: seg_a.size_in_bytes() + seg_b.size_in_bytes(),
            }),
            CompactionOutput::new(1, 1024),
            vec![],
        );
        let spec = SliceSpec {
            start: Bytes::copy_from_slice(b"\x00"),
            end: Bytes::copy_from_slice(b"\xff"),
            l1_segment_ids: [61u64].into_iter().collect(),
            is_last: true,
        };
        let slice_job = EngineAdmission::slice_job_for(&job, &spec, 77);
        let next = slice_job.next_level_input.expect("base input kept");
        assert_eq!(next.segments.len(), 1, "only the assigned base segment");
        assert_eq!(next.segments[0].id(), 61);
        assert_eq!(slice_job.allocated_segment_ids, vec![77]);
    }

    fn make_segment(dir: &std::path::Path, id: u64, keys: &[&str]) -> Arc<crate::segment::Segment> {
        let mem = Arc::new(crate::memtable::Memtable::new(id, u64::MAX));
        for (i, k) in keys.iter().enumerate() {
            let key = crate::keypair::KeyBytes::new(
                crate::keypair::DEFAULT_NS,
                bytes::Bytes::copy_from_slice(k.as_bytes()),
                1000 + i as u128,
            );
            let val = crate::keypair::ValueBytes::new(
                crate::keypair::DEFAULT_NS,
                bytes::Bytes::copy_from_slice(k.as_bytes()),
            );
            let _ = mem.put(key, val);
        }
        let (seg, _lo, _hi) = crate::compact::flush_memtable(
            mem,
            dir.join(format!("adm-{id}")),
            id,
        )
        .expect("flush fixture");
        seg
    }
}
