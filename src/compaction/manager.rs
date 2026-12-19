//! Compaction manager - orchestrates all compaction operations
//!
//! This is the main entry point for the compaction system, coordinating
//! scheduling, execution, and background threads.

use std::{
    collections::HashSet,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{
            AtomicBool,
            AtomicU64,
            Ordering,
        },
    },
    thread,
    time::Duration,
};

use parking_lot::Mutex;

use crate::{
    compaction::{
        CompactionEngine,
        CompactionExecutor,
        CompactionJob,
        CompactionJobType,
        CompactionScheduler,
        SchedulerConfig,
        SegmentRegistry,
        admission::{
            AdmissionResult,
            EngineAdmission,
        },
        runway::RUNWAY_CAPACITY,
    },
    levels::KeyRange,
    manifest_writer::ManifestWriter,
    version::VersionManager,
};

/// Main compaction manager
///
/// Coordinates all compaction activities including:
/// - Background compaction thread
/// - Adaptive scheduling and execution
/// - Manual compaction requests
pub struct CompactionManager {
    /// Scheduler for picking compaction jobs
    scheduler: Arc<CompactionScheduler>,

    /// Unified compaction engine: pool + INV1 acquisition + generation gate
    engine: CompactionEngine,

    /// Compaction runway (engine-owned)
    runway: Arc<crate::compaction::runway::Runway>,

    /// Version manager
    version_manager: Arc<VersionManager>,

    /// Segment registry for reference tracking
    registry: Arc<SegmentRegistry>,

    /// Background thread handle (interior-mutable: `start` takes &self so
    /// the manager is shared as Arc<CompactionManager> — the historical
    /// Mutex<CompactionManager> held fence walks and admission rounds
    /// across every writer's should_stall/notify path, R11-3)
    bg_thread: std::sync::Mutex<Option<thread::JoinHandle<()>>>,

    /// Shutdown signal
    shutdown: Arc<AtomicBool>,


    /// Graded writer-slowdown level (µs delay per op), published by the
    /// coordinator from L0 backlog (design M3/§4)
    slowdown_us: Arc<AtomicU64>,

    /// The one admission surface (U3): every producer admits through it
    admission: Arc<EngineAdmission>,
}

impl CompactionManager {
    /// Creates a new compaction manager
    pub fn new(
        base_path: PathBuf,
        version_manager: Arc<VersionManager>,
        manifest: Option<Arc<Mutex<ManifestWriter>>>,
    ) -> Self {
        let registry = Arc::new(SegmentRegistry::new(base_path.clone()));
        Self::new_with_registry(base_path, version_manager, manifest, registry)
    }

    pub fn new_with_registry(
        base_path: PathBuf,
        version_manager: Arc<VersionManager>,
        manifest: Option<Arc<Mutex<ManifestWriter>>>,
        registry: Arc<SegmentRegistry>,
    ) -> Self {
        Self::new_with_scheduler_config(
            base_path,
            version_manager,
            manifest,
            registry,
            SchedulerConfig::default(),
            Arc::new(AtomicU64::new(0)),
        )
    }

    pub fn new_with_scheduler_config(
        base_path: PathBuf,
        version_manager: Arc<VersionManager>,
        manifest: Option<Arc<Mutex<ManifestWriter>>>,
        registry: Arc<SegmentRegistry>,
        scheduler_config: SchedulerConfig,
        slowdown_us: Arc<AtomicU64>,
    ) -> Self {
        let scheduler = Arc::new(CompactionScheduler::with_config(
            scheduler_config,
            Arc::clone(&version_manager),
        ));

        let executor_impl = Arc::new(CompactionExecutor::new(
            Arc::clone(&version_manager),
            base_path.clone(),
            manifest,
            Arc::clone(&registry),
        ));

        let engine = CompactionEngine::new(
            Arc::clone(&executor_impl),
            Arc::clone(&version_manager),
            Arc::clone(&registry),
            base_path.clone(),
        );

        let admission = Arc::new(EngineAdmission::new(
            engine.clone(),
            Arc::clone(&version_manager),
        ));

        Self {
            scheduler,
            engine: engine.clone(),
            runway: engine.runway_handle(),
            version_manager,
            registry,
            bg_thread: std::sync::Mutex::new(None),
            shutdown: Arc::new(AtomicBool::new(false)),
            slowdown_us,
            admission,
        }
    }



    /// Starts the background coordinator thread (scheduling + acquisition)
    /// and the engine worker pool. Idempotent.
    pub fn start(&self) {
        let mut started = self.bg_thread.lock().expect("bg thread lock");
        if started.is_some() {
            return; // Already started
        }

        self.engine.start_workers();

        let scheduler = Arc::clone(&self.scheduler);
        let shutdown = Arc::clone(&self.shutdown);
        let version_manager = Arc::clone(&self.version_manager);
        let engine = self.engine.clone();
        let admission = Arc::clone(&self.admission);

        let slowdown_handle = Arc::clone(&self.slowdown_us);
        let handle = thread::spawn(move || {
            crate::utils::become_background_thread();
            Self::coordinator_loop(
                engine.runway_handle(),
                scheduler,
                shutdown,
                version_manager,
                engine,
                slowdown_handle,
                admission,
            );
        });

        *started = Some(handle);
    }

    /// Coordinator loop: pick compactions from the current version, admit
    /// them through the ONE admission surface, reap lost sessions (§13).
    /// Groups form naturally: the scheduler never picks inputs that are
    /// in-flight, and in-flight is only ever mutated through the gate.
    /// Adaptive sleep: responsive with work, backed off when idle.
    fn coordinator_loop(
        runway: Arc<crate::compaction::runway::Runway>,
        scheduler: Arc<CompactionScheduler>,
        shutdown: Arc<AtomicBool>,
        version_manager: Arc<VersionManager>,
        engine: CompactionEngine,
        slowdown_us: Arc<AtomicU64>,
        admission: Arc<EngineAdmission>,
    ) {
        // Supervisor loop (§13, R5-9): a coordinator panic must not kill
        // scheduling AND the reaper with it.
        while !shutdown.load(Ordering::Relaxed) {
            let tick = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Self::coordinator_tick(
                    Arc::clone(&runway),
                    Arc::clone(&scheduler),
                    Arc::clone(&shutdown),
                    Arc::clone(&version_manager),
                    engine.clone(),
                    Arc::clone(&slowdown_us),
                    Arc::clone(&admission),
                );
            }));
            if tick.is_err() {
                eprintln!("DIAG coordinator: tick panicked; supervisor loop continues");
            }
            let worked = engine.runway_len() > 0 || !engine.has_live_sessions();
            if worked {
                thread::sleep(Duration::from_millis(10));
            } else {
                thread::sleep(Duration::from_millis(100));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn coordinator_tick(
        runway: Arc<crate::compaction::runway::Runway>,
        scheduler: Arc<CompactionScheduler>,
        shutdown: Arc<AtomicBool>,
        version_manager: Arc<VersionManager>,
        engine: CompactionEngine,
        slowdown_us: Arc<AtomicU64>,
        admission: Arc<EngineAdmission>,
    ) {
        if shutdown.load(Ordering::Relaxed) {
            return;
        }
        // M3 controller tick: L0 backlog drives (a) a graded writer-
        // slowdown level and (b) AIMD worker-width adjustments. The
        // level ramps linearly from 0 at the trigger to max at the
        // l0_stop rail (checked by writers) — max slowdown lands only
        // near the rail, never at the first file above trigger.
        let l0_len = version_manager.current().l0.len() as u64;
        let trigger = scheduler.config().l0_compaction_trigger.max(1);
        let stop = scheduler
            .config()
            .l0_stop_writes_trigger
            .max(trigger + 1);
        {
            // fraction of the [trigger, stop] span consumed by backlog,
            // scaled to the 8-level graded ladder (0..=8 ⇒ 0..2 ms)
            let span = (stop - trigger) as u64;
            let level = ((l0_len.saturating_sub(trigger as u64)).min(span) * 8
                / span.max(1))
            .min(8);
            // Graded throttle ladder: exponential, so mid-backlog
            // throttling stays in the tens of microseconds and only a
            // backlog pushing toward the stop rail costs milliseconds —
            // writers pace themselves instead of eating hard-rail
            // stalls (process-tier fills at 176K+ ingest showed 112ms
            // P99.99 with a 2ms-capped ladder; the rail tail is the
            // compaction stall this smooths away).
            const LADDER_US: [u64; 9] = [0, 50, 125, 300, 600, 1200, 2500, 5000, 10000];
            slowdown_us.store(LADDER_US[level as usize], Ordering::Relaxed);

            // Worker width tracks backlog demand: one worker per L0 file
            // above the trigger, ramping to the pool cap (n-1 procs) in
            // a single tick; drained backlog shrinks multiplicatively
            // so the pool winds down gently instead of thrashing.
            let desired = engine.desired_workers();
            if l0_len > trigger as u64 {
                let demand = (l0_len - trigger as u64) as usize + 1;
                if desired < demand {
                    engine.set_desired_workers(demand);
                }
            } else if desired > 1 {
                engine.set_desired_workers((desired / 2).max(1));
            }
        }

        // Session reaper (§13): Tier-1 lost-slice abort + Tier-2 slow DIAG
        // + the live accounting assertion.
        engine.reap_tick();

        // Admission rounds: each round re-arms from a fresh version; the
        // runway headroom (not max_concurrent_jobs) is the admission bound.
        loop {
            let version = version_manager.current();
            let in_flight_set: HashSet<u64> =
                engine.in_flight_ids().into_iter().collect();
            let headroom = RUNWAY_CAPACITY.saturating_sub(runway.len()).max(1);
            let jobs = scheduler.pick_compactions(&version, &in_flight_set, headroom.min(8));
            if jobs.is_empty() {
                break;
            }

            let mut admitted = 0usize;
            for job in jobs {
                // The fence scan / maximal partition runs OUTSIDE the
                // admission mutex (R7-3): Arc-pinned immutable inputs.
                let partition = if job.job_type == CompactionJobType::L0Compaction {
                    Some(Self::plan_partition(&scheduler, &job, &version, &engine))
                } else {
                    None
                };
                if admission.admit(job, partition) == AdmissionResult::Admitted {
                    admitted += 1;
                }
            }
            if admitted == 0 {
                break;
            }
        }

        // DIAG: dump engine state every ~2s while writers are stalled
        static IDLE_TICKS: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        let ticks = IDLE_TICKS.fetch_add(1, Ordering::Relaxed);
        if ticks % 20 == 0 {
            eprintln!("DIAG coord: {}", engine.debug_state());
        }
    }

    /// Computes the maximal session partition for an L0 job — OUTSIDE the
    /// admission mutex (fence tables in S2; hull + midpoint arithmetic now).
    fn plan_partition(
        scheduler: &CompactionScheduler,
        job: &CompactionJob,
        version: &crate::levels::VersionSet,
        engine: &CompactionEngine,
    ) -> crate::compaction::admission::SessionPartition {
        let l0_ranges: Vec<KeyRange> = version
            .l0_key_ranges
            .iter()
            .filter(|r| job.input.segments.iter().any(|s| s.id() == r.segment_id))
            .cloned()
            .collect();

        // Ranges for the segments the scheduler attached to this job at the
        // target level. levels[] is indexed by level_num - 1: with base-level
        // routing the target is not necessarily L1, so the index must come
        // from the level number, not position 1.
        let base_ranges: Vec<(u64, KeyRange)> = job
            .next_level_input
            .as_ref()
            .and_then(|next| {
                version
                    .levels
                    .get(next.level as usize - 1)
                    .map(|base| (next, base))
            })
            .map(|(next, base)| {
                base.key_ranges
                    .iter()
                    .filter(|r| next.segments.iter().any(|s| s.id() == r.segment_id))
                    .map(|r| (r.segment_id, r.clone()))
                    .collect()
            })
            .unwrap_or_default();

        // Fence walks read the Arc-pinned immutable inputs (R7-3): the L0
        // batch AND the base-level overlap — cuts must be clean against
        // both.
        let mut inputs: Vec<std::sync::Arc<crate::segment::Segment>> =
            job.input.segments.clone();
        if let Some(ref next) = job.next_level_input {
            inputs.extend(next.segments.iter().cloned());
        }
        // S6 (§21): the slice count is sized by VOLUME — one slice per chop
        // target of input, capped by the desired worker width — NOT the
        // count of base-level edges (the historical hull-edge explosion:
        // 270 outputs for a 512 MB batch).
        let input_bytes = job.total_input_size();
        let chop = scheduler.config().target_segment_size;
        let desired = engine.desired_workers();
        let k = input_bytes
            .div_ceil(chop.max(1))
            .clamp(1, desired.max(1) as u64) as usize;
        crate::compaction::session::plan_session_partition(
            &l0_ranges,
            &base_ranges,
            &inputs,
            k,
        )
    }

    /// Triggers a manual compaction (R8-10): arms the scheduler's FORCE
    /// flag (bypassing score_threshold AND the L0 trigger) and loops
    /// admit-rounds until a pick under force returns empty or the runway
    /// bounces. "Quiescent" = pick-empty-under-force.
    pub fn compact(&self) {
        self.scheduler.set_force(true);
        let _guard = ForceGuard(&self.scheduler);
        loop {
            let version = self.version_manager.current();
            let in_flight_set: HashSet<u64> =
                self.engine.in_flight_ids().into_iter().collect();
            let headroom =
                RUNWAY_CAPACITY.saturating_sub(self.runway.len()).max(1);
            if headroom == 0 {
                break; // bounced = bounded
            }

            let jobs = self.scheduler.pick_compactions(&version, &in_flight_set, headroom.min(8));
            if jobs.is_empty() {
                break; // pick-empty-under-force = quiescent
            }
            let mut admitted_any = false;
            let mut bounced_any = false;
            for job in jobs {
                let partition = if job.job_type == CompactionJobType::L0Compaction {
                    Some(Self::plan_partition(&self.scheduler, &job, &version, &self.engine))
                } else {
                    None
                };
                match self.admission.admit(job, partition) {
                    | AdmissionResult::Admitted => admitted_any = true,
                    | AdmissionResult::Bounced | AdmissionResult::RolledBack => {
                        bounced_any = true
                    },
                }
            }
            if !admitted_any {
                break;
            }
            let _ = bounced_any;
        }
    }

    /// Notifies the compaction manager of a memtable flush: schedules
    /// compactions through the one admission surface.
    pub fn notify_flush(&self) {
        let version = self.version_manager.current();
        let in_flight_set: HashSet<u64> =
            self.engine.in_flight_ids().into_iter().collect();
        let headroom = RUNWAY_CAPACITY.saturating_sub(self.runway.len()).max(1);

        let jobs = self.scheduler.pick_compactions(&version, &in_flight_set, headroom.min(8));
        for job in jobs {
            // L0 merges MUST run as sessions (sliced), exactly like the
            // coordinator's admissions.
            let partition = if job.job_type == CompactionJobType::L0Compaction {
                Some(Self::plan_partition(&self.scheduler, &job, &version, &self.engine))
            } else {
                None
            };
            let _ = self.admission.admit(job, partition);
        }
    }

    /// Returns true if writes should be stalled due to too many L0 files.
    ///
    /// When L0 has too many files, compaction can't keep up and writes should
    /// be slowed down to give compaction time to catch up.
    pub fn should_stall_writes(&self) -> bool {
        let version = self.version_manager.current();
        version.l0.len() >= self.scheduler.config().l0_stop_writes_trigger
    }

    /// Returns the segment registry
    pub fn registry(&self) -> Arc<SegmentRegistry> {
        Arc::clone(&self.registry)
    }

    /// Returns current compaction statistics
    pub fn stats(&self) -> CompactionStats {
        let (runway_len, _pushed, _popped) = self.runway_stats();
        let registry_stats = self.registry.stats();

        // I/O counters live on the executor
        let (bytes_read, bytes_written) = self.engine_compaction_io();

        CompactionStats {
            queued_jobs: runway_len,
            in_progress_jobs: self.engine.live_sessions(),
            // R9-15/R2-9: completed = COMMITS (counted once at the install)
            // — the runway-pop count called slices commits.
            completed_jobs: self.engine.jobs_completed(),
            failed_jobs: self.engine.jobs_failed(),
            parallel_utilization: self.engine_utilization(),
            pending_deletion_segments: registry_stats.pending_deletion,
            bytes_compacted_read: bytes_read,
            bytes_compacted_written: bytes_written,
            admission_bounced: self.engine.admission_bounced(),
            admission_rolled_back: self.engine.admission_rolled_back(),
            sessions_reaped: self.engine.sessions_reaped(),
        }
    }

    /// Runway depth/throughput snapshot mapped into the legacy stats shape.
    fn runway_stats(&self) -> (usize, u64, u64) {
        (
            self.runway.len(),
            self.runway.pushed_total(),
            self.runway.popped_total(),
        )
    }

    /// Pool utilization: active workers over the live width.
    fn engine_utilization(&self) -> f64 {
        let active = self.engine.active_workers() as f64;
        let width = self.engine.worker_count().max(1) as f64;
        (active / width).min(1.0)
    }

    /// Cumulative compaction I/O from the per-level arrays (D7b: totals and
    /// per-level rows derive from the SAME counters — they can never
    /// diverge).
    fn engine_compaction_io(&self) -> (u64, u64) {
        crate::stats::compaction_totals()
    }

    /// Shuts down the compaction manager. Consuming; workers + coordinator
    /// join before returning.
    pub fn shutdown(self) {
        // Signal shutdown
        self.shutdown.store(true, Ordering::Relaxed);

        // Wait for background thread
        if let Some(handle) = self.bg_thread.lock().expect("bg thread lock").take() {
            let _result = handle.join();
        }

        // Shutdown engine workers
        self.engine.shutdown();
    }
}

impl Drop for CompactionManager {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);

        // Join background thread to prevent orphaned threads
        if let Some(handle) = self
            .bg_thread
            .lock()
            .expect("bg thread lock")
            .take()
        {
            let _ = handle.join();
        }

        // Shutdown engine workers
        self.engine.shutdown();
    }
}

/// Statistics about compaction operations
#[derive(Debug, Clone)]
pub struct CompactionStats {
    /// Number of jobs waiting to be processed
    pub queued_jobs: usize,

    /// Number of jobs currently being processed
    pub in_progress_jobs: usize,

    /// Total number of jobs completed
    pub completed_jobs: u64,

    /// Total number of failed compaction jobs
    pub failed_jobs: u64,

    /// Parallel execution utilization (0.0-1.0)
    pub parallel_utilization: f64,

    /// Number of segments pending deletion
    pub pending_deletion_segments: usize,

    /// Cumulative bytes read by compaction jobs
    pub bytes_compacted_read: u64,

    /// Cumulative bytes written by compaction jobs
    pub bytes_compacted_written: u64,

    /// Benign admission bounces (full runway / shutdown / contention):
    /// retried next tick (R6-12)
    pub admission_bounced: u64,

    /// Acquire-then-abort admissions: nonzero = invariant break (R6-12)
    pub admission_rolled_back: u64,

    /// Tier-1 reaper firings: nonzero = accounting broke somewhere (R6-13)
    pub sessions_reaped: u64,
}

/// Disarms the scheduler's force flag on unwind (R12-4 hygiene).
struct ForceGuard<'a>(&'a CompactionScheduler);

impl Drop for ForceGuard<'_> {
    fn drop(&mut self) {
        self.0.set_force(false);
    }
}

impl std::fmt::Display for CompactionStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Compaction: queued={}, in_progress={}, completed={}, failed={}, parallel_util={:.0}%, pending_deletion={}, compacted_read={:.2}MB, compacted_written={:.2}MB",
            self.queued_jobs,
            self.in_progress_jobs,
            self.completed_jobs,
            self.failed_jobs,
            self.parallel_utilization * 100.0,
            self.pending_deletion_segments,
            self.bytes_compacted_read as f64 / (1024.0 * 1024.0),
            self.bytes_compacted_written as f64 / (1024.0 * 1024.0)
        )
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn test_manager_creation() {
        let temp_dir = TempDir::new().unwrap();
        let version_manager = Arc::new(VersionManager::new(7));

        let manager = CompactionManager::new(temp_dir.path().to_path_buf(), version_manager, None);

        assert!(manager.bg_thread.lock().unwrap().is_none());
        assert_eq!(manager.registry().live_count(), 0);
    }

    #[test]
    fn test_manager_start() {
        let temp_dir = TempDir::new().unwrap();
        let version_manager = Arc::new(VersionManager::new(7));

        let manager =
            CompactionManager::new(temp_dir.path().to_path_buf(), version_manager, None);

        manager.start();
        assert!(manager.bg_thread.lock().unwrap().is_some());

        manager.shutdown();
    }

    #[test]
    fn test_stats() {
        let temp_dir = TempDir::new().unwrap();
        let version_manager = Arc::new(VersionManager::new(7));

        let manager = CompactionManager::new(temp_dir.path().to_path_buf(), version_manager, None);

        let stats = manager.stats();
        assert_eq!(stats.queued_jobs, 0);
        assert_eq!(stats.in_progress_jobs, 0);
        assert_eq!(stats.completed_jobs, 0);
        assert_eq!(stats.pending_deletion_segments, 0);
    }

    #[test]
    fn test_l0_generation_gate_blocks_second_acquisition() {
        let temp_dir = TempDir::new().unwrap();
        let version_manager = Arc::new(VersionManager::new(7));

        let manager =
            CompactionManager::new(temp_dir.path().to_path_buf(), version_manager, None);

        // engine gate: an L0 generation held ⇒ a second L0 acquisition is
        // rejected until release
        let acquired = manager
            .engine
            .try_acquire(&[1, 2, 3], true)
            .expect("gate reachable");
        assert!(acquired);
        let second = manager.engine.try_acquire(&[4, 5], true).expect("gate");
        assert!(!second, "generation gate must block the second L0 job");
        // a non-L0 acquisition with disjoint ids is unaffected by the gate
        let ln = manager.engine.try_acquire(&[6], false).expect("gate");
        assert!(ln);

        manager.engine.release(&[1, 2, 3], true);
        let retried = manager.engine.try_acquire(&[4, 5], true).expect("gate");
        assert!(retried, "generation gate opens after release");
    }

    #[test]
    fn test_input_exclusion_is_atomic() {
        let temp_dir = TempDir::new().unwrap();
        let version_manager = Arc::new(VersionManager::new(7));

        let manager =
            CompactionManager::new(temp_dir.path().to_path_buf(), version_manager, None);

        // overlapping inputs: the second acquisition must be refused
        let first = manager.engine.try_acquire(&[10, 11], false).expect("gate");
        assert!(first);
        let second = manager.engine.try_acquire(&[11, 12], false).expect("gate");
        assert!(!second, "segment 11 is in-flight");
        let disjoint = manager.engine.try_acquire(&[12, 13], false).expect("gate");
        assert!(disjoint);

        // release the disjoint set before retrying (12 is in-flight from it)
        manager.engine.release(&[12, 13], false);
        // release frees exactly the released ids
        manager.engine.release(&[10, 11], false);
        let retried = manager.engine.try_acquire(&[11, 12], false).expect("gate");
        assert!(retried);
        manager.engine.release(&[11, 12], false);
    }
}
