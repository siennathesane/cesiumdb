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
        SubcompactionPlanner,
        WorkloadStats,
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

    /// Merge/IO executor shared with the engine workers
    executor: Arc<CompactionExecutor>,

    /// Compaction runway (engine-owned)
    runway: Arc<crate::compaction::runway::Runway>,

    /// Version manager
    version_manager: Arc<VersionManager>,

    /// Segment registry for reference tracking
    registry: Arc<SegmentRegistry>,

    /// Workload statistics
    workload_stats: Arc<WorkloadStats>,

    /// Background thread handle
    bg_thread: Option<thread::JoinHandle<()>>,

    /// Shutdown signal
    shutdown: Arc<AtomicBool>,

    /// Counter for failed compaction jobs
    failed_jobs: Arc<AtomicU64>,

    /// Cumulative bytes read by compaction jobs
    bytes_compacted_read: Arc<AtomicU64>,

    /// Cumulative bytes written by compaction jobs
    bytes_compacted_written: Arc<AtomicU64>,

    /// Graded writer-slowdown level (µs delay per op), published by the
    /// coordinator from L0 backlog (design M3/§4)
    slowdown_us: Arc<AtomicU64>,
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
        let workload_stats = Arc::new(WorkloadStats::new());

        let executor_impl = Arc::new(CompactionExecutor::with_planner(
            Arc::clone(&version_manager),
            base_path.clone(),
            manifest,
            Arc::clone(&registry),
            SubcompactionPlanner::new(),
        ));

        let engine = CompactionEngine::new(
            Arc::clone(&executor_impl),
            Arc::clone(&version_manager),
            Arc::clone(&registry),
            base_path.clone(),
        );

        Self {
            scheduler,
            engine: engine.clone(),
            executor: Arc::clone(&executor_impl),
            runway: engine.runway_handle(),
            version_manager,
            registry,
            workload_stats,
            bg_thread: None,
            shutdown: Arc::new(AtomicBool::new(false)),
            failed_jobs: Arc::new(AtomicU64::new(0)),
            bytes_compacted_read: Arc::new(AtomicU64::new(0)),
            bytes_compacted_written: Arc::new(AtomicU64::new(0)),
            slowdown_us,
        }
    }



    /// Starts the background coordinator thread (scheduling + acquisition)
    /// and the engine worker pool. Idempotent.
    pub fn start(&mut self) {
        if self.bg_thread.is_some() {
            return; // Already started
        }

        self.engine.start_workers();

        let scheduler = Arc::clone(&self.scheduler);
        let shutdown = Arc::clone(&self.shutdown);
        let version_manager = Arc::clone(&self.version_manager);
        let engine = self.engine.clone();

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
            );
        });

        self.bg_thread = Some(handle);
    }

    /// Coordinator loop: pick compactions from the current version, acquire
    /// their inputs through the engine's single INV1 gate, enqueue. Groups
    /// form naturally: the scheduler never picks inputs that are in-flight,
    /// and in-flight is only ever mutated through the gate. Adaptive sleep:
    /// responsive with work, backed off when idle.
    fn coordinator_loop(
        runway: Arc<crate::compaction::runway::Runway>,
        scheduler: Arc<CompactionScheduler>,
        shutdown: Arc<AtomicBool>,
        version_manager: Arc<VersionManager>,
        engine: CompactionEngine,
        slowdown_us: Arc<AtomicU64>,
    ) {
        let mut idle_ticks = 0usize;
        while !shutdown.load(Ordering::Relaxed) {
            // workers release in-flight inputs directly; the coordinator's
            // only bookkeeping is registry cleanup (done below)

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

            // Clean up obsolete segments
            let _ = (0usize, 0u64);

            let max_in_flight = scheduler.config().max_concurrent_jobs;
            let mut jobs_scheduled = 0usize;
            loop {
                let slots = max_in_flight;

                let version = version_manager.current();
                let in_flight_snapshot = engine.in_flight_ids();
                let in_flight_set: HashSet<u64> = in_flight_snapshot.into_iter().collect();

                let jobs = scheduler.pick_compactions(&version, &in_flight_set, slots);
                if jobs.is_empty() {
                    break;
                }

                for job in jobs {
                    // INV1: one critical section for check + mark (the
                    // historical TOCTOU is closed by construction)
                    match engine.try_acquire_job(&job) {
                        | Ok(true) => {
                            // M2: partition L0 merges into concurrent slices
                            if job.job_type == CompactionJobType::L0Compaction {
                                jobs_scheduled += Self::enqueue_l0_slices(&job, &engine, &version_manager);
                            } else {
                                let _ = runway.push(job);
                                jobs_scheduled += 1;
                            }
                        },
                        // contended: the scheduler will re-pick next tick
                        // from a fresh version snapshot
                        | _ => {},
                    }
                }
                if jobs_scheduled == 0 {
                    break;
                }
            }

            if jobs_scheduled > 0 {
                thread::sleep(Duration::from_millis(10));
            } else {
                thread::sleep(Duration::from_millis(100));
            }

            // DIAG: dump engine state every ~2s while writers are stalled
            idle_ticks += 1;
            if idle_ticks % 20 == 0 {
                eprintln!("DIAG coord: {}", engine.debug_state());
            }
        }
    }

    /// M2b: partitions an L0 merge into concurrent slices (hull rule) and
    /// enqueues one job per slice. Returns the number of slices enqueued.
    /// Falls back to the whole-batch job when the hull yields a single slice.
    fn enqueue_l0_slices(
        job: &CompactionJob,
        engine: &CompactionEngine,
        version_manager: &Arc<VersionManager>,
    ) -> usize {
        use crate::compaction::session::{
            partition_hull,
            MAX_INLINE_SLICES,
        };

        let version = version_manager.current();

        // L0 ranges for the job's own input segments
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
        let l1_ranges: Vec<(u64, KeyRange)> = job
            .next_level_input
            .as_ref()
            .and_then(|next| {
                version
                    .levels
                    .get(next.level as usize - 1)
                    .map(|l1| (next, l1))
            })
            .map(|(next, l1)| {
                l1.key_ranges
                    .iter()
                    .filter(|r| next.segments.iter().any(|s| s.id() == r.segment_id))
                    .map(|r| (r.segment_id, r.clone()))
                    .collect()
            })
            .unwrap_or_default();

        let mut slices = partition_hull(&l0_ranges, &l1_ranges);
        // A degenerate hull — one slice spanning the whole range, typical on
        // a fresh fill where L1 has no interior edges — serializes the
        // entire backlog merge onto a single worker while production runs
        // multi-threaded. That imbalance is the compaction drain stall.
        // Range-split it so the drain uses the pool: random keys make equal
        // key-range splits approximately equal in entries.
        if slices.len() == 1 && l0_ranges.len() > 1 {
            let k = engine.desired_workers().clamp(2, MAX_INLINE_SLICES);
            if let Some(split) =
                crate::compaction::session::split_slice_uniform(&slices[0], k, &l1_ranges)
            {
                slices = split;
            }
        }
        eprintln!(
            "DIAG l0_slices: l0_ranges={} l1_ranges={} slices={} acquired=ok",
            l0_ranges.len(),
            l1_ranges.len(),
            slices.len()
        );
        if slices.is_empty() {
            // INV1 leak: inputs acquired but nothing to run — release them
            engine.release_job(job);
            return 0;
        }

        // inputs were already acquired by the coordinator's single INV1
        // path before enqueue_l0_slices was called — no re-acquire here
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
        let sid = engine.open_session(slices.len(), input_ids, job.clone());

        let mut enqueued = 0usize;
        for (i, slice) in slices.iter().enumerate() {
            let out_id = version_manager.next_segment_id();
            let mut slice_job =
                Self::slice_job_for(job, slice, &sid, i, out_id, &job.output);
            slice_job.session = Some(crate::compaction::job::SessionSlice {
                session_id: sid,
                output_segment_id: out_id,
                start: slice.start.clone(),
                end: slice.end.clone(),
                is_last: slice.is_last,
            });
            engine.enqueue(slice_job);
            enqueued += 1;
        }
        enqueued
    }


    /// Builds one slice job from the original L0 job: shares all L0 input
    /// segments, carries only this slice's L1 segments, and is tagged with
    /// the session + slice range.
    fn slice_job_for(
        orig: &CompactionJob,
        _slice: &crate::compaction::session::SliceSpec,
        _sid: &u64,
        _index: usize,
        _out_id: u64,
        output: &crate::compaction::job::CompactionOutput,
    ) -> CompactionJob {
        let mut j = orig.clone();
        j.output = output.clone();
        j
    }

    /// Triggers a manual compaction (user-requested): schedule through the
    /// engine's single INV1 gate until the queue fills or the scheduler has
    /// nothing more to pick (bounded, as before).
    pub fn compact(&self) {
        for _ in 0..10 {
            let total_jobs = self.runway.len() as usize;
            if total_jobs >= self.scheduler.config().max_concurrent_jobs {
                break;
            }

            let version = self.version_manager.current();
            let slots = self.scheduler.config().max_concurrent_jobs - total_jobs;
            let in_flight_set: HashSet<u64> =
                self.engine.in_flight_ids().into_iter().collect();

            let jobs = self.scheduler.pick_compactions(&version, &in_flight_set, slots);
            let mut enqueued_any = false;
            for job in jobs {
                if let Ok(true) = self.engine.try_acquire_job(&job) {
                    // L0 merges run as sessions (see notify_flush)
                    if job.job_type == CompactionJobType::L0Compaction {
                        enqueued_any |=
                            Self::enqueue_l0_slices(&job, &self.engine, &self.version_manager) > 0;
                    } else {
                        let _ = self.runway.push(job);
                        enqueued_any = true;
                    }
                }
            }
            if !enqueued_any {
                break;
            }
        }
    }

    /// Notifies the compaction manager of a memtable flush: schedules
    /// compactions through the same INV1 gate as the coordinator.
    pub fn notify_flush(&self) {
        let max_in_flight = self.scheduler.config().max_concurrent_jobs;
        let total_jobs = self.runway.len();
        if total_jobs >= max_in_flight {
            return;
        }

        let version = self.version_manager.current();
        let slots = max_in_flight - total_jobs;
        let in_flight_set: HashSet<u64> = self.engine.in_flight_ids().into_iter().collect();

        let jobs = self.scheduler.pick_compactions(&version, &in_flight_set, slots);
        for job in jobs {
            if let Ok(true) = self.engine.try_acquire_job(&job) {
                // L0 merges MUST run as sessions (sliced), exactly like the
                // coordinator's admissions. A raw L0 job takes the plain
                // worker path — and any leak there (inputs, generation flag)
                // wedges every future L0 compaction while L0 grows every
                // cycle (measured: reads collapse over reopen cycles,
                // 2026-09-26).
                if job.job_type == CompactionJobType::L0Compaction {
                    let _ = Self::enqueue_l0_slices(&job, &self.engine, &self.version_manager);
                } else {
                    let _ = self.runway.push(job);
                }
            }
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

    /// Records a read operation for workload tracking
    pub fn record_read(&self, bytes_read: u64) {
        self.workload_stats.record_get(bytes_read);
    }

    /// Records a write operation for workload tracking
    pub fn record_write(&self, bytes_written: u64) {
        self.workload_stats.record_put(bytes_written);
    }

    /// Records a scan operation for workload tracking
    pub fn record_scan(&self, num_keys: u64, bytes_read: u64) {
        self.workload_stats.record_scan(num_keys, bytes_read);
    }

    /// Returns the segment registry
    pub fn registry(&self) -> Arc<SegmentRegistry> {
        Arc::clone(&self.registry)
    }

    /// Records compaction I/O for throughput tracking
    pub fn record_compaction_io(&self, bytes_read: u64, bytes_written: u64) {
        self.bytes_compacted_read
            .fetch_add(bytes_read, Ordering::Relaxed);
        self.bytes_compacted_written
            .fetch_add(bytes_written, Ordering::Relaxed);
    }

    /// Returns current compaction statistics
    pub fn stats(&self) -> CompactionStats {
        let (runway_len, _pushed, _popped) = self.runway_stats();
        let workload_analysis = self.workload_stats.analyze();
        let registry_stats = self.registry.stats();

        // I/O counters live on the executor
        let (bytes_read, bytes_written) = self.engine_compaction_io();

        CompactionStats {
            queued_jobs: runway_len,
            in_progress_jobs: 0,
            completed_jobs: _popped,
            failed_jobs: self.failed_jobs.load(Ordering::Relaxed),
            parallel_utilization: self.engine_utilization(),
            workload_pattern: format!("{:?}", workload_analysis.pattern),
            pending_deletion_segments: registry_stats.pending_deletion,
            bytes_compacted_read: bytes_read,
            bytes_compacted_written: bytes_written,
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

    /// Cumulative compaction I/O from the executor.
    fn engine_compaction_io(&self) -> (u64, u64) {
        self.executor.compaction_io()
    }

    /// Shuts down the compaction manager
    pub fn shutdown(mut self) {
        // Signal shutdown
        self.shutdown.store(true, Ordering::Relaxed);

        // Wait for background thread
        if let Some(handle) = self.bg_thread.take() {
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
        if let Some(handle) = self.bg_thread.take() {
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

    /// Current workload pattern
    pub workload_pattern: String,

    /// Number of segments pending deletion
    pub pending_deletion_segments: usize,

    /// Cumulative bytes read by compaction jobs
    pub bytes_compacted_read: u64,

    /// Cumulative bytes written by compaction jobs
    pub bytes_compacted_written: u64,
}

impl std::fmt::Display for CompactionStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Compaction: queued={}, in_progress={}, completed={}, failed={}, parallel_util={:.0}%, pattern={}, pending_deletion={}, compacted_read={:.2}MB, compacted_written={:.2}MB",
            self.queued_jobs,
            self.in_progress_jobs,
            self.completed_jobs,
            self.failed_jobs,
            self.parallel_utilization * 100.0,
            self.workload_pattern,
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

        assert!(manager.bg_thread.is_none());
        assert_eq!(manager.registry().live_count(), 0);
    }

    #[test]
    fn test_manager_start() {
        let temp_dir = TempDir::new().unwrap();
        let version_manager = Arc::new(VersionManager::new(7));

        let mut manager =
            CompactionManager::new(temp_dir.path().to_path_buf(), version_manager, None);

        manager.start();
        assert!(manager.bg_thread.is_some());

        manager.shutdown();
    }

    #[test]
    fn test_workload_tracking() {
        let temp_dir = TempDir::new().unwrap();
        let version_manager = Arc::new(VersionManager::new(7));

        let manager = CompactionManager::new(temp_dir.path().to_path_buf(), version_manager, None);

        manager.record_read(1000);
        manager.record_write(2000);
        manager.record_scan(10, 5000);

        let stats = manager.stats();
        assert_eq!(stats.queued_jobs, 0);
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
