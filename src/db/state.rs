// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::{
    collections::HashSet,
    fs::{
        File,
        create_dir_all,
        metadata,
        read_dir,
        remove_dir_all,
        rename,
    },
    io::Error,
    path::{
        Path,
        PathBuf,
    },
    slice::from_ref,
    sync::{
        Arc,
        atomic::{
            AtomicBool,
            Ordering,
        },
    },
    thread::{
        self,
        sleep,
        spawn,
    },
    time::{
        Duration,
        SystemTime,
        UNIX_EPOCH,
    },
};

use crossbeam_channel::{
    Receiver,
    Sender,
    bounded,
};
use parking_lot::{
    Mutex,
    RwLock,
};
use tracing::error;

use crate::{
    db::{
        compaction::SchedulerConfig,
        flush::flush_memtable,
        sweeper::FlushSweeper,
    },
    encoding::keypair::{
        KeyBytes,
        ValueBytes,
    },
    infra::{
        errs::{
            CesiumError,
            FsError,
            ManifestError,
            MemtableError,
            SegmentError,
        },
        stats::{
            ShadowProducer,
            record_flush,
            record_orphans,
            record_shadow,
        },
        utils::become_background_thread,
    },
    memtable::{
        DEFAULT_MEMTABLE_SIZE_IN_BYTES,
        Memtable,
    },
    metadata::{
        key_range::KeyRange,
        reader::{
            ManifestReader,
            ReplayQuality,
        },
        registry::SegmentRegistry,
        version::{
            VersionEdit,
            VersionManager,
            VersionStats,
        },
        writer::ManifestWriter,
    },
    wal::{
        RealWalIo,
        WalLock,
        WalManager,
        WalOptions,
        WalSyncMode,
        format::WalOp,
        fsync_segment_tree,
        recover as wal_recover,
    },
};

pub const DEFAULT_NUM_MEMTABLES: u64 = 4;

/// The default set of database options.
#[derive(Debug, Clone)]
pub struct DbStorageBuilder {
    /// The amount of tables to hold in-memory before flushing to disk.
    pub num_memtable_limit: u64,
    /// The maximum size of a memtable in bytes before it is frozen.
    pub memtable_size: u64,
    /// Compaction scheduler configuration. Inert: compaction is being
    /// redesigned; the field is kept so builder call-sites keep compiling.
    pub scheduler_config: crate::db::compaction::SchedulerConfig,
    /// Base path for database storage
    pub base_path: Option<PathBuf>,
    /// Enable the write-ahead log (default: on when `base_path` is set).
    pub wal_enabled: bool,
    /// WAL directory override (default: `<base_path>/wal`).
    pub wal_dir: Option<PathBuf>,
    /// WAL sync mode (default: [`WalSyncMode::Group`]).
    pub wal_sync_mode: WalSyncMode,
    /// Background fsync interval for `Group` mode (default 100 ms). The
    /// power-loss window of acked writes is bounded by this interval.
    pub wal_fsync_interval: Duration,
    /// WAL file rotation size (default 64 MiB; secondary trigger — the
    /// primary is the memtable swap).
    pub wal_segment_size: u64,
    /// Pending-buffer cap before appends park (default 8 MiB).
    pub wal_buffer_bytes: usize,
}

impl DbStorageBuilder {
    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn new() -> Self {
        Self {
            num_memtable_limit: DEFAULT_NUM_MEMTABLES,
            memtable_size: DEFAULT_MEMTABLE_SIZE_IN_BYTES,
            scheduler_config: SchedulerConfig::default(),
            base_path: None,
            wal_enabled: true,
            wal_dir: None,
            wal_sync_mode: WalSyncMode::Group,
            wal_fsync_interval: Duration::from_millis(100),
            wal_segment_size: 64 * 1024 * 1024,
            // 256 MiB (was 8 MiB — an old default that the WalOptions
            // default's 64 MiB raise never reached, because the DB path
            // builds WAL options from these fields). At fill ingest the WAL
            // produces ~47 MB/s; a flush/compaction I/O storm can stall the
            // drain for seconds, and an 8 MiB cap overflowed in ~0.17 s,
            // parking every writer for the drain — the dominant write tail.
            // The pacing soft line sits at half this cap.
            wal_buffer_bytes: 256 * 1024 * 1024,
        }
    }

    /// Enables/disables the write-ahead log (default: on for durable
    /// databases). With no `base_path` the database is in-memory and the WAL
    /// stays off regardless.
    pub fn wal_enabled(mut self, enabled: bool) -> Self {
        self.wal_enabled = enabled;
        self
    }

    /// Overrides the WAL directory (default `<base_path>/wal`).
    pub fn wal_dir(mut self, dir: PathBuf) -> Self {
        self.wal_dir = Some(dir);
        self
    }

    /// Sets the WAL sync mode: `Group` (default) acks once
    /// bytes reach the OS; `PerCommit` acks once bytes are fdatasynced;
    /// `Off` queues (benchmark parity with pre-WAL behavior).
    pub fn wal_sync_mode(mut self, mode: WalSyncMode) -> Self {
        self.wal_sync_mode = mode;
        self
    }

    /// Sets the background fsync interval for `Group` mode (default 100 ms).
    pub fn wal_fsync_interval(mut self, interval: Duration) -> Self {
        self.wal_fsync_interval = interval;
        self
    }

    /// Sets the WAL file rotation size (default 64 MiB).
    pub fn wal_segment_size(mut self, size: u64) -> Self {
        self.wal_segment_size = size;
        self
    }

    /// Sets the WAL pending-buffer cap (default 8 MiB) — the backpressure
    /// point where appenders park until the committer drains.
    pub fn wal_buffer_bytes(mut self, bytes: usize) -> Self {
        self.wal_buffer_bytes = bytes;
        self
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn num_memtable_limit(mut self, num_memtable_limit: u64) -> Self {
        self.num_memtable_limit = num_memtable_limit;
        self
    }

    pub fn memtable_size(mut self, memtable_size: u64) -> Self {
        self.memtable_size = memtable_size;
        self
    }

    pub fn scheduler_config(mut self, config: SchedulerConfig) -> Self {
        self.scheduler_config = config;
        self
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn base_path(mut self, path: PathBuf) -> Self {
        self.base_path = Some(path);
        self
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn build(self) -> Result<Mutex<DbStorageState>, CesiumError> {
        let state = match DbStorageState::new(self) {
            | Ok(v) => v,
            | Err(e) => return Err(e),
        };
        Ok(Mutex::new(state))
    }
}

impl Default for DbStorageBuilder {
    fn default() -> Self {
        DbStorageBuilder::new()
    }
}

/// Default number of LSM-tree levels (L1-L7)
pub const DEFAULT_NUM_LEVELS: usize = 7;

// TODO(@siennathesane): all universal ids (memtable, segment, etc.) need to be
// monotonically increasing
pub struct DbStorageState {
    curr_memtable: RwLock<Arc<Memtable>>,
    frozen_memtables: Arc<RwLock<Vec<Arc<Memtable>>>>,
    /// Version manager for LSM-tree level coordination
    pub version_manager: Arc<VersionManager>,
    /// Manifest writer for crash recovery
    manifest: Option<Arc<Mutex<ManifestWriter>>>,
    /// Maximum number of frozen memtables before flushing to disk
    num_memtable_limit: u64,
    /// Maximum size of a memtable in bytes before it is frozen
    memtable_size: u64,
    /// Base path for Segment storage
    base_path: Option<Arc<PathBuf>>,
    /// Shutdown signal for background flusher
    shutdown: Arc<AtomicBool>,
    /// Background flusher thread handle
    flusher_thread: Option<thread::JoinHandle<()>>,
    /// IO-X sweeper thread handle: RECLAIM-ONLY — reclaims a sealed flush's
    /// WAL generations on the seal's explicit post-commit signal (§15.3)
    sweeper_thread: Option<thread::JoinHandle<()>>,
    /// Notification channel to wake the flusher when new frozen memtables
    /// arrive
    flush_notify_tx: Option<Sender<()>>,
    /// Write-ahead log manager; `None` when disabled.
    pub(crate) wal: Option<Arc<WalManager>>,
    /// The live sweeper (R9-9): sync()/shutdown seals hand their reclaim
    /// signals to the same sweeper the flusher uses.
    sweeper: Arc<FlushSweeper>,
    /// Segment registry (R9-9): the seal path registers through it.
    registry: Option<Arc<SegmentRegistry>>,
    /// Serializes the flusher's seal loop against sync()/shutdown seals
    /// (R9-4).
    seal_lock: Arc<Mutex<()>>,
    /// Data-directory LOCK (flock): held by EVERY open — both WAL modes —
    /// from before manifest replay until the state drops (§20, R7-12).
    /// Acquisition order: this LOCK → wal/LOCK.
    #[allow(dead_code)]
    dir_lock: Option<crate::wal::WalLock>,
    /// Set when the manifest writer poisons itself (§15.3): the flusher
    /// stops sealing, writers surface a storage error instead of parking
    /// forever, and shutdown reports it.
    flush_fatal: Arc<AtomicBool>,
    /// Set at the TOP of shutdown()/Drop (R11-4): parked writers observe it
    /// and fail with `DatabaseClosed` instead of polling forever — close()
    /// permits concurrent writers, and neither stall wait otherwise exits.
    closed: Arc<AtomicBool>,
}

impl DbStorageState {
    fn new(opts: DbStorageBuilder) -> Result<Self, CesiumError> {
        let frozen_memtables = Arc::new(RwLock::new(vec![]));
        let shutdown = Arc::new(AtomicBool::new(false));
        let (flush_tx, flush_rx) = bounded::<()>(1);
        let base_path = opts.base_path.map(Arc::new);
        let flush_fatal = Arc::new(AtomicBool::new(false));

        // A9 (R7-12): the data-directory LOCK is acquired by EVERY open —
        // both WAL modes — BEFORE manifest replay and the sweep. A second
        // process fails its open before any replay or sweep side effect
        // (today's wal/LOCK is taken after engine start; the compaction
        // LOCK → wal/LOCK order is the documented global order).
        let dir_lock = match &base_path {
            | Some(path) => {
                match create_dir_all(path.as_ref())
                    .map_err(|e| CesiumError::FsError(FsError::IoError(e)))
                {
                    | Ok(()) => {},
                    | Err(e) => return Err(e),
                }
                match WalLock::acquire(path.as_ref()) {
                    | Ok(v) => Some(v),
                    | Err(e) => return Err(e),
                }
            },
            | None => None,
        };

        // Recover version set from manifest (if exists) or create new
        let mut replay_quality = ReplayQuality::Clean;
        let version_manager = if let Some(ref path) = base_path {
            match ManifestReader::recover_with_quality(path.as_ref(), DEFAULT_NUM_LEVELS) {
                | Ok(recovered) => {
                    replay_quality = recovered.quality;
                    match recovered.quality {
                        | ReplayQuality::Clean => {
                            tracing::info!("Recovered version set from manifest (clean replay)");
                        },
                        | ReplayQuality::Truncated { offset } => {
                            tracing::warn!(
                                offset,
                                "Manifest replay truncated; quarantine runs, deletion does not"
                            );
                        },
                        | ReplayQuality::SkippedApplies { count } => {
                            tracing::warn!(
                                count,
                                "Manifest replay skipped unopenable segments; quarantine runs, deletion does not"
                            );
                        },
                    }
                    match recovered.version_set {
                        | Some(version_set) => Arc::new(VersionManager::with_version(version_set)),
                        // no manifest: fresh start (quality is Clean/None)
                        | None => {
                            tracing::info!("No manifest found, starting fresh");
                            Arc::new(VersionManager::new(DEFAULT_NUM_LEVELS))
                        },
                    }
                },
                | Err(e) => {
                    // M0 (manifest hardening): a manifest read error is
                    // fatal. Starting fresh here would silently discard the
                    // whole database on a corrupt manifest.
                    error!(
                        error = ?e,
                        "manifest replay failed; refusing to open (on-disk state preserved for recovery)"
                    );
                    return Err(CesiumError::InitializationError(format!(
                        "manifest replay failed; refusing to open (on-disk state \
                         preserved for recovery): {e}"
                    )));
                },
            }
        } else {
            Arc::new(VersionManager::new(DEFAULT_NUM_LEVELS))
        };

        // Initialize or open manifest writer
        let manifest = if let Some(ref path) = base_path {
            let manifest_path = path.as_ref();
            let writer = if manifest_path.join("MANIFEST").exists() {
                match ManifestWriter::open_existing(path.as_ref().clone())
                    .map_err(CesiumError::ManifestError)
                {
                    | Ok(v) => v,
                    | Err(e) => return Err(e),
                }
            } else {
                match ManifestWriter::create(path.as_ref().clone(), 0)
                    .map_err(CesiumError::ManifestError)
                {
                    | Ok(v) => v,
                    | Err(e) => return Err(e),
                }
            };
            Some(Arc::new(Mutex::new(writer)))
        } else {
            None
        };

        // A9 ordering (R3-4/R4-4): the orphan sweep runs HERE — after
        // replay, BEFORE the engine's workers exist (a test asserts it) —
        // and regardless of WAL mode. Quarantine (a reversible rename)
        // happens under ANY replay quality; deletion of aged quarantines
        // only at a Clean open.
        let sweep_result = if let Some(ref path) = base_path {
            let swept = match orphan_sweep(
                path.as_ref(),
                &version_manager,
                replay_quality == ReplayQuality::Clean,
            ) {
                | Ok(v) => v,
                | Err(e) => return Err(e),
            };
            Some(swept)
        } else {
            None
        };

        // A9 id-init (R3-8/R5-6/R7-11): the sweep ran first, so
        // next = max(replayed ids, surviving dir names, ids parsed out of
        // `orphans/<unix_hours>-<id>/` names) + 1 — no replayed id,
        // surviving dir, or quarantined name can ever be reissued.
        if let (Some(path), Some(sweep)) = (&base_path, &sweep_result) {
            let mut max_id = version_manager.peek_next_segment_id();
            for dir in segment_dirs(path) {
                let name = match dir.file_name().and_then(|n| n.to_str()) {
                    | Some(n) => n,
                    | None => "",
                };
                if let Ok(id) = name.parse::<u64>() {
                    max_id = max_id.max(id + 1);
                }
            }
            for id in &sweep.orphan_ids {
                max_id = max_id.max(id + 1);
            }
            version_manager.reset_next_segment_id(max_id);
            let _ = path;
        }

        // Initialize segment registry and compaction manager if base_path is
        // provided. The engine starts AFTER the sweep: a live session's shadow
        // outputs can never be quarantined out from under a manifest reference.
        let registry = base_path
            .as_ref()
            .map(|path| Arc::new(SegmentRegistry::new(path.as_ref().clone())));

        // R5-10 (U6 parity at open): every replay-recovered segment
        // registers into the registry, so mark_for_deletion on consumed
        // inputs always finds a live entry and cleanup() can always delete.
        if let (Some(reg), Some(path)) = (&registry, &base_path) {
            let version = version_manager.current();
            for seg in &version.segments {
                let path = path.join("segments").join(seg.id().to_string());
                reg.register(Arc::clone(seg), path);
            }
        }

        // ---------------- WAL setup ---------------
        // Order: create dir → acquire wal/LOCK (fails on second instance;
        // the data-dir LOCK is already held — compaction LOCK → wal/LOCK) →
        // recovery (sweep files ≤ HIGHWATER, replay the rest, quarantine
        // torn tails) → rebuild memtables (freeze+queue recovered
        // generations in order; newest becomes the live memtable) → open
        // the committer on the recovered active file.
        let wal_requested = base_path.is_some() && opts.wal_enabled;
        let (wal, initial_memtable) = if wal_requested {
            let Some(path) = base_path.as_ref() else {
                unreachable!("wal_requested implies base_path")
            };
            let wal_dir = match opts.wal_dir.clone() {
                | Some(d) => d,
                | None => path.join("wal"),
            };
            match create_dir_all(&wal_dir).map_err(|e| CesiumError::FsError(FsError::IoError(e))) {
                | Ok(()) => {},
                | Err(e) => return Err(e),
            }
            let lock = match WalManager::acquire_lock(&wal_dir) {
                | Ok(v) => v,
                | Err(e) => return Err(e),
            };
            let high = WalManager::read_high_water(&wal_dir);
            let (files, stats) = match wal_recover(&*Arc::new(RealWalIo), &wal_dir, high) {
                | Ok(v) => v,
                | Err(e) => return Err(e),
            };

            // rebuild memtables: recovered generations keep their file's id
            // and run with an enlarged soft cap — replayed bytes equal what
            // the pre-crash memtable held, and the swap machinery must not
            // reject a full recovery mid-replay (the live memtable swaps
            // normally afterwards)
            let recovered_cap = opts.memtable_size.saturating_mul(2);
            let mut frozen_guard = frozen_memtables.write();
            let mut live: Option<Arc<Memtable>> = None;
            let last_idx = files.len().saturating_sub(1);
            for (idx, file) in files.iter().enumerate() {
                let mt = Arc::new(Memtable::new(file.memtable_id, recovered_cap));
                for batch in &file.batches {
                    for op in batch {
                        let (key, val) = match op {
                            | WalOp::Put { ns, ts, key, value } => (
                                KeyBytes::new(*ns, key.clone(), *ts),
                                ValueBytes::new(*ns, value.clone()),
                            ),
                            | WalOp::Delete { ns, ts, key } => (
                                KeyBytes::new(*ns, key.clone(), *ts),
                                ValueBytes::new_tombstone(*ns),
                            ),
                        };
                        // replay through the normal write entry point; the
                        // enlarged cap means a full batch always fits, but
                        // keep making progress even if it doesn't
                        let mut remaining: &[(KeyBytes, ValueBytes)] = &[(key, val)];
                        loop {
                            match mt.put_batch(remaining) {
                                | Ok(w) if w == remaining.len() => break,
                                | Ok(w) => remaining = &remaining[w..],
                                | Err(MemtableError::MemtableIsFrozen) => {
                                    // cannot happen pre-freeze; defensive
                                    break;
                                },
                                | Err(e) => {
                                    return Err(CesiumError::MemtableError(e));
                                },
                            }
                        }
                    }
                }
                if idx != last_idx {
                    mt.freeze();
                    frozen_guard.push(mt);
                } else {
                    live = Some(mt);
                }
            }
            drop(frozen_guard);

            tracing::info!(
                swept_files = stats.swept_files,
                replayed_files = stats.replayed_files,
                quarantined = stats.quarantined_files,
                ops = stats.ops,
                high = stats.high,
                live_id = stats.live_memtable_id,
                next_id = stats.next_memtable_id,
                "WAL recovery complete"
            );

            let live_id = stats.live_memtable_id;
            let live = match live {
                | Some(mt) => mt,
                | None => {
                    if live_id == 0 {
                        // fresh database: normal cap
                        Arc::new(Memtable::new(0, opts.memtable_size))
                    } else {
                        // empty WAL dir with a nonzero HIGHWATER: live id =
                        // high
                        Arc::new(Memtable::new(live_id, opts.memtable_size))
                    }
                },
            };

            let manager = match WalManager::open(
                wal_dir,
                WalOptions {
                    sync_mode: opts.wal_sync_mode,
                    fsync_interval: opts.wal_fsync_interval,
                    segment_size: opts.wal_segment_size,
                    buffer_bytes: opts.wal_buffer_bytes,
                },
                lock,
                live_id,
                stats.resume_active,
            ) {
                | Ok(v) => v,
                | Err(e) => return Err(e),
            };
            (Some(Arc::new(manager)), live)
        } else {
            (None, Arc::new(Memtable::new(0, opts.memtable_size)))
        };

        // Spawn background flusher thread if we have a base_path
        let sweeper = Arc::new(FlushSweeper::new());
        let seal_lock = Arc::new(Mutex::new(()));
        let flusher_thread = if let Some(ref path) = base_path {
            let frozen_clone = Arc::clone(&frozen_memtables);
            let version_mgr_clone = Arc::clone(&version_manager);
            let manifest_clone = manifest.clone();
            let shutdown_clone = Arc::clone(&shutdown);
            let fatal_clone = Arc::clone(&flush_fatal);
            let path_clone = Arc::clone(path);
            let flush_rx = flush_rx.clone();
            let registry_clone = registry.clone();
            let sweeper_clone = Arc::clone(&sweeper);
            let wal_clone = wal.clone();
            let seal_lock_clone = Arc::clone(&seal_lock);

            Some(spawn(move || {
                become_background_thread();
                let env = FlushEnv {
                    frozen: frozen_clone,
                    version_manager: version_mgr_clone,
                    manifest: manifest_clone,
                    base_path: path_clone,
                    registry: registry_clone,
                    sweeper: sweeper_clone,
                    wal: wal_clone,
                    fatal: fatal_clone,
                    seal_lock: seal_lock_clone,
                };
                Self::background_flusher(env, shutdown_clone, flush_rx);
            }))
        } else {
            None
        };

        // IO-X sweeper thread: RECLAIM-ONLY. Joins in shutdown()/Drop
        // alongside the flusher.
        let sweeper_thread = if base_path.is_some() {
            Some(sweeper.spawn(wal.clone(), Arc::clone(&shutdown)))
        } else {
            None
        };

        Ok(Self {
            curr_memtable: RwLock::new(initial_memtable),
            frozen_memtables,
            version_manager,
            manifest,
            num_memtable_limit: opts.num_memtable_limit,
            memtable_size: opts.memtable_size,
            base_path: base_path.clone(),
            shutdown,
            flusher_thread,
            sweeper_thread,
            flush_notify_tx: if base_path.is_some() {
                Some(flush_tx)
            } else {
                None
            },
            wal,
            dir_lock,
            flush_fatal: Arc::clone(&flush_fatal),
            closed: Arc::new(AtomicBool::new(false)),
            sweeper,
            registry,
            seal_lock,
        })
    }

    /// Background thread that flushes frozen memtables to disk via the
    /// seal (§16 — the ONE flush lifecycle: create pair → tree fsync →
    /// manifest commit_burst → version → reclaim signal → register →
    /// cleanup → notify).
    fn background_flusher(env: FlushEnv, shutdown: Arc<AtomicBool>, _flush_rx: Receiver<()>) {
        while !shutdown.load(Ordering::Relaxed) {
            let frozen_count = env.frozen.read().len();
            if frozen_count == 0 {
                sleep(Duration::from_millis(10));
                continue;
            }
            // Drain everything sealable this iteration, under the seal
            // lock (R9-4 — sync()/shutdown seal cannot double-seal). A
            // poisoned manifest terminates the seal loop with the fatal
            // flag set — the frozen queue grows, writers surface the error,
            // shutdown reports it (R7-5: poisoning is a fatal, observable
            // state; fail-fast retries would spin the queue forever).
            let _seal_guard = env.seal_lock.lock();
            loop {
                if env.fatal.load(Ordering::Acquire) {
                    break;
                }
                let memtable_to_seal = {
                    let frozen = env.frozen.read();
                    if frozen.is_empty() {
                        break;
                    }
                    frozen[0].clone()
                };
                match seal_memtable(&env, Arc::clone(&memtable_to_seal)) {
                    | Ok(()) => {},
                    | Err(SealError::Fatal(e)) => {
                        tracing::error!(
                            error = ?e,
                            "manifest poisoned; flusher stops sealing — writes will fail fast, shutdown surfaces this"
                        );
                        env.fatal.store(true, Ordering::Release);
                        break;
                    },
                    | Err(SealError::Transient(e)) => {
                        // leave the memtable queued; retry after a backstop
                        tracing::error!(
                            error = ?e,
                            memtable_id = memtable_to_seal.id(),
                            "seal failed transiently; retrying"
                        );
                        sleep(Duration::from_millis(20));
                        break;
                    },
                }
            }
        }
    }

    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn current_memtable(&self) -> Arc<Memtable> {
        self.curr_memtable.read().clone()
    }

    /// The compaction-driven L0 stop rail is gone (compaction is being
    /// redesigned): the only writer gate left is frozen-memtable capacity.
    pub fn should_stall_writes(&self) -> bool {
        false
    }

    /// Returns a snapshot of frozen memtables for scanning.
    ///
    /// Returns a clone of the frozen memtables vector, allowing callers to
    /// iterate over them without holding the lock.
    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn frozen_memtables_for_scan(&self) -> Vec<Arc<Memtable>> {
        self.frozen_memtables.read().clone()
    }

    /// Searches frozen memtables for a key (newest to oldest).
    ///
    /// Returns the value if found, respecting tombstones.
    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn get_from_frozen(&self, key: &KeyBytes) -> Option<ValueBytes> {
        let frozen = self.frozen_memtables.read();

        // Search from newest (end) to oldest (front)
        for memtable in frozen.iter().rev() {
            if let Some(val) = memtable.get(key) {
                return Some(val);
            }
        }
        None
    }

    /// Returns the number of frozen memtables
    pub fn frozen_count(&self) -> usize {
        self.frozen_memtables.read().len()
    }

    /// Returns a clone of the frozen-memtables Arc so callers can access the
    /// queue without locking the outer `DbStorageState`.
    pub fn frozen_memtables_arc(&self) -> Arc<RwLock<Vec<Arc<Memtable>>>> {
        Arc::clone(&self.frozen_memtables)
    }

    /// Returns the maximum number of frozen memtables before writes stall
    pub fn memtable_limit(&self) -> u64 {
        self.num_memtable_limit
    }

    /// True once the manifest writer poisoned itself and the flusher stopped
    /// sealing (writers surface a storage error — §15.3).
    pub fn flush_fatal(&self) -> bool {
        self.flush_fatal.load(Ordering::Acquire)
    }

    /// True once shutdown() began (R11-4): stall waits exit with an error.
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// This generates a new memtable and swaps the existing one.
    ///
    /// The old memtable is frozen and added to the queue. The background
    /// flusher thread will write it to disk when the queue exceeds the limit.
    #[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
    pub fn new_memtable(&mut self) {
        let next_id = self.curr_memtable.read().clone().id() + 1;
        let new_table = RwLock::new(Arc::new(Memtable::new(next_id, self.memtable_size)));

        // Freeze current memtable and add to frozen queue
        let frozen_memtable = self.curr_memtable.read().clone();
        frozen_memtable.freeze();
        self.frozen_memtables.write().push(frozen_memtable);

        self.curr_memtable = new_table;

        // WAL rotation request: flag only — the committer
        // performs the file switch at its next group boundary. Non-blocking.
        if let Some(ref wal) = self.wal {
            wal.request_rotate(next_id);
        }

        // Wake the background flusher if it's sleeping
        if let Some(ref tx) = self.flush_notify_tx {
            let _ = tx.try_send(());
        }
    }

    /// Returns version statistics (L0 segments, total size, etc.)
    pub fn version_stats(&self) -> VersionStats {
        self.version_manager.stats()
    }

    /// Performs an orderly shutdown of the database storage layer.
    ///
    /// 1. Freezes the current memtable (WAL rotation tail closes)
    /// 2. Drains the WAL committer
    /// 3. Joins flusher + sweeper
    /// 4. WAL off: seals every frozen memtable — with WAL off a memtable's only
    ///    durability is its flush, so the seal completes a flush already owed
    ///    (§16). WAL on: NO seal — the WAL replays every acked write at next
    ///    open; sealing would only create a second recovery copy.
    /// 5. Drops the compaction manager, syncs the manifest (poison-inert).
    pub fn shutdown(&mut self) -> Result<(), CesiumError> {
        // R11-4: the closed flag goes up FIRST so parked writers unblock
        // with an error instead of polling forever while the joins run.
        self.closed.store(true, Ordering::Release);

        // 1. Freeze current memtable FIRST: this sets the final WAL rotation
        // flag so the committer's drain closes the tail
        // file for the last generation.
        self.new_memtable();

        // 2. Drain the WAL committer: pending records written + fsynced +
        // committer joined before anything else.
        // Stranded PerCommit waiters wake with WalError::ShuttingDown.
        if let Some(ref wal) = self.wal {
            wal.shutdown_and_join();
        }

        // 3. Signal shutdown so the flusher stops, then join. The sweeper
        // joins after it: it drains every enqueued job (reclaim) before
        // exiting.
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(handle) = self.flusher_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.sweeper_thread.take() {
            let _ = handle.join();
        }

        // 4. The WAL-off shutdown seal (§16/R5-2): self-contained (tree
        // fsync + commit_burst under the writer lock), needs neither the
        // sweeper nor the WAL committer — both are down.
        let wal_on = self.wal.is_some();
        if !wal_on {
            match self.seal_all_frozen() {
                | Ok(()) => {},
                | Err(e) => {
                    error!(error = ?e, "shutdown seal failed (WAL off)");
                    return Err(e);
                },
            }
        }

        // 6. Sync manifest to ensure all edits are persisted. Poison-inert
        // (§15.3): a poisoned writer syncs nothing and fails fast.
        if let Some(ref manifest) = self.manifest {
            match manifest.lock().sync() {
                | Ok(()) => {},
                | Err(e) => {
                    error!(error = ?e, "Failed to sync manifest during shutdown");
                    return Err(CesiumError::ManifestError(e));
                },
            }
        }
        if self.flush_fatal.load(Ordering::Acquire) {
            error!("shutdown found a poisoned manifest; flusher stopped sealing");
            return Err(CesiumError::ManifestError(ManifestError::Poisoned));
        }

        Ok(())
    }

    /// Syncs all data to disk by freezing the current memtable and sealing
    /// all frozen memtables through the one flush lifecycle (§16).
    pub fn sync(&mut self) -> Result<(), CesiumError> {
        // Freeze current memtable to ensure all in-memory data gets flushed
        self.new_memtable();

        match self.seal_all_frozen() {
            | Ok(()) => {},
            | Err(e) => return Err(e),
        }

        // Sync manifest to ensure all version edits are persisted
        if let Some(ref manifest) = self.manifest {
            match manifest.lock().sync() {
                | Ok(()) => {},
                | Err(e) => {
                    error!(error = ?e, "Failed to sync manifest during sync()");
                    return Err(CesiumError::ManifestError(e));
                },
            }
        }

        Ok(())
    }

    /// Seals every frozen memtable through [`seal_memtable`] (the shutdown
    /// and sync() path). A poisoned manifest terminates with a fatal error.
    fn seal_all_frozen(&mut self) -> Result<(), CesiumError> {
        let base_path = match &self.base_path {
            | Some(p) => p.clone(),
            | None => return Ok(()),
        };
        // R9-9: the REAL sweeper (WAL generations of sync()-sealed
        // memtables are reclaimed — HIGHWATER advances) and the REAL
        // registry (sync-path segments register — U6 parity at open).
        let env = FlushEnv {
            frozen: Arc::clone(&self.frozen_memtables),
            version_manager: Arc::clone(&self.version_manager),
            manifest: self.manifest.clone(),
            base_path,
            registry: self.registry.clone(),
            sweeper: Arc::clone(&self.sweeper),
            wal: self.wal.clone(),
            fatal: Arc::clone(&self.flush_fatal),
            seal_lock: Arc::clone(&self.seal_lock),
        };
        // R9-4: exclude the flusher while this drain runs.
        let _seal_guard = env.seal_lock.lock();
        loop {
            if env.fatal.load(Ordering::Acquire) {
                error!("seal drain aborted: the manifest writer is poisoned");
                return Err(CesiumError::ManifestError(ManifestError::Poisoned));
            }
            let memtable = {
                let frozen = env.frozen.read();
                if frozen.is_empty() {
                    break;
                }
                frozen[0].clone()
            };
            match seal_memtable(&env, memtable) {
                | Ok(()) => {},
                | Err(SealError::Fatal(e)) => {
                    env.fatal.store(true, Ordering::Release);
                    error!(
                        error = ?e,
                        "seal failed fatally; flusher marked fatal and the manifest error surfaces"
                    );
                    return Err(CesiumError::ManifestError(e));
                },
                | Err(SealError::Transient(e)) => {
                    error!(
                        error = ?e,
                        "seal failed transiently on the sync/shutdown path; surfacing as an io error"
                    );
                    return Err(CesiumError::FsError(FsError::IoError(Error::other(
                        format!("seal failed: {e}"),
                    ))));
                },
            }
        }
        Ok(())
    }
}

/// Everything the seal needs, shared by the flusher thread and the
/// sync()/shutdown seal paths (§16: one flush, one lifecycle). `seal_lock`
/// serializes the two callers (R9-4): the flusher does not hold the state
/// mutex, so without it a user sync() during active flushing double-seals
/// the same memtable at two ids.
struct FlushEnv {
    frozen: Arc<RwLock<Vec<Arc<Memtable>>>>,
    version_manager: Arc<VersionManager>,
    manifest: Option<Arc<Mutex<ManifestWriter>>>,
    base_path: Arc<PathBuf>,
    registry: Option<Arc<SegmentRegistry>>,
    sweeper: Arc<FlushSweeper>,
    wal: Option<Arc<WalManager>>,
    fatal: Arc<AtomicBool>,
    seal_lock: Arc<Mutex<()>>,
}

enum SealError {
    /// poisoned manifest (or anything unrecoverable): stop sealing
    Fatal(ManifestError),
    /// retryable (device hiccup): the memtable stays queued
    Transient(SegmentError),
}

/// The seal (§16, A5): the ONE flush lifecycle, run for a background flush,
/// a sync()-triggered flush, and the WAL-off shutdown seal alike:
///
/// 1. empty-memtable guard (exists once, here — R1-14);
/// 2. create the segment pair;
/// 3. segment-tree fsync — the seal OWNS it (R7-4), gated on the WAL's attest
///    requirement (the Off-tier skip is unchanged);
/// 4. manifest add via `commit_burst` (one sync, truncating containment —
///    R5-8's rollback: on ANY failure the created pair is self-deleted);
/// 5. one atomic version update;
/// 6. the sweeper's reclaim signal — ONLY after the burst is durable, so
///    reclaim can never precede durability (R3-7);
/// 7. registry register → cleanup-eligible.
///
/// Flush counters book on seal success only (R2-4 — record_flush is called
/// inside flush_memtable, which the retry re-runs at a new id, so a failed
/// attempt never books).
fn seal_memtable(env: &FlushEnv, memtable: Arc<Memtable>) -> Result<(), SealError> {
    // An empty memtable must not become a segment: an empty flush registers
    // a degenerate ["",""] key range that poisons compaction hull planning
    // and point-lookup pruning. Drop it (the §15.4 rule, flush producer).
    if memtable.size() == 0 {
        let mut frozen = env.frozen.write();
        if !frozen.is_empty() && Arc::ptr_eq(&frozen[0], &memtable) {
            frozen.remove(0);
        }
        return Ok(());
    }

    let segment_id = env.version_manager.next_segment_id();
    let segment_path = env.base_path.join("segments").join(segment_id.to_string());

    // 2. create the pair. A failure here leaves a PARTIAL dir on disk
    // (R9-10) — self-delete before returning, or the retry at a new id
    // resurrects R1-4's orphan factory one step earlier than the other
    // rollback sites.
    let (segment, min_key, max_key) =
        match flush_memtable(memtable.clone(), segment_path.clone(), segment_id) {
            | Ok(v) => v,
            | Err(e) => {
                // R10-6: partially written device bytes book before the
                // self-delete (the on-disk pair is incomplete, but the IO
                // happened).
                let partial_bytes = match segment_path.join(segment_id.to_string()).metadata() {
                    | Ok(m) => m.len(),
                    | Err(_) => 0,
                };
                record_shadow(ShadowProducer::Flush, partial_bytes);
                let _ = remove_dir_all(&segment_path);
                error!(
                    segment_id,
                    error = ?e,
                    "flush failed while creating the segment pair; self-deleting the partial dir"
                );
                return Err(SealError::Transient(e));
            },
        };

    // 3. tree fsync — the seal owns it; only when a WAL exists and attests
    if let Some(ref wal) = env.wal &&
        wal.flush_attest_required() &&
        let Err(e) = fsync_segment_tree(&segment_path, wal.io())
    {
        // rollback (R5-8): the pair is a shadow — book its bytes
        // (R10-6: this path booked nothing) and self-delete.
        record_shadow(ShadowProducer::Flush, segment.size_in_bytes());
        let _ = remove_dir_all(&segment_path);
        error!(
            segment_id,
            error = ?e,
            "segment-tree fsync failed; rolling back the created pair"
        );
        return Err(SealError::Transient(SegmentError::IoError(e)));
    }

    // 4. manifest add via commit_burst (one sync under one lock)
    let key_range = KeyRange::new(min_key.clone(), max_key.clone(), segment_id);
    if let Some(ref manifest_writer) = env.manifest {
        let edit = VersionEdit::AddL0Segment {
            segment_id,
            key_range: (min_key, max_key),
            size: segment.size_in_bytes(),
        };
        if let Err(e) = manifest_writer.lock().commit_burst(from_ref(&edit)) {
            // rollback (R5-8): self-delete the created pair and book its
            // bytes to shadow under the flush tag (R6-4c); the retry
            // re-runs the seal at a new id ONLY while the writer is
            // unpoisoned — a poisoned writer is the fatal path.
            record_shadow(ShadowProducer::Flush, segment.size_in_bytes());
            let _ = remove_dir_all(&segment_path);
            return match e {
                | ManifestError::Poisoned => Err(SealError::Fatal(e)),
                | other => Err(SealError::Transient(SegmentError::IoError(Error::other(
                    other.to_string(),
                )))),
            };
        }
    }

    // 5. one atomic version update
    env.version_manager.update(|version| {
        version.add_to_l0(segment.clone(), key_range);
    });

    // 6. reclaim signal — post-commit only (R3-7/R7-4)
    env.sweeper.enqueue(memtable.id(), segment_path.clone());

    // R9-12/R2-4: flush counters book on SEAL SUCCESS only — the historical
    // site was inside flush_memtable, before the tree-fsync and commit_burst
    // failure points (rolled-back seals booked, and re-booked on retry).
    // The durability decision (burst + version) is done; registration is
    // bookkeeping.
    record_flush(segment.size_in_bytes());

    // 7. register → cleanup-eligible
    if let Some(ref reg) = env.registry {
        reg.register(segment, segment_path.clone());
        let (deleted, bytes_freed) = reg.cleanup();
        if deleted > 0 {
            tracing::info!(
                segments_deleted = deleted,
                bytes_freed = bytes_freed,
                "Cleaned up obsolete segments after flush"
            );
        }
    }

    // Only remove if this memtable is still at the front (another thread
    // may have already removed it)
    let mut frozen = env.frozen.write();
    if !frozen.is_empty() && Arc::ptr_eq(&frozen[0], &memtable) {
        frozen.remove(0);
    }

    tracing::info!(
        segment_id = segment_id,
        memtable_id = memtable.id(),
        "Sealed memtable to L0 Segment"
    );

    Ok(())
}

impl Drop for DbStorageState {
    fn drop(&mut self) {
        // WAL first: signal + join the committer, then
        // the LOCK file drops (flock released) only after the committer is
        // gone. Idempotent when shutdown() already ran.
        if let Some(ref wal) = self.wal {
            wal.shutdown_and_join();
        }

        // Signal shutdown to flusher
        self.shutdown.store(true, Ordering::Relaxed);

        // Wait for flusher thread to exit, then the sweeper (it drains its
        // queue before exiting — everything durable before exit)
        if let Some(handle) = self.flusher_thread.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.sweeper_thread.take() {
            let _ = handle.join();
        }
    }
}
/// Quarantine grace window (A9/D5): quarantined dirs are deleted at a later
/// CLEAN open only after this many hours in quarantine. Deletion under a
/// degraded replay destroys recovery material, so a persistently-degraded
/// deployment grows quarantine by construction — the cost is bounded,
/// visible disk growth surfaced in `orphan_dirs`/`orphan_bytes`.
const ORPHAN_GRACE_HOURS: u64 = 48;

/// Every surviving segment dir: `segments/*` and `L*/segments/*`.
fn segment_dirs(base_path: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = read_dir(base_path.join("segments")) {
        for e in entries.flatten() {
            if e.path().is_dir() {
                out.push(e.path());
            }
        }
    }
    for level in 1..=7u8 {
        let dir = base_path.join(format!("L{level}")).join("segments");
        if let Ok(entries) = read_dir(&dir) {
            for e in entries.flatten() {
                if e.path().is_dir() {
                    out.push(e.path());
                }
            }
        }
    }
    out
}

/// Block-truth size of a directory tree: Σ `st_blocks * 512` over its files
/// (R6-14: quarantined dirs are not open Segments — `size_in_bytes` is
/// unavailable, and `st_size` lies on sparse preallocations).
#[cfg(unix)]
fn dir_block_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                total += dir_block_bytes(&p);
            } else if let Ok(m) = metadata(&p) {
                total += m.blocks() * 512;
            }
        }
    }
    total
}

/// Windows fallback: no `st_blocks` — byte length is the best available
/// census (preallocation is a no-op on this platform, so `st_size` does not
/// lie the way sparse unix preallocations can).
#[cfg(not(unix))]
fn dir_block_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                total += dir_block_bytes(&p);
            } else if let Ok(m) = metadata(&p) {
                total += m.len();
            }
        }
    }
    total
}

/// The open-time orphan sweep (A9/D5, supersedes the WAL-gated M2c sweep):
///
/// 1. AGE: at a CLEAN open, quarantined dirs whose hour prefix is older than
///    [`ORPHAN_GRACE_HOURS`] are deleted (recovery material is only destroyed
///    by a healthy open). Aged entries must parse `<unix_hours>-<id>` (R7-11);
///    non-parsing entries are left alone and counted.
/// 2. CENSUS: every quarantined dir counts into `orphan_dirs`/`orphan_bytes`
///    (block truth) — the operator alarm is the orphan_bytes slope.
/// 3. QUARANTINE: under ANY replay quality, every unreferenced segment dir
///    renames into `orphans/<unix_hours>-<id>.<n>` — the name is
///    collision-uniquified (R5-6), and a rename failure is a HARD open error:
///    warn-and-continue is exactly how a collidable stale dir survives in
///    place.
///
/// Returns the swept ids (for segment-id init) and the census.
fn orphan_sweep(
    base_path: &Path,
    version_manager: &VersionManager,
    replay_clean: bool,
) -> Result<SweepResult, CesiumError> {
    let orphans_dir = base_path.join("orphans");
    match create_dir_all(&orphans_dir).map_err(|e| CesiumError::FsError(FsError::IoError(e))) {
        | Ok(()) => {},
        | Err(e) => return Err(e),
    }

    let now_hours = match SystemTime::now().duration_since(UNIX_EPOCH) {
        | Ok(d) => d.as_secs() / 3600,
        | Err(_) => 0,
    };
    let min_parseable = |name: &str| -> Option<(u64, u64)> {
        // `<unix_hours>-<id>` or `<unix_hours>-<id>.<n>` (old plain `<id>`
        // entries are tolerated with hour = now, never aged)
        let (h, rest) = match name.split_once('-') {
            | Some(v) => v,
            | None => return None,
        };
        let hours = match h.parse::<u64>() {
            | Ok(v) => v,
            | Err(_) => return None,
        };
        let id_head = match rest.split('.').next() {
            | Some(v) => v,
            | None => return None,
        };
        let id = match id_head.parse::<u64>() {
            | Ok(v) => v,
            | Err(_) => return None,
        };
        Some((hours, id))
    };

    // 1. aging deletion — only a healthy open may destroy recovery material
    let mut deleted = 0usize;
    let mut orphan_ids: Vec<u64> = Vec::new();
    let mut orphan_dirs_count = 0u64;
    let mut orphan_bytes = 0u64;
    if let Ok(entries) = read_dir(&orphans_dir) {
        for e in entries.flatten() {
            let path = e.path();
            if !path.is_dir() {
                continue;
            }
            let name = e.file_name().to_string_lossy().to_string();
            let (hours, id) = match min_parseable(&name) {
                | Some(v) => v,
                | None => {
                    orphan_dirs_count += 1;
                    orphan_bytes += dir_block_bytes(&path);
                    continue;
                },
            };
            if replay_clean && now_hours.saturating_sub(hours) > ORPHAN_GRACE_HOURS {
                match remove_dir_all(&path) {
                    | Ok(()) => {
                        deleted += 1;
                        continue;
                    },
                    | Err(err) => {
                        tracing::warn!(dir = %path.display(), error = ?err, "orphan aging deletion failed; keeping entry");
                    },
                }
            }
            orphan_ids.push(id);
            orphan_dirs_count += 1;
            orphan_bytes += dir_block_bytes(&path);
        }
    }

    // 2. census + persist (record_orphans sets both counters atomically)
    record_orphans(orphan_dirs_count, orphan_bytes);
    if deleted > 0 {
        tracing::info!(deleted, "orphan aging deletion complete (clean replay)");
    }

    // 3. quarantine every unreferenced segment dir
    let version = version_manager.current();
    let mut referenced: HashSet<u64> = HashSet::new();
    for range in &version.key_ranges {
        referenced.insert(range.segment_id);
    }

    let mut swept = 0usize;
    let mut surviving_max: u64 = 0;
    for dir in segment_dirs(base_path) {
        let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Ok(id) = name.parse::<u64>() else {
            continue;
        };
        surviving_max = surviving_max.max(id);
        if referenced.contains(&id) {
            continue;
        }
        // collision-uniquified destination (R5-6): never silently skip
        let mut dest = orphans_dir.join(format!("{now_hours}-{id}"));
        let mut n = 0u32;
        while dest.exists() {
            n += 1;
            dest = orphans_dir.join(format!("{now_hours}-{id}.{n}"));
        }
        match rename(&dir, &dest).map_err(|e| {
            CesiumError::InitializationError(format!(
                "orphan sweep: failed to quarantine {} (open refused — \
                 a collidable stale dir must never survive in place): {e}",
                dir.display()
            ))
        }) {
            | Ok(()) => {},
            | Err(e) => return Err(e),
        }
        swept += 1;
        orphan_ids.push(id);
        orphan_dirs_count += 1;
        orphan_bytes += dir_block_bytes(&dest);
    }
    record_orphans(orphan_dirs_count, orphan_bytes);
    if swept > 0 {
        let _ = File::open(&orphans_dir).and_then(|f| f.sync_all());
        tracing::info!(swept, clean = replay_clean, "orphan sweep complete");
    }

    Ok(SweepResult {
        swept,
        deleted,
        orphan_ids,
        surviving_max,
    })
}

struct SweepResult {
    #[allow(dead_code)]
    swept: usize,
    #[allow(dead_code)]
    deleted: usize,
    /// ids parsed from quarantined names — id-init takes the max (R7-11)
    orphan_ids: Vec<u64>,
    #[allow(dead_code)]
    surviving_max: u64,
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use crate::{
        db::state::DbStorageBuilder,
        encoding::keypair::{
            DEFAULT_NS,
            KeyBytes,
            ValueBytes,
        },
    };

    #[test]
    fn test_new_memtable() {
        let state = DbStorageBuilder::default().build().unwrap();

        assert!(state.lock().frozen_memtables.read().is_empty());

        state.lock().new_memtable();
    }

    #[test]
    fn test_memtable_swap() {
        let state = DbStorageBuilder::default().build().unwrap();

        let initial_id = state.lock().current_memtable().id();
        assert_eq!(initial_id, 0, "initial memtable should have id 0");

        // swap to new memtable
        state.lock().new_memtable();

        let new_id = state.lock().current_memtable().id();
        assert_eq!(new_id, 1, "new memtable should have id 1");

        // frozen memtables should contain the old one
        let frozen = state.lock().frozen_memtables.read().clone();
        assert_eq!(frozen.len(), 1, "should have 1 frozen memtable");
        assert_eq!(frozen[0].id(), 0, "frozen memtable should have id 0");
    }

    #[test]
    fn test_multiple_memtable_swaps() {
        let state = DbStorageBuilder::default().build().unwrap();

        const NUM_SWAPS: u64 = 5;

        for i in 0..NUM_SWAPS {
            let current_id = state.lock().current_memtable().id();
            assert_eq!(current_id, i);

            state.lock().new_memtable();

            let new_id = state.lock().current_memtable().id();
            assert_eq!(new_id, i + 1);
        }

        // verify all old memtables are frozen
        let frozen = state.lock().frozen_memtables.read().clone();
        assert_eq!(frozen.len(), NUM_SWAPS as usize);

        // verify frozen memtables have correct ids
        for (idx, memtable) in frozen.iter().enumerate() {
            assert_eq!(memtable.id(), idx as u64);
        }
    }

    #[test]
    fn test_current_memtable_returns_same_instance() {
        let state = DbStorageBuilder::default().build().unwrap();

        let mt1 = state.lock().current_memtable();
        let mt2 = state.lock().current_memtable();

        // should return the same Arc instance
        assert_eq!(mt1.id(), mt2.id());
    }

    #[test]
    fn test_frozen_memtables_preserve_data() {
        let state = DbStorageBuilder::default().build().unwrap();

        // write data to first memtable
        let key = KeyBytes::new(DEFAULT_NS, Bytes::from("test-key"), 1000);
        let val = ValueBytes::new(DEFAULT_NS, Bytes::from("test-value"));
        {
            let current = state.lock().current_memtable();
            assert!(current.put(key.clone(), val.clone()).is_ok());
        }

        // swap to new memtable
        state.lock().new_memtable();

        // verify data is still accessible in frozen memtable
        let frozen = state.lock().frozen_memtables.read().clone();
        assert_eq!(frozen.len(), 1);

        let retrieved = frozen[0].get(&key);
        assert!(
            retrieved.is_some(),
            "data should be preserved in frozen memtable"
        );
        assert_eq!(retrieved.unwrap().as_bytes(), val.as_bytes());
    }

    #[test]
    fn test_storage_builder_custom_config() {
        let custom_block_size = 8192;
        let custom_segment_size = 16384;
        let custom_memtable_limit = 8;

        let state = DbStorageBuilder::new()
            .num_memtable_limit(custom_memtable_limit)
            .build()
            .unwrap();
        let _ = custom_block_size;
        let _ = custom_segment_size;

        // verify state is created successfully
        let current = state.lock().current_memtable();
        assert_eq!(current.id(), 0);
    }

    #[test]
    fn test_storage_builder_chain() {
        let state = DbStorageBuilder::new()
            .num_memtable_limit(6)
            .build()
            .unwrap();

        assert_eq!(state.lock().current_memtable().id(), 0);
    }

    #[test]
    fn test_memtable_id_monotonic_increase() {
        let state = DbStorageBuilder::default().build().unwrap();

        let mut prev_id = 0;
        for _ in 0..10 {
            state.lock().new_memtable();
            let current_id = state.lock().current_memtable().id();
            assert!(
                current_id > prev_id,
                "memtable ids should monotonically increase"
            );
            prev_id = current_id;
        }
    }
}
