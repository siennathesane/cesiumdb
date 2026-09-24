// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Write-ahead log manager.
//!
//! Architecture: writers append pre-serialized records into a pending buffer
//! under one short-held mutex (memcpy + vec push only); a single committer
//! thread owns **all** file I/O with the active file held in *its own local
//! state* — the producer lock is never held across I/O — and publishes
//! `written_lsn` (bytes handed to the OS) and `durable_lsn` (bytes
//! fdatasynced). Writers wait on the watermark matching their sync mode
//!:
//!
//! | Mode | `Ok` means | fsync |
//! |---|---|---|
//! | `Group` (default) | `lsn ≤ written_lsn` | ≥ every `fsync_interval` (time-checked per loop; never starves under load) |
//! | `PerCommit` | `lsn ≤ durable_lsn` | every group |
//! | `Off` | queued | rotation / shutdown only |
//!
//! Notify-token protocol (normative): a writer posts the bounded(1)
//! token iff `pending` was empty before its append; the committer consumes
//! the token and takes `pending` in one critical section. Swap+consume and
//! append+post are each atomic under the same mutex, so a wakeup cannot be
//! lost: after the committer's swap either pending was non-empty (records are
//! in staging) or any later append sees an empty pending and posts.
//!
//! Failure policy: a group write/fsync error wakes that group's
//! waiters with `WalError::StickyFailure`, advances no watermark, and sets
//! the sticky failed flag; subsequent appends fail fast; GC still runs.
//!
//! Recovery replays files above the `HIGHWATER` mark (see
//! [`recovery`]); GC unlinks files contiguously after segment
//! durability, never unlinking the generation the committer still holds open.

mod recovery;

use std::{
    collections::BTreeMap,
    fs::{
        File,
        OpenOptions,
    },
    io::{
        self,
        Write,
    },
    path::{
        Path,
        PathBuf,
    },
    sync::{
        Arc,
        atomic::{
            AtomicBool,
            AtomicU64,
            Ordering,
        },
    },
    thread::{
        self,
        JoinHandle,
    },
    time::{
        Duration,
        Instant,
    },
};

use bytes::Bytes;
use crossbeam_channel::{
    Receiver,
    Sender,
    bounded,
};
use parking_lot::{
    Condvar,
    Mutex,
};
pub use recovery::{
    RecoveryFile,
    RecoveryStats,
    recover,
};

use crate::{
    errs::{
        CesiumError,
        WalError,
    },
    wal::format::{
        FILE_HEADER_SIZE,
        FileHeader,
        WalOp,
        encode_batch,
        file_name,
        fragment_record,
        part_file_name,
    },
};

pub mod format;

/// A plain-value snapshot of the WAL telemetry counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalMetricsSnapshot {
    pub appends: u64,
    pub groups: u64,
    pub fsyncs: u64,
    /// average fdatasync latency across all fsyncs (ns); 0 when none
    pub avg_fsync_ns: u64,
    pub bytes_written: u64,
    pub duplicate_crossings: u64,
    pub waiting_writers: u64,
    pub gc_passes: u64,
    pub gc_files_unlinked: u64,
    pub gc_retries: u64,
    pub gc_deferred: u64,
    pub recovered_ops: u64,
    pub recovered_bytes: u64,
    pub corrupt_files: u64,
}

/// Sync modes. Frozen contract:
/// - `Group` (default): `Ok` = bytes handed to the OS via `write()`; the
/// power-loss window is bounded by `fsync_interval` (background fsync is a
/// time-check on every committer loop, so the bound holds under sustained
/// load).
/// - `PerCommit`: `Ok` = bytes `fdatasync`ed.
/// - `Off`: `Ok` = queued for the committer; fsync at rotation/shutdown only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalSyncMode {
    Group,
    PerCommit,
    Off,
}

/// WAL options. Defaults are frozen: Group / 100 ms /
/// 64 MiB segments / 8 MiB pending cap.
#[derive(Debug, Clone)]
pub struct WalOptions {
    pub sync_mode: WalSyncMode,
    pub fsync_interval: Duration,
    pub segment_size: u64,
    pub buffer_bytes: usize,
}

impl Default for WalOptions {
    fn default() -> Self {
        WalOptions {
            sync_mode: WalSyncMode::Group,
            fsync_interval: Duration::from_millis(100),
            segment_size: 64 * 1024 * 1024,
            buffer_bytes: 8 * 1024 * 1024,
        }
    }
}

/// Filesystem operations used by the WAL. Production uses [`RealWalIo`];
/// tests inject faults to drive the I/O-error branches deterministically
///.
pub(crate) trait WalIo: Send + Sync {
    fn open_rw(&self, path: &Path, create: bool) -> io::Result<File>;
    fn open_read(&self, path: &Path) -> io::Result<File>;
    fn remove(&self, path: &Path) -> io::Result<()>;
    fn write_all(&self, file: &mut File, bytes: &[u8]) -> io::Result<()>;
    fn sync_data(&self, file: &File) -> io::Result<()>;
    fn set_len(&self, file: &File, len: u64) -> io::Result<()>;
    fn metadata_len(&self, file: &File) -> io::Result<u64>;
    fn fsync_dir(&self, path: &Path) -> io::Result<()>;
    fn write_highwater(&self, wal_dir: &Path, high: u64) -> Result<(), WalError>;
    fn read_dir_names(&self, dir: &Path) -> io::Result<Vec<String>>;
    /// Creates (or truncates) a `.corrupt` forensics file for writing.
    fn open_corrupt(&self, path: &Path) -> io::Result<File>;
    /// Best-effort rename (quarantine); a failure is logged by the caller.
    fn rename(&self, from: &Path, to: &Path);
}

#[derive(Debug, Default)]
pub(crate) struct RealWalIo;

impl WalIo for RealWalIo {
    fn open_rw(&self, path: &Path, create: bool) -> io::Result<File> {
        OpenOptions::new()
            .write(true)
            .read(true)
            .create(create)
            .truncate(false)
            .open(path)
    }

    fn open_read(&self, path: &Path) -> io::Result<File> {
        OpenOptions::new().read(true).open(path)
    }

    fn remove(&self, path: &Path) -> io::Result<()> {
        std::fs::remove_file(path)
    }

    fn write_all(&self, file: &mut File, bytes: &[u8]) -> io::Result<()> {
        write_all_sync(file, bytes)
    }

    fn sync_data(&self, file: &File) -> io::Result<()> {
        File::sync_data(file)
    }

    fn set_len(&self, file: &File, len: u64) -> io::Result<()> {
        file.set_len(len)
    }

    fn metadata_len(&self, file: &File) -> io::Result<u64> {
        file.metadata().map(|m| m.len())
    }

    fn fsync_dir(&self, path: &Path) -> io::Result<()> {
        fsync_dir(path)
    }

    fn write_highwater(&self, wal_dir: &Path, high: u64) -> Result<(), WalError> {
        write_highwater(wal_dir, high)
    }

    fn read_dir_names(&self, dir: &Path) -> io::Result<Vec<String>> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            // non-UTF-8 names are dropped by design (glob parses
            // &str only)
            out.extend(entry?.file_name().into_string().ok());
        }
        Ok(out)
    }

    fn open_corrupt(&self, path: &Path) -> io::Result<File> {
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
    }

    fn rename(&self, from: &Path, to: &Path) {
        let _ = std::fs::rename(from, to);
    }
}

/// One pending record: a pre-serialized batch routed to the file for
/// `target` (routing invariant P0, every record lands in a
/// file whose id ≥ its tag).
struct PendingRecord {
    target: u64,
    lsn: u64,
    /// unfragmented batch payload; the committer adds fragment framing at
    /// write time (fragmentation depends on the file offset, which only the
    /// committer knows)
    payload: Bytes,
}

struct Core {
    pending: Vec<PendingRecord>,
    pending_bytes: usize,
    /// watermark: bytes handed to the OS
    written_lsn: u64,
    /// watermark: bytes fdatasynced
    durable_lsn: u64,
    /// next lsn to hand out (1-based; 0 means "nothing yet")
    next_lsn: u64,
    /// highest requested rotation target (`new_memtable` sets this; the
    /// committer consumes it at the next group boundary)
    rotate_to: Option<u64>,
    /// set by sync_tail(): force an fsync on the next group
    forced_fsync: bool,
    /// set by the committer's final drain; after this the tail is durable
    closed: bool,
}

impl Core {
    fn covers(&self, lsn: u64, mode: WalSyncMode) -> bool {
        match mode {
            | WalSyncMode::Group | WalSyncMode::Off => self.written_lsn >= lsn,
            | WalSyncMode::PerCommit => self.durable_lsn >= lsn,
        }
    }
}

/// The committer's local file state. Never touched by writers — this is what
/// keeps the producer lock free of I/O.
struct ActiveFile {
    memtable_id: u64,
    part: usize,
    file: File,
    /// logical length (header + records), distinct from the (preallocated)
    /// on-disk length
    logical_len: u64,
}

/// Cumulative counters. All monotone.
#[derive(Debug, Default)]
pub struct WalMetrics {
    pub appends: AtomicU64,
    pub groups: AtomicU64,
    pub fsyncs: AtomicU64,
    pub fsync_ns_total: AtomicU64,
    pub bytes_written: AtomicU64,
    /// duplicate-on-crossing appends
    pub duplicate_crossings: AtomicU64,
    /// writers currently parked on a watermark or backpressure
    pub waiting_writers: AtomicU64,
    pub gc_passes: AtomicU64,
    pub gc_files_unlinked: AtomicU64,
    pub gc_retries: AtomicU64,
    pub gc_deferred: AtomicU64,
    pub recovered_ops: AtomicU64,
    pub recovered_bytes: AtomicU64,
    /// files moved to `.corrupt` quarantine at recovery
    pub corrupt_files: AtomicU64,
}

pub struct WalShared {
    opts: WalOptions,
    wal_dir: PathBuf,
    pub(crate) io: std::sync::Arc<dyn WalIo>,
    core: Mutex<Core>,
    cv: Condvar,
    notify_tx: Sender<()>,
    notify_rx: Receiver<()>,
    shutdown: AtomicBool,
    failed: AtomicBool,
    failure: Mutex<Option<WalError>>,
    pub metrics: WalMetrics,
    /// flushed-but-not-yet-GC'd generations with their segment dirs
    gc_backlog: Mutex<Vec<(u64, PathBuf)>>,
    /// monotone GC high-water; this mutex is held across the whole
    /// HIGHWATER→unlink sequence so HIGHWATER is single-writer end to end
    /// (round-2 review, finding 2)
    gc_state: Mutex<u64>,
    /// the committer's current generation; GC never unlinks a generation
    /// ≥ this (the file may still be open for appends — a tag-N straggler
    /// routed by P0 to the active file would otherwise be lost to an unlink)
    active_generation: AtomicU64,
    /// committer join handle, taken and joined by shutdown_and_join; the
    /// LOCK file drops after that, releasing the flock last
    committer: Mutex<Option<JoinHandle<()>>>,
    /// LOCK file — held for the manager's lifetime
    _lock_file: File,
}

/// An acquired WAL directory lock. Dropping the file releases the flock.
pub struct WalLock {
    pub(crate) file: File,
}

impl WalLock {
    /// Creates + flock(LOCK_EX | LOCK_NB)s `<wal_dir>/LOCK`. Fails cleanly if
    /// another process holds it (two instances on one data
    /// dir would corrupt each other; the WAL makes that catastrophic, so the
    /// lock ships with it).
    pub fn acquire(wal_dir: &Path) -> Result<WalLock, CesiumError> {
        let path = wal_dir.join("LOCK");
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .read(true)
            .open(&path)
            .map_err(|e| {
                CesiumError::InitializationError(format!(
                    "cannot open WAL lock file {}: {e}",
                    path.display()
                ))
            })?;
        use std::os::unix::io::AsRawFd;
        // SAFETY: plain flock on a valid fd; LOCK_NB makes contention a
        // clean failure rather than a hang.
        let r = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if r != 0 {
            let e = io::Error::last_os_error();
            return Err(CesiumError::InitializationError(format!(
                "another process appears to hold the WAL lock {}: {e}",
                path.display()
            )));
        }
        Ok(WalLock { file })
    }
}

/// Handle to the WAL. Cheap to clone; all methods are thread-safe.
#[derive(Clone)]
pub struct WalManager {
    shared: Arc<WalShared>,
}

pub(crate) fn fsync_dir(path: &Path) -> io::Result<()> {
    let d = File::open(path)?;
    d.sync_all()
}

/// Writes `bytes`, looping on short writes and EINTR (write
/// completion rule).
pub(crate) fn write_all_sync<W: Write>(file: &mut W, mut bytes: &[u8]) -> io::Result<()> {
    while !bytes.is_empty() {
        match file.write(bytes) {
            | Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "wal write returned 0",
                ));
            },
            | Ok(n) => bytes = &bytes[n..],
            | Err(e) if e.kind() == io::ErrorKind::Interrupted => {},
            | Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Preallocates `target` bytes: F_PREALLOCATE on macOS,
/// fallocate on Linux; failure is non-fatal (appends still work; ENOSPC then
/// surfaces on write).
fn preallocate(file: &File, target: u64) {
    use std::os::unix::io::AsRawFd;
    #[cfg(target_os = "linux")]
    {
        unsafe {
            let _ = libc::fallocate(file.as_raw_fd(), 0, 0, target as i64);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mut store = libc::fstore_t {
            fst_flags: libc::F_ALLOCATECONTIG,
            fst_posmode: libc::F_PEOFPOSMODE,
            fst_offset: 0,
            fst_length: target as libc::off_t,
            fst_bytesalloc: 0,
        };
        // SAFETY: fcntl with a valid fstore_t pointer.
        let r = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_PREALLOCATE, &mut store) };
        if r != 0 {
            let mut store = libc::fstore_t {
                fst_flags: libc::F_ALLOCATEALL,
                fst_posmode: libc::F_PEOFPOSMODE,
                fst_offset: 0,
                fst_length: target as libc::off_t,
                fst_bytesalloc: 0,
            };
            unsafe {
                let _ = libc::fcntl(file.as_raw_fd(), libc::F_PREALLOCATE, &mut store);
            }
        }
        let _ = file.set_len(target);
    }
}

const HIGHWATER_MAGIC: &[u8; 8] = b"CESIHWM1";
const HIGHWATER_SIZE: usize = 20;

/// Durably advances the HIGHWATER mark: write → fdatasync → fsync dir
///.
pub(super) fn write_highwater(wal_dir: &Path, high: u64) -> Result<(), WalError> {
    let path = wal_dir.join("HIGHWATER");
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&path)?;
    let mut buf = [0u8; HIGHWATER_SIZE];
    buf[0..8].copy_from_slice(HIGHWATER_MAGIC);
    buf[8..16].copy_from_slice(&high.to_le_bytes());
    let crc = crc32c::crc32c(&buf[8..16]);
    buf[16..20].copy_from_slice(&crc.to_le_bytes());
    write_all_sync(&mut file, &buf)?;
    file.sync_data()?;
    fsync_dir(wal_dir)?;
    Ok(())
}

/// Reads HIGHWATER: the **next unlink candidate** — every generation `<`
/// this value is attested durably flushed and reclaimed (/
/// with a +1 shift so that generation 0, the first memtable id, starts
/// GC-eligible). 0 for a missing, short, or CRC-invalid file — replay is
/// always safe, only slower.
pub fn read_highwater(wal_dir: &Path) -> u64 {
    let Ok(data) = std::fs::read(wal_dir.join("HIGHWATER")) else {
        return 0;
    };
    if data.len() < HIGHWATER_SIZE || &data[0..8] != HIGHWATER_MAGIC {
        return 0;
    }
    let high = u64::from_le_bytes(data[8..16].try_into().expect("8 bytes"));
    let crc = u32::from_le_bytes(data[16..20].try_into().expect("4 bytes"));
    if crc32c::crc32c(&data[8..16]) != crc {
        return 0;
    }
    high
}

/// Cheap wall-clock stamp for file headers (forensics only, never ordering).
fn hlc_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::SystemTime::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

impl WalManager {
    /// Reads the HIGHWATER mark (0 when absent/invalid).
    pub fn read_high_water(wal_dir: &Path) -> u64 {
        read_highwater(wal_dir)
    }

    /// Acquires the WAL directory lock.
    pub fn acquire_lock(wal_dir: &Path) -> Result<WalLock, CesiumError> {
        WalLock::acquire(wal_dir)
    }

    /// Creates the manager and spawns the committer thread.
    ///
    /// `active_memtable_id` is the id of the current (live) memtable: the id
    /// recovered from the newest WAL file's parent, `high` when the directory
    /// is empty, or 0 for a fresh database.
    /// `resume` reopens the recovered active file (last part of the newest
    /// parent, already truncated to its last-good offset by recovery) so
    /// "active file = current memtable" survives restarts; `None` starts a
    /// lazy fresh file on the first write.
    pub fn open(
        wal_dir: PathBuf,
        opts: WalOptions,
        lock: WalLock,
        active_memtable_id: u64,
        resume: Option<(PathBuf, u64, usize)>,
    ) -> Result<WalManager, CesiumError> {
        Self::open_with_io(
            wal_dir,
            opts,
            lock,
            active_memtable_id,
            resume,
            std::sync::Arc::new(RealWalIo),
        )
    }

    /// [`Self::open`] with an injected I/O layer (fault injection in tests).
    pub fn open_with_io(
        wal_dir: PathBuf,
        opts: WalOptions,
        lock: WalLock,
        active_memtable_id: u64,
        resume: Option<(PathBuf, u64, usize)>,
        io: std::sync::Arc<dyn WalIo>,
    ) -> Result<WalManager, CesiumError> {
        let (notify_tx, notify_rx) = bounded::<()>(1);

        let initial_gc_next = read_highwater(&wal_dir);
        let shared = Arc::new(WalShared {
            active_generation: AtomicU64::new(active_memtable_id),
            io,
            opts,
            core: Mutex::new(Core {
                pending: Vec::new(),
                pending_bytes: 0,
                written_lsn: 0,
                durable_lsn: 0,
                next_lsn: 1,
                rotate_to: None,
                forced_fsync: false,
                closed: false,
            }),
            cv: Condvar::new(),
            notify_tx,
            notify_rx,
            shutdown: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            failure: Mutex::new(None),
            metrics: WalMetrics::default(),
            gc_backlog: Mutex::new(Vec::new()),
            gc_state: Mutex::new(initial_gc_next),
            committer: Mutex::new(None),
            _lock_file: lock.file,
            wal_dir,
        });

        // reopen the recovered active file (already truncated to valid_end)
        let resume_active = resume.map(|(path, _valid_end, part)| {
            let mut file = shared
                .io
                .open_rw(&path, false)
                .map_err(|e| CesiumError::WalError(WalError::Io(e)))?;
            // recovery already truncated the file to its last-good offset;
            // logical length is the file's (real) length
            let logical_len = shared
                .io
                .metadata_len(&file)
                .map_err(|e| CesiumError::WalError(WalError::Io(e)))?;
            // writes continue at the logical end, not at offset 0 (which
            // would overwrite the header)
            {
                use std::io::{
                    Seek,
                    SeekFrom,
                };
                file.seek(SeekFrom::Start(logical_len))
                    .map_err(|e| CesiumError::WalError(WalError::Io(e)))?;
            }
            Ok::<ActiveFile, CesiumError>(ActiveFile {
                memtable_id: active_memtable_id,
                part,
                file,
                logical_len,
            })
        });
        let resume_active = match resume_active {
            | Some(r) => Some(r?),
            | None => None,
        };

        let shared_for_thread = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("wal-committer".into())
            .spawn(move || {
                Self::committer_loop(shared_for_thread, resume_active, active_memtable_id)
            })
            .map_err(|e| {
                CesiumError::InitializationError(format!("cannot spawn wal committer: {e}"))
            })?;

        *shared.committer.lock() = Some(handle);

        Ok(WalManager { shared })
    }

    /// Appends one logical batch (the whole write batch as `WalOp`s) tagged
    /// for the memtable generation the writer will insert into. Returns `Ok`
    /// only when the mode's watermark covers the record (,
    /// Group failure semantics per
    pub fn append(&self, target_memtable_id: u64, ops: &[WalOp]) -> Result<(), CesiumError> {
        if self.shared.failed.load(Ordering::Acquire) {
            return Err(CesiumError::WalError(WalError::StickyFailure));
        }
        if self.shared.shutdown.load(Ordering::Acquire) {
            return Err(CesiumError::WalError(WalError::ShuttingDown));
        }
        self.shared.metrics.appends.fetch_add(1, Ordering::Relaxed);

        let payload = encode_batch(ops);
        let mode = self.shared.opts.sync_mode;
        let mut core = self.shared.core.lock();

        // backpressure: park while the pending buffer is over the cap
        // (; a parked writer re-enters the append path on wake,
        // re-posting the token via the was-empty check below)
        while core.pending_bytes > self.shared.opts.buffer_bytes {
            if self.shared.failed.load(Ordering::Acquire) {
                return Err(CesiumError::WalError(WalError::StickyFailure));
            }
            if self.shared.shutdown.load(Ordering::Acquire) {
                return Err(CesiumError::WalError(WalError::ShuttingDown));
            }
            self.shared
                .metrics
                .waiting_writers
                .fetch_add(1, Ordering::Relaxed);
            self.shared
                .cv
                .wait_for(&mut core, Duration::from_millis(100));
            self.shared
                .metrics
                .waiting_writers
                .fetch_sub(1, Ordering::Relaxed);
        }
        // shutdown may have fired while parked
        if self.shared.shutdown.load(Ordering::Acquire) {
            return Err(CesiumError::WalError(WalError::ShuttingDown));
        }

        let lsn = core.next_lsn;
        core.next_lsn += 1;
        core.pending_bytes += payload.len();
        core.pending.push(PendingRecord {
            target: target_memtable_id,
            lsn,
            payload,
        });
        // notify-token protocol (— see module docs for the missed-wakeup
        // proof): post iff pending was empty before this append
        if core.pending.len() == 1 {
            let _ = self.shared.notify_tx.try_send(());
        }

        if mode == WalSyncMode::Off || core.covers(lsn, mode) {
            return Ok(());
        }

        // wait for the mode's watermark
        self.shared
            .metrics
            .waiting_writers
            .fetch_add(1, Ordering::Relaxed);
        loop {
            if core.covers(lsn, mode) {
                self.shared
                    .metrics
                    .waiting_writers
                    .fetch_sub(1, Ordering::Relaxed);
                return Ok(());
            }
            if self.shared.failed.load(Ordering::Acquire) {
                self.shared
                    .metrics
                    .waiting_writers
                    .fetch_sub(1, Ordering::Relaxed);
                return Err(CesiumError::WalError(WalError::StickyFailure));
            }
            if self.shared.shutdown.load(Ordering::Acquire) {
                self.shared
                    .metrics
                    .waiting_writers
                    .fetch_sub(1, Ordering::Relaxed);
                return Err(CesiumError::WalError(WalError::ShuttingDown));
            }
            // broadcast on every publish does the real wakeup; the timeout is
            // a liveness backstop
            self.shared
                .cv
                .wait_for(&mut core, Duration::from_millis(50));
        }
    }

    /// Rotation request from `new_memtable`: one flag set
    /// under the core lock; the committer performs the file switch at the
    /// next group boundary. Never blocks on I/O.
    pub fn request_rotate(&self, next_memtable_id: u64) {
        let mut core = self.shared.core.lock();
        let was_empty = core.pending.is_empty();
        core.rotate_to = Some(
            core.rotate_to
                .map_or(next_memtable_id, |r| r.max(next_memtable_id)),
        );
        drop(core);
        // with no pending records the committer must still wake to rotate
        if was_empty {
            let _ = self.shared.notify_tx.try_send(());
        }
    }

    /// Durability barrier: forces an fsync of the tail and
    /// waits until `durable_lsn` covers everything appended before this call.
    /// Cheap (no flush, no rotation) and exact.
    pub fn sync_tail(&self) -> Result<(), CesiumError> {
        if self.shared.failed.load(Ordering::Acquire) {
            return Err(CesiumError::WalError(WalError::StickyFailure));
        }
        let target = {
            let mut core = self.shared.core.lock();
            if core.closed {
                // shutdown drain already fsynced everything written before it
                return Ok(());
            }
            core.forced_fsync = true;
            core.next_lsn - 1
        };
        let _ = self.shared.notify_tx.try_send(());
        let mut core = self.shared.core.lock();
        loop {
            if core.durable_lsn >= target {
                return Ok(());
            }
            if self.shared.failed.load(Ordering::Acquire) {
                return Err(CesiumError::WalError(WalError::StickyFailure));
            }
            if self.shared.shutdown.load(Ordering::Acquire) {
                // the final drain fsyncs everything written before shutdown
                // was requested; if this target predates that, it is covered
                if core.closed && core.durable_lsn >= target {
                    return Ok(());
                }
                return Err(CesiumError::WalError(WalError::ShuttingDown));
            }
            self.shared
                .cv
                .wait_for(&mut core, Duration::from_millis(50));
        }
    }

    /// Signals shutdown: the committer drains pending, processes rotation,
    /// fsyncs the tail, closes, and wakes every waiter. Idempotent;
    /// joining happens in [`Self::shutdown_and_join`].
    pub fn shutdown(&self) {
        self.shared.shutdown.store(true, Ordering::Release);
        let _ = self.shared.notify_tx.try_send(());
        self.shared.cv.notify_all();
    }

    /// `shutdown` + join the committer. State shutdown calls this so the
    /// flock is released only after the committer is gone. Joins
    /// exactly once; later calls are no-ops.
    pub fn shutdown_and_join(&self) {
        self.shutdown();
        let handle = self.shared.committer.lock().take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
        self.shared.cv.notify_all();
    }

    pub fn metrics(&self) -> &WalMetrics {
        &self.shared.metrics
    }

    /// Plain-value snapshot of the telemetry counters (single-pass loads;
    /// counters are monotone so a torn snapshot is still monotone per field).
    pub fn metrics_snapshot(&self) -> WalMetricsSnapshot {
        let m = &self.shared.metrics;
        let fsyncs = m.fsyncs.load(Ordering::Relaxed);
        let fsync_ns = m.fsync_ns_total.load(Ordering::Relaxed);
        WalMetricsSnapshot {
            appends: m.appends.load(Ordering::Relaxed),
            groups: m.groups.load(Ordering::Relaxed),
            fsyncs,
            avg_fsync_ns: if fsyncs > 0 { fsync_ns / fsyncs } else { 0 },
            bytes_written: m.bytes_written.load(Ordering::Relaxed),
            duplicate_crossings: m.duplicate_crossings.load(Ordering::Relaxed),
            waiting_writers: m.waiting_writers.load(Ordering::Relaxed),
            gc_passes: m.gc_passes.load(Ordering::Relaxed),
            gc_files_unlinked: m.gc_files_unlinked.load(Ordering::Relaxed),
            gc_retries: m.gc_retries.load(Ordering::Relaxed),
            gc_deferred: m.gc_deferred.load(Ordering::Relaxed),
            recovered_ops: m.recovered_ops.load(Ordering::Relaxed),
            recovered_bytes: m.recovered_bytes.load(Ordering::Relaxed),
            corrupt_files: m.corrupt_files.load(Ordering::Relaxed),
        }
    }

    pub fn is_failed(&self) -> bool {
        self.shared.failed.load(Ordering::Acquire)
    }

    /// Queues a flushed memtable generation for GC with its segment dir
    /// (the shared helper used by BOTH the background
    /// flusher and `drain_frozen_memtables`). Runs contiguous GC passes.
    /// Never fails a caller: every abort is a logged liveness retry.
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
        let names = self
            .shared
            .io
            .read_dir_names(&self.shared.wal_dir)
            .unwrap_or_default();
        for name in names {
            if let Some((id, _part)) = format::parse_file_name(&name) {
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
    /// `segments/<id>/` + `segments/` (dirent durability). Failure ⇒
    /// liveness: log, retain the WAL file, retry next pass.
    /// 2. contiguity: every generation between gc_next and N must be absent
    /// (already unlinked or never created) before N may be unlinked; N ≥
    /// active generation ⇒ defer (liveness guard: the committer may still
    /// hold the file open for stragglers).
    /// 3. HIGHWATER write + fdatasync + dir fsync — all under the gc mutex
    /// so HIGHWATER is single-writer end to end. Any error ⇒ keep file,
    /// retry (correctness-neutral; replay is idempotent).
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
                        | Err(e) if e.kind() == io::ErrorKind::NotFound => {},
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

    // ------------------------------------------------------------------
    // committer
    // ------------------------------------------------------------------

    fn committer_loop(shared: Arc<WalShared>, mut active: Option<ActiveFile>, mut active_id: u64) {
        let mut last_fsync = Instant::now();
        loop {
            if shared.shutdown.load(Ordering::Acquire) {
                // final drain: one last full group, then close + wake all
                Self::process_group(&shared, &mut active, &mut active_id, true);
                if let Some(af) = active.take() {
                    let _ = shared.io.sync_data(&af.file);
                }
                shared.core.lock().closed = true;
                shared.active_generation.store(u64::MAX, Ordering::Release);
                shared.cv.notify_all();
                return;
            }

            // consume the notify token (bounded(1); extra tokens are folded
            // into this group). Timeout keeps the interval-fsync and shutdown
            // checks running when idle.
            let _ = shared.notify_rx.recv_timeout(Duration::from_millis(20));

            let outcome = Self::process_group(&shared, &mut active, &mut active_id, false);
            // NOTE (measured, 2026-09-24): a 200 µs group-linger window was
            // tried here to aggregate concurrent appends and REDUCED Group
            // throughput 27.1K → 17.2K ops/s (P50 55 → 351 µs) — under
            // sustained load the window is pure added latency; the round
            // trip to the committer, not group size, is the binding cost.
            // Reverted. A leader/follower commit protocol (writers perform
            // the group write themselves, no committer hop) is the fix if
            // Group-mode throughput ever needs to close the gap to Off.
            if outcome.fsynced {
                last_fsync = Instant::now();
            }
            // Group-mode background fsync is a time-check on EVERY iteration
            //: a timeout-tick design would starve under load
            // because the token channel always has a datum while writes are
            // continuous.
            if shared.opts.sync_mode == WalSyncMode::Group &&
                last_fsync.elapsed() >= shared.opts.fsync_interval &&
                Self::fsync_active(&shared, &mut active)
            {
                let mut core = shared.core.lock();
                core.durable_lsn = core.durable_lsn.max(core.written_lsn);
                drop(core);
                shared.cv.notify_all();
                last_fsync = Instant::now();
            }
        }
    }

    fn fsync_active(shared: &Arc<WalShared>, active: &mut Option<ActiveFile>) -> bool {
        let Some(af) = active.as_mut() else {
            // nothing open: nothing to fsync — satisfied
            return true;
        };
        let start = Instant::now();
        let r = shared.io.sync_data(&af.file);
        shared.metrics.fsyncs.fetch_add(1, Ordering::Relaxed);
        shared
            .metrics
            .fsync_ns_total
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        match r {
            | Ok(()) => true,
            | Err(e) => {
                let mut failure = shared.failure.lock();
                if failure.is_none() {
                    *failure = Some(WalError::Io(e));
                }
                drop(failure);
                shared.failed.store(true, Ordering::Release);
                shared.cv.notify_all();
                false
            },
        }
    }

    /// One group: swap pending → staging (short lock), partition by tag,
    /// write old-tag records to the active file, process rotations
    /// (rotation-before-routing, route the rest, publish written,
    /// fsync per mode. `final_drain` forces the fsync and rotation.
    fn process_group(
        shared: &Arc<WalShared>,
        active: &mut Option<ActiveFile>,
        active_id: &mut u64,
        final_drain: bool,
    ) -> GroupOutcome {
        let mut outcome = GroupOutcome::default();

        // 1. swap pending → staging
        let staging: Vec<PendingRecord>;
        let rotate_to: u64;
        let mut force_fsync = final_drain;
        {
            let mut core = shared.core.lock();
            staging = std::mem::take(&mut core.pending);
            core.pending_bytes = 0;
            rotate_to = core.rotate_to.take().unwrap_or(0);
            if core.forced_fsync {
                force_fsync = true;
                core.forced_fsync = false;
            }
        }
        let group_max_lsn = staging.last().map_or(0, |r| r.lsn);
        if staging.is_empty() && rotate_to == 0 && !force_fsync {
            return outcome;
        }

        // 2. partition staging by tag (per-target order preserved; BTreeMap
        // gives ascending tags: older generations first)
        let mut by_target: BTreeMap<u64, Vec<&PendingRecord>> = BTreeMap::new();
        for record in &staging {
            by_target.entry(record.target).or_default().push(record);
        }
        // split at active_id: ≤ active → active file; > active → after
        // rotation routing (their generations)
        let old_records: Vec<&PendingRecord> = by_target
            .range(..=*active_id)
            .flat_map(|(_, v)| v.iter().copied())
            .collect();
        let new_records: Vec<&PendingRecord> = by_target
            .range((*active_id + 1)..)
            .flat_map(|(_, v)| v.iter().copied())
            .collect();

        // 3–5. all file I/O happens WITHOUT the producer lock held
        let mut write_error: Option<WalError> = None;

        // 3. old-tag records → active file (lazy creation for fresh DBs)
        if !old_records.is_empty() && active.is_none() {
            match Self::open_generation(shared, *active_id, 0) {
                | Ok(af) => *active = Some(af),
                | Err(e) => write_error = Some(e),
            }
        }
        if write_error.is_none() {
            for record in &old_records {
                let Some(af) = active.as_mut() else {
                    write_error = Some(WalError::Io(io::Error::other("wal active file missing")));
                    break;
                };
                let framed = fragment_record(&record.payload, af.logical_len);
                if let Err(e) = shared.io.write_all(&mut af.file, &framed) {
                    write_error = Some(WalError::Io(e));
                    break;
                }
                af.logical_len += framed.len() as u64;
                shared
                    .metrics
                    .bytes_written
                    .fetch_add(framed.len() as u64, Ordering::Relaxed);
                outcome.wrote = true;
            }
            // secondary rotation at segment size: same generation,
            // next part — sorts after its parent on replay
            if write_error.is_none() &&
                let Some(af) = active.as_ref() &&
                af.logical_len >= shared.opts.segment_size
            {
                let next_part = af.part + 1;
                let memtable_id = af.memtable_id;
                if let Some(old) = active.take() {
                    if let Err(e) = shared.io.sync_data(&old.file) {
                        write_error = Some(WalError::Io(e));
                    }
                }
                if write_error.is_none() {
                    match Self::open_generation(shared, memtable_id, next_part) {
                        | Ok(af) => *active = Some(af),
                        | Err(e) => write_error = Some(e),
                    }
                }
            }
        }

        // 4. rotation-before-routing: open active+1 ..= rotate_to so every
        // tag ≤ rotate_to names an open-or-closed file, never a pending one
        if write_error.is_none() && rotate_to > *active_id {
            while *active_id < rotate_to {
                let next_gen = *active_id + 1;
                if let Some(old) = active.take() {
                    if let Err(e) = shared.io.sync_data(&old.file) {
                        write_error = Some(WalError::Io(e));
                        // restore: the old file stays active; the rotation
                        // retries on the next group
                        *active = Some(old);
                        break;
                    }
                }
                match Self::open_generation(shared, next_gen, 0) {
                    | Ok(new_af) => {
                        *active = Some(new_af);
                        *active_id = next_gen;
                        shared.active_generation.store(next_gen, Ordering::Release);
                    },
                    | Err(e) => {
                        write_error = Some(e);
                        break;
                    },
                }
            }
        }

        // 5. route the rest: tag == active → its file; tag < active (closed)
        // → newest open (≥ tag: P0); tag > active impossible — step 4
        // opened everything ≤ the snapshot's rotate_to, and rotate_to is
        // monotone across snapshots
        if write_error.is_none() {
            for record in &new_records {
                // route to the file for `record.target` — it must be active
                // now (rotation processed); if the rotation itself was cut
                // short by an error we already bailed out above
                let Some(af) = active.as_mut() else {
                    write_error = Some(WalError::Io(io::Error::other("wal active file missing")));
                    break;
                };
                let framed = fragment_record(&record.payload, af.logical_len);
                if let Err(e) = shared.io.write_all(&mut af.file, &framed) {
                    write_error = Some(WalError::Io(e));
                    break;
                }
                af.logical_len += framed.len() as u64;
                shared
                    .metrics
                    .bytes_written
                    .fetch_add(framed.len() as u64, Ordering::Relaxed);
                outcome.wrote = true;
            }
        }

        // group failure semantics: wake the group with Err, publish
        // no watermark, set the sticky flag
        if let Some(err) = write_error {
            let mut failure = shared.failure.lock();
            if failure.is_none() {
                *failure = Some(err);
            }
            drop(failure);
            shared.failed.store(true, Ordering::Release);
            let mut core = shared.core.lock();
            core.pending.clear();
            core.pending_bytes = 0;
            drop(core);
            shared.cv.notify_all();
            return outcome;
        }

        // 6. publish written watermark (Release semantics come from the
        // mutex + notify_all wakeup chain)
        {
            let mut core = shared.core.lock();
            core.written_lsn = core.written_lsn.max(group_max_lsn);
            drop(core);
            shared.cv.notify_all();
        }

        // 7. fsync per mode (/PerCommit every group; forced
        // (sync_tail); final drain; Off only at final drain. Group's
        // interval fsync lives in the committer loop's time-check.
        let need_fsync = force_fsync ||
            shared.opts.sync_mode == WalSyncMode::PerCommit ||
            (shared.opts.sync_mode == WalSyncMode::Off && final_drain);
        if need_fsync && Self::fsync_active(shared, active) {
            outcome.fsynced = true;
            // the fdatasync covers the WHOLE active file: every byte handed
            // to the OS so far is now durable — not just this group's
            let mut core = shared.core.lock();
            core.durable_lsn = core.durable_lsn.max(core.written_lsn);
            drop(core);
            shared.cv.notify_all();
        }

        shared.metrics.groups.fetch_add(1, Ordering::Relaxed);
        outcome
    }

    fn open_generation(
        shared: &Arc<WalShared>,
        memtable_id: u64,
        part: usize,
    ) -> Result<ActiveFile, WalError> {
        let name = if part == 0 {
            file_name(memtable_id)
        } else {
            part_file_name(memtable_id, part)
        };
        let path = shared.wal_dir.join(&name);
        let mut file = shared.io.open_rw(&path, true)?;
        let on_disk_len = shared.io.metadata_len(&file)?;
        let is_new = on_disk_len == 0;
        let logical_len;
        if is_new {
            let header = FileHeader::new(memtable_id, hlc_now());
            shared.io.write_all(&mut file, &header.encode())?;
            preallocate(&file, 8 * 1024 * 1024);
            shared.io.sync_data(&file)?;
            shared.io.fsync_dir(&shared.wal_dir)?;
            logical_len = FILE_HEADER_SIZE as u64;
        } else {
            logical_len = on_disk_len;
        }
        // writes must go to the logical length, not to EOF (preallocation
        // extended the file). Seek explicitly.
        {
            use std::io::{
                Seek,
                SeekFrom,
            };
            file.seek(SeekFrom::Start(logical_len))?;
        }
        Ok(ActiveFile {
            memtable_id,
            part,
            file,
            logical_len,
        })
    }
}

#[derive(Default)]
struct GroupOutcome {
    wrote: bool,
    fsynced: bool,
}

/// Fsyncs a flushed segment's files and the `segments/<id>/` + `segments/`
/// directories (closing the dirent-durability gap that
/// the flush path leaves open). `wal_dir`'s parent is the base; `segments/`
/// sits beside the wal dir.
fn fsync_segment_tree(segment_dir: &Path, io: &dyn WalIo) -> io::Result<()> {
    // segment files
    for name in io.read_dir_names(segment_dir)? {
        let p = segment_dir.join(&name);
        if p.is_file() {
            let f = io.open_read(&p)?;
            io.sync_data(&f)?;
        }
    }
    // segments/<id>/ and segments/
    io.fsync_dir(segment_dir)?;
    if let Some(parent) = segment_dir.parent() {
        io.fsync_dir(parent)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        fault_tests::FaultIo,
        recover as wal_recover,
        *,
    };
    use crate::wal::format::WalOp;

    pub(super) fn temp_wal_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "cesiumdb_wal_test_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn put(ns: u64, ts: u128, key: &[u8], value: &[u8]) -> WalOp {
        WalOp::Put {
            ns,
            ts,
            key: Bytes::copy_from_slice(key),
            value: Bytes::copy_from_slice(value),
        }
    }

    fn del(ns: u64, ts: u128, key: &[u8]) -> WalOp {
        WalOp::Delete {
            ns,
            ts,
            key: Bytes::copy_from_slice(key),
        }
    }

    pub(crate) fn opts(mode: WalSyncMode) -> WalOptions {
        WalOptions {
            sync_mode: mode,
            fsync_interval: Duration::from_millis(20),
            segment_size: 64 * 1024, // small so part-rotation is testable
            buffer_bytes: 8 * 1024 * 1024,
        }
    }

    /// Drains the committer and makes every append so far durable — the
    /// deterministic stand-in for "the OS flushed us" in tests.
    fn settle(wal: &WalManager) {
        wal.sync_tail().expect("sync_tail");
    }

    #[test]
    fn group_mode_append_is_acked_and_durable_after_sync_tail() {
        let dir = temp_wal_dir("group_basic");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

        wal.append(0, &[put(0, 1, b"k1", b"v1")]).unwrap();
        settle(&wal);
        wal.append(0, &[del(0, 2, b"k1")]).unwrap();
        settle(&wal);

        wal.shutdown_and_join();

        // recovery sees both batches on generation 0
        let (files, stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].memtable_id, 0);
        assert_eq!(files[0].batches.len(), 2);
        assert_eq!(files[0].batches[0][0].key(), &Bytes::from_static(b"k1"));
        assert!(files[0].batches[1][0].tombstone());
        assert_eq!(stats.live_memtable_id, 0);
        assert_eq!(stats.next_memtable_id, 1);
        assert!(stats.resume_active.is_some());
        assert_eq!(stats.quarantined_files, 0);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn per_commit_mode_acks_only_after_fsync() {
        let dir = temp_wal_dir("percommit");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal =
            WalManager::open(dir.clone(), opts(WalSyncMode::PerCommit), lock, 0, None).unwrap();

        // Ok in PerCommit means durable: immediately after Ok the record is
        // fdatasynced — verify no crash-window by checking metrics advanced
        wal.append(0, &[put(0, 1, b"k", b"v")]).unwrap();
        assert!(wal.metrics().fsyncs.load(Ordering::Relaxed) >= 1);

        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rotation_moves_records_to_new_generation_file() {
        let dir = temp_wal_dir("rotate");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

        wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
        wal.request_rotate(1);
        // a straggler append tagged 0 after rotation request: P0 routing
        // puts it in file ≥ 0 — the committer routes tag ≤ active to the
        // active file BEFORE rotating
        wal.append(0, &[put(0, 2, b"b", b"2")]).unwrap();
        wal.append(1, &[put(0, 3, b"c", b"3")]).unwrap();
        settle(&wal);

        wal.shutdown_and_join();

        let (files, stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
        let gen0 = files
            .iter()
            .find(|f| f.memtable_id == 0)
            .expect("gen 0 file");
        let gen1 = files
            .iter()
            .find(|f| f.memtable_id == 1)
            .expect("gen 1 file");
        assert_eq!(gen0.batches.len(), 2, "both tag-0 records in file 0");
        assert_eq!(gen1.batches.len(), 1);
        assert_eq!(stats.live_memtable_id, 1);
        assert_eq!(stats.next_memtable_id, 2);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn segment_size_rotation_creates_part_files() {
        let dir = temp_wal_dir("parts");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

        // 64 KiB segment size: write enough to spill into part files
        let big = vec![b'v'; 20_000];
        for i in 0..8u128 {
            wal.append(0, &[put(0, i, format!("k{i}").as_bytes(), &big)])
                .unwrap();
        }
        settle(&wal);
        wal.shutdown_and_join();

        let part1 = dir.join(format::part_file_name(0, 1));
        assert!(part1.exists(), "part file must exist after size rotation");

        let (files, _stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].batches.len(), 8, "all batches replay across parts");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn torn_tail_is_quarantined_and_prefix_replays() {
        let dir = temp_wal_dir("torn");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

        wal.append(0, &[put(0, 1, b"good1", b"v")]).unwrap();
        wal.append(0, &[put(0, 2, b"good2", b"v")]).unwrap();
        settle(&wal);
        wal.shutdown_and_join();

        let path = dir.join(format::file_name(0));

        // simulate a torn write: the file is preallocated, so cut into the
        // SECOND record — fragment 1 ends at 48 + frag(ops1).len(); two
        // bytes into record 2's fragment header is mid-record
        let ops1 = vec![put(0, 1, b"good1", b"v")];
        let frag1 = format::fragment_record(&format::encode_batch(&ops1), 48);
        let cut = FILE_HEADER_SIZE as u64 + frag1.len() as u64 + 2;
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(cut).unwrap();
        drop(f);

        let (files, stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
        assert_eq!(files[0].batches.len(), 1, "second record was torn");
        assert_eq!(files[0].batches[0][0].key(), &Bytes::from_static(b"good1"));
        assert_eq!(stats.quarantined_files, 1, "tail renamed to .corrupt");
        assert!(dir.join(format::corrupt_file_name(0, None)).exists());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn header_mismatch_quarantines_whole_file() {
        let dir = temp_wal_dir("badheader");
        std::fs::create_dir_all(&dir).unwrap();
        // forge a file whose header id disagrees with its name
        let path = dir.join(format::file_name(7));
        std::fs::write(&path, FileHeader::new(9, 0).encode()).unwrap();

        let (files, stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
        assert!(files.is_empty());
        assert_eq!(stats.quarantined_files, 1);
        assert!(dir.join(format::corrupt_file_name(7, None)).exists());
        assert!(!path.exists());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn gc_unlinks_flushed_generations_contiguously_and_writes_highwater() {
        let dir = temp_wal_dir("gc");
        let base = dir.parent().unwrap().to_path_buf();
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

        wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
        settle(&wal);

        // flush "generation 0": GC must defer while generation 0 is active
        let seg0 = base.join("segments").join("0");
        std::fs::create_dir_all(&seg0).unwrap();
        wal.gc_after_flush(0, &seg0);
        assert!(
            dir.join(format::file_name(0)).exists(),
            "active generation must not be unlinked"
        );

        // rotate to 1, flush generation 0 → now file 0 is reclaimable
        wal.request_rotate(1);
        wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap();
        settle(&wal);
        wal.gc_after_flush(0, &seg0);
        assert!(
            !dir.join(format::file_name(0)).exists(),
            "file 0 unlinked after flush + rotation"
        );
        assert_eq!(WalManager::read_high_water(&dir), 1, "HIGHWATER advanced");

        // out-of-order flush: generation 2 flushes before 1 — contiguity
        // defers 2 until 1 arrives
        wal.request_rotate(2);
        wal.append(2, &[put(0, 3, b"c", b"3")]).unwrap();
        settle(&wal);
        let seg2 = base.join("segments").join("2");
        std::fs::create_dir_all(&seg2).unwrap();
        wal.gc_after_flush(2, &seg2);
        assert!(dir.join(format::file_name(2)).exists(), "2 blocked by 1");

        wal.gc_after_flush(1, &seg0);
        assert!(!dir.join(format::file_name(1)).exists());
        assert!(
            dir.join(format::file_name(2)).exists(),
            "2 deferred: it is the committer's active generation"
        );

        // rotate past 2: its file is no longer open → GC catches up
        wal.request_rotate(3);
        wal.append(3, &[put(0, 4, b"d", b"4")]).unwrap();
        settle(&wal);
        wal.gc_after_flush(2, &seg2);
        assert!(!dir.join(format::file_name(2)).exists(), "GC caught up");
        assert_eq!(WalManager::read_high_water(&dir), 3, "next candidate = 3");

        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn empty_dir_recovery_ids_never_rewind() {
        let dir = temp_wal_dir("rewind");
        std::fs::create_dir_all(&dir).unwrap();
        // HIGHWATER says everything through generation 5 is reclaimed
        super::write_highwater(&dir, 6).unwrap();

        let (files, stats) = wal_recover(&RealWalIo, &dir, 6).unwrap();
        assert!(files.is_empty());
        assert_eq!(stats.live_memtable_id, 5, "live id = high - 1");
        assert_eq!(stats.next_memtable_id, 6, "first swap reuses the cursor id");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn lock_file_blocks_second_holder() {
        let dir = temp_wal_dir("lock");
        std::fs::create_dir_all(&dir).unwrap();
        let _lock1 = WalManager::acquire_lock(&dir).unwrap();
        let second = WalManager::acquire_lock(&dir);
        assert!(
            second.is_err(),
            "second flock on the same directory must fail"
        );
        drop(_lock1);
        // release allows re-acquire
        let _lock2 = WalManager::acquire_lock(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn concurrent_appends_all_acked() {
        let dir = temp_wal_dir("concurrent");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = Arc::new(
            WalManager::open(dir.clone(), opts(WalSyncMode::PerCommit), lock, 0, None).unwrap(),
        );

        let mut handles = Vec::new();
        for t in 0..4u64 {
            let w = Arc::clone(&wal);
            handles.push(std::thread::spawn(move || {
                for i in 0..25u64 {
                    w.append(0, &[put(0, u128::from(t * 1000 + i), b"key", b"value")])
                        .unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        settle(&wal);
        wal.shutdown_and_join();

        let (files, _stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
        let total: usize = files[0].batches.len();
        assert_eq!(total, 100, "every concurrent append is durable");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn off_mode_queues_and_replays_after_rotation_fsync() {
        let dir = temp_wal_dir("off");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Off), lock, 0, None).unwrap();

        // Off-mode append returns before durability — only rotation/drain
        // fsyncs. shutdown performs the final drain + fsync.
        wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
        wal.shutdown_and_join();

        let (files, _stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
        assert_eq!(files[0].batches.len(), 1);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn shutdown_is_idempotent_and_stranded_writers_fail_cleanly() {
        let dir = temp_wal_dir("shutdown");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = Arc::new(
            WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap(),
        );
        wal.shutdown_and_join();
        // second call must not hang or panic
        wal.shutdown_and_join();
        // appends after shutdown fail cleanly
        let err = wal.append(0, &[put(0, 1, b"k", b"v")]).unwrap_err();
        assert!(matches!(err, CesiumError::WalError(WalError::ShuttingDown)));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn options_default_frozen() {
        let o = WalOptions::default();
        assert_eq!(o.sync_mode, WalSyncMode::Group);
        assert_eq!(o.fsync_interval, Duration::from_millis(100));
        assert_eq!(o.segment_size, 64 * 1024 * 1024);
        assert_eq!(o.buffer_bytes, 8 * 1024 * 1024);
    }

    #[test]
    fn sync_tail_on_fresh_manager_with_no_file() {
        // fsync_active with no active file must be satisfied, not error
        let dir = temp_wal_dir("fresh_sync");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();
        wal.sync_tail().unwrap();
        assert!(!wal.is_failed());
        // metrics handle reachable
        assert_eq!(wal.metrics().appends.load(Ordering::Relaxed), 0);
        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn lock_error_names_path_when_dir_missing() {
        let missing = temp_wal_dir("lock_missing").join("nope");
        assert!(
            WalManager::acquire_lock(&missing).is_err(),
            "lock on a missing directory must fail"
        );
    }

    #[test]
    fn write_all_sync_handles_zero_writes_and_interrupts() {
        struct Flaky {
            zero_first: bool,
            interrupt: bool,
            calls: u32,
        }
        impl Write for Flaky {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.calls += 1;
                let _ = buf;
                if self.zero_first && self.calls == 1 {
                    return Ok(0);
                }
                if self.interrupt && self.calls == 2 {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "eintr"));
                }
                // write one byte at a time afterwards
                Ok(1)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        // zero-write is contractually an error (std::io::Write::write_all
        // convention): the loop must not spin
        let mut w = Flaky {
            zero_first: true,
            interrupt: false,
            calls: 0,
        };
        let err = write_all_sync(&mut w, b"abc").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::WriteZero);

        // interrupt then byte-at-a-time
        let mut w = Flaky {
            zero_first: false,
            interrupt: true,
            calls: 0,
        };
        write_all_sync(&mut w, b"abc").unwrap();

        // permanent zero writes must error
        struct AlwaysZero;
        impl Write for AlwaysZero {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Ok(0)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut w = AlwaysZero;
        assert!(write_all_sync(&mut w, b"abc").is_err());
        w.flush().unwrap();

        // a plain (non-interrupt) error propagates immediately
        struct AlwaysErr;
        impl Write for AlwaysErr {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::other("injected"))
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut w = AlwaysErr;
        let err = write_all_sync(&mut w, b"abc").unwrap_err();
        assert_ne!(err.kind(), io::ErrorKind::Interrupted);
        assert_ne!(err.kind(), io::ErrorKind::WriteZero);
        w.flush().unwrap();

        // empty input is a no-op
        let mut w = Flaky {
            zero_first: false,
            interrupt: false,
            calls: 0,
        };
        write_all_sync(&mut w, b"").unwrap();
        assert_eq!(w.calls, 0);
    }

    #[test]
    fn backpressure_parks_writers_until_drained() {
        let dir = temp_wal_dir("backpressure");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = Arc::new(
            WalManager::open(
                dir.clone(),
                WalOptions {
                    sync_mode: WalSyncMode::Off, // nothing drains it but the committer
                    fsync_interval: Duration::from_millis(10),
                    segment_size: 64 * 1024 * 1024,
                    buffer_bytes: 4096, // tiny cap
                },
                lock,
                0,
                None,
            )
            .unwrap(),
        );

        // write 1 MiB in 8 KiB batches: exceeds the 4 KiB cap → writers must
        // park and complete only as the committer drains
        let big = vec![b'v'; 8192];
        let w = Arc::clone(&wal);
        let handle = std::thread::spawn(move || {
            for i in 0..128u128 {
                w.append(0, &[put(0, i, b"k", &big)]).unwrap();
            }
        });
        handle.join().unwrap();
        settle(&wal);
        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sticky_failure_on_unwritable_directory() {
        let dir = temp_wal_dir("sticky");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            // first record goes through (creates the active file)
            wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
            settle(&wal);
            // make the dir read-only: the rotation to generation 1 cannot
            // create its file → group error → sticky failure
            let mut perm = std::fs::metadata(&dir).unwrap().permissions();
            perm.set_mode(0o555);
            std::fs::set_permissions(&dir, perm).unwrap();

            wal.request_rotate(1);
            wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap_err();

            // wait for the committer to process the failing group
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline && !wal.is_failed() {
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(wal.is_failed(), "rotation failure must set sticky state");
            // subsequent appends fail fast
            let err = wal.append(1, &[put(0, 3, b"c", b"3")]).unwrap_err();
            assert!(matches!(
                err,
                CesiumError::WalError(WalError::StickyFailure)
            ));

            // restore for cleanup
            let mut perm = std::fs::metadata(&dir).unwrap().permissions();
            perm.set_mode(0o755);
            std::fs::set_permissions(&dir, perm).unwrap();
        }
        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn gc_advances_past_generations_that_never_created_a_file() {
        let dir = temp_wal_dir("gc_absent");
        let base = dir.parent().unwrap().to_path_buf();
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

        // real flow: generation 0 gets writes, is flushed, GC'd after the
        // rotation past it
        wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
        settle(&wal);
        let seg0 = base.join("segments").join("0");
        std::fs::create_dir_all(&seg0).unwrap();
        wal.request_rotate(1);
        wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap();
        settle(&wal);
        wal.gc_after_flush(0, &seg0);
        assert!(!dir.join(format::file_name(0)).exists());
        assert_eq!(WalManager::read_high_water(&dir), 1);

        // generations 2 and 3 were flushed EMPTY (a sync() with no writes
        // swaps empty memtables): their WAL files never existed. GC advances
        // the cursor past them silently — an absent file attests no flush,
        // so HIGHWATER must not move
        let seg2 = base.join("segments").join("2");
        let seg3 = base.join("segments").join("3");
        std::fs::create_dir_all(&seg2).unwrap();
        std::fs::create_dir_all(&seg3).unwrap();
        wal.gc_after_flush(2, &seg2);
        wal.gc_after_flush(3, &seg3);
        assert_eq!(
            WalManager::read_high_water(&dir),
            1,
            "absent generations advance the cursor without HIGHWATER"
        );

        // the next real flush picks the cursor back up: GC(1) succeeds once
        // 1 is closed; 4 must wait until the rotation past it (it is the
        // committer's active file)
        wal.request_rotate(4);
        wal.append(4, &[put(0, 3, b"c", b"3")]).unwrap();
        settle(&wal);
        wal.gc_after_flush(1, &seg0);
        assert!(!dir.join(format::file_name(1)).exists());
        assert!(
            dir.join(format::file_name(4)).exists(),
            "generation 4 is active: GC defers"
        );

        wal.request_rotate(5);
        wal.append(5, &[put(0, 4, b"d", b"4")]).unwrap();
        settle(&wal);
        let seg4 = base.join("segments").join("4");
        std::fs::create_dir_all(&seg4).unwrap();
        wal.gc_after_flush(4, &seg4);
        assert!(!dir.join(format::file_name(4)).exists());
        assert_eq!(WalManager::read_high_water(&dir), 5);

        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn read_highwater_rejects_crc_mismatch() {
        let dir = temp_wal_dir("hw_crc");
        std::fs::create_dir_all(&dir).unwrap();
        super::write_highwater(&dir, 9).unwrap();
        // flip a payload byte: magic + framing stay valid, CRC must fail
        let path = dir.join("HIGHWATER");
        let mut data = std::fs::read(&path).unwrap();
        data[8] ^= 0x01;
        std::fs::write(&path, &data).unwrap();
        assert_eq!(WalManager::read_high_water(&dir), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn read_highwater_rejects_short_file() {
        let dir = temp_wal_dir("hw_short");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("HIGHWATER"), &[0u8; 10]).unwrap();
        assert_eq!(WalManager::read_high_water(&dir), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn write_failure_during_group_is_sticky() {
        let dir = temp_wal_dir("write_fault");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let io = FaultIo::new();
        let wal = WalManager::open_with_io(
            dir.clone(),
            opts(WalSyncMode::Group),
            lock,
            0,
            None,
            io.clone(),
        )
        .unwrap();

        // lazy creation succeeds, then the record write itself fails
        io.fail_write.store(true, Ordering::Relaxed);
        wal.append(0, &[put(0, 1, b"a", b"1")])
            .expect_err("write failure must fail the append in Group mode");
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && !wal.is_failed() {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(wal.is_failed());

        wal.shutdown_and_join();
        io.fail_write.store(false, Ordering::Relaxed);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn shutdown_while_parked_wakes_writer_with_shutting_down() {
        let dir = temp_wal_dir("park_shutdown");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = Arc::new(
            WalManager::open(
                dir.clone(),
                WalOptions {
                    sync_mode: WalSyncMode::Off,
                    fsync_interval: Duration::from_millis(10),
                    segment_size: 64 * 1024 * 1024,
                    buffer_bytes: 4096, // tiny: appends park immediately after the first
                },
                lock,
                0,
                None,
            )
            .unwrap(),
        );

        // fill past the cap so the next append parks in backpressure
        let big = vec![b'v'; 8192];
        wal.append(0, &[put(0, 1, b"k", &big)]).unwrap();

        // writer loops so it is parked in backpressure when shutdown lands
        let w = Arc::clone(&wal);
        let handle = std::thread::spawn(move || {
            for i in 1..128u128 {
                w.append(0, &[put(0, i, b"k", &big)])?;
            }
            Ok(())
        });

        // let the writer get into the park-drain cycle, then shut down
        std::thread::sleep(Duration::from_millis(200));
        wal.shutdown_and_join();

        let result = handle.join().unwrap();
        assert!(
            matches!(
                result,
                Ok(()) | Err(CesiumError::WalError(WalError::ShuttingDown))
            ),
            "writer either finished its last append or got ShuttingDown"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn parked_writer_gets_sticky_failure_when_committer_write_fails() {
        let dir = temp_wal_dir("park_sticky");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let io = FaultIo::new();
        let wal = Arc::new(
            WalManager::open_with_io(
                dir.clone(),
                WalOptions {
                    sync_mode: WalSyncMode::Group,
                    fsync_interval: Duration::from_millis(10),
                    segment_size: 64 * 1024 * 1024,
                    buffer_bytes: 4096,
                },
                lock,
                0,
                None,
                io.clone(),
            )
            .unwrap(),
        );

        // record 1 fills past the cap; record 2 parks in backpressure.
        // The write fault makes the committer's group fail, waking the
        // parked writer into the sticky-failure exit.
        wal.append(0, &[put(0, 1, b"k", &vec![b'v'; 8192])])
            .unwrap();
        io.fail_write.store(true, Ordering::Relaxed);
        let w = Arc::clone(&wal);
        let handle = std::thread::spawn(move || w.append(0, &[put(0, 2, b"k", &vec![b'v'; 8192])]));

        let result = handle.join().unwrap();
        assert!(matches!(
            result,
            Err(CesiumError::WalError(WalError::StickyFailure))
        ));
        assert!(wal.is_failed());

        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn group_idle_tick_fsyncs_with_no_active_file() {
        // Group mode + idle: the interval tick runs fsync_active with no
        // active file and must stay healthy
        let dir = temp_wal_dir("idle_tick");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();
        std::thread::sleep(Duration::from_millis(60));
        assert!(!wal.is_failed());
        wal.sync_tail().unwrap();
        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sync_tail_after_closed_returns_ok() {
        let dir = temp_wal_dir("sync_closed");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();
        wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
        settle(&wal);
        wal.shutdown_and_join();
        // closed tail is already fully drained + fsynced
        wal.sync_tail().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn lazy_creation_failure_fails_append() {
        let dir = temp_wal_dir("lazy_fault");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let io = FaultIo::new();
        let wal = WalManager::open_with_io(
            dir.clone(),
            opts(WalSyncMode::Group),
            lock,
            0,
            None,
            io.clone(),
        )
        .unwrap();

        // no active file yet: the first group's lazy creation fails
        io.fail_open_create.store(true, Ordering::Relaxed);
        wal.append(0, &[put(0, 1, b"a", b"1")])
            .expect_err("lazy creation failure must fail the append");
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && !wal.is_failed() {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(wal.is_failed());

        wal.shutdown_and_join();
        io.fail_open_create.store(false, Ordering::Relaxed);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn real_io_layer_reads_and_recovers_via_io_layer() {
        // (APFS rejects non-UTF-8 names, so the read_dir_names drop arm is
        // exercised on Linux only; here we cover the real layer end to end)
        let dir = temp_wal_dir("utf8");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("wal-00000000000000000009.log"), b"junk").unwrap();

        let io = RealWalIo;
        // header junk ⇒ quarantine; recovery itself drives open_rw/open_read/
        // remove/sync_data/set_len/fsync_dir through the io layer
        let (files, stats) = wal_recover(&io, &dir, 0).unwrap();
        assert!(files.is_empty());
        assert_eq!(stats.quarantined_files, 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn preallocate_fallback_uses_allocate_all() {
        // a target too large for contiguous allocation forces the
        // F_ALLOCATEALL fallback; both failures are non-fatal
        let dir = temp_wal_dir("prealloc");
        let path = dir.join("prealloc.bin");
        let f = OpenOptions::new()
            .create(true)
            .write(true)
            .read(true)
            .open(&path)
            .unwrap();
        preallocate(&f, u64::MAX);
        drop(f);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn read_highwater_tolerates_missing_and_corrupt() {
        let dir = temp_wal_dir("hw");
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(WalManager::read_high_water(&dir), 0);
        std::fs::write(dir.join("HIGHWATER"), b"garbage").unwrap();
        assert_eq!(WalManager::read_high_water(&dir), 0);
        super::write_highwater(&dir, 9).unwrap();
        assert_eq!(WalManager::read_high_water(&dir), 9);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
mod fault_tests {
    //! Fault-injected coverage of the I/O-error branches (
    //! INV3 fault injection). Every liveness retry and sticky-failure path is
    //! driven deterministically through [`FaultIo`].

    use std::sync::atomic::AtomicBool;

    use super::{
        recover as wal_recover,
        tests::opts,
        *,
    };

    /// Delegates to [`RealWalIo`]; each failure flag, when set, makes the
    /// corresponding operation fail once requested.
    pub(super) struct FaultIo {
        pub(super) inner: RealWalIo,
        pub(super) fail_sync_data: AtomicBool,
        pub(super) fail_highwater: AtomicBool,
        pub(super) fail_unlink: AtomicBool,
        pub(super) fail_open_create: AtomicBool,
        pub(super) fail_fsync_dir: AtomicBool,
        pub(super) fail_write: AtomicBool,
        pub(super) fail_set_len: AtomicBool,
    }

    impl FaultIo {
        pub(super) fn new() -> Arc<FaultIo> {
            Arc::new(FaultIo {
                inner: RealWalIo,
                fail_sync_data: AtomicBool::new(false),
                fail_highwater: AtomicBool::new(false),
                fail_unlink: AtomicBool::new(false),
                fail_open_create: AtomicBool::new(false),
                fail_fsync_dir: AtomicBool::new(false),
                fail_write: AtomicBool::new(false),
                fail_set_len: AtomicBool::new(false),
            })
        }
    }

    impl WalIo for FaultIo {
        fn open_rw(&self, path: &Path, create: bool) -> io::Result<File> {
            if create && self.fail_open_create.load(Ordering::Relaxed) {
                return Err(io::Error::other("injected open failure"));
            }
            self.inner.open_rw(path, create)
        }

        fn open_read(&self, path: &Path) -> io::Result<File> {
            self.inner.open_read(path)
        }

        fn remove(&self, path: &Path) -> io::Result<()> {
            if self.fail_unlink.load(Ordering::Relaxed) {
                return Err(io::Error::other("injected unlink failure"));
            }
            self.inner.remove(path)
        }

        fn write_all(&self, file: &mut File, bytes: &[u8]) -> io::Result<()> {
            if self.fail_write.load(Ordering::Relaxed) {
                return Err(io::Error::other("injected write failure"));
            }
            self.inner.write_all(file, bytes)
        }

        fn sync_data(&self, file: &File) -> io::Result<()> {
            if self.fail_sync_data.load(Ordering::Relaxed) {
                return Err(io::Error::other("injected sync failure"));
            }
            self.inner.sync_data(file)
        }

        fn set_len(&self, file: &File, len: u64) -> io::Result<()> {
            if self.fail_set_len.load(Ordering::Relaxed) {
                return Err(io::Error::other("injected set_len failure"));
            }
            self.inner.set_len(file, len)
        }

        fn metadata_len(&self, file: &File) -> io::Result<u64> {
            self.inner.metadata_len(file)
        }

        fn fsync_dir(&self, path: &Path) -> io::Result<()> {
            if self.fail_fsync_dir.load(Ordering::Relaxed) {
                return Err(io::Error::other("injected dir fsync failure"));
            }
            self.inner.fsync_dir(path)
        }

        fn write_highwater(&self, wal_dir: &Path, high: u64) -> Result<(), WalError> {
            if self.fail_highwater.load(Ordering::Relaxed) {
                return Err(WalError::Io(io::Error::other("injected HIGHWATER failure")));
            }
            self.inner.write_highwater(wal_dir, high)
        }

        fn read_dir_names(&self, dir: &Path) -> io::Result<Vec<String>> {
            self.inner.read_dir_names(dir)
        }

        fn open_corrupt(&self, path: &Path) -> io::Result<File> {
            self.inner.open_corrupt(path)
        }

        fn rename(&self, from: &Path, to: &Path) {
            self.inner.rename(from, to)
        }
    }

    pub(super) fn temp_wal_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "cesiumdb_wal_fault_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn put(ns: u64, ts: u128, key: &[u8], value: &[u8]) -> WalOp {
        WalOp::Put {
            ns,
            ts,
            key: Bytes::copy_from_slice(key),
            value: Bytes::copy_from_slice(value),
        }
    }

    /// PerCommit + fail_sync_data: the append's fdatasync fails ⇒ the group
    /// fails, the writer receives `StickyFailure`, and the sticky flag blocks
    /// all later appends.
    #[test]
    fn fsync_failure_is_sticky_and_blocks_writes() {
        let dir = temp_wal_dir("sticky_fsync");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let io = FaultIo::new();
        let wal = WalManager::open_with_io(
            dir.clone(),
            WalOptions {
                sync_mode: WalSyncMode::PerCommit,
                ..opts(WalSyncMode::PerCommit)
            },
            lock,
            0,
            None,
            io.clone(),
        )
        .unwrap();

        io.fail_sync_data.store(true, Ordering::Relaxed);
        let err = wal
            .append(0, &[put(0, 1, b"k", b"v")])
            .expect_err("fsync failure must fail the append");
        assert!(matches!(
            err,
            CesiumError::WalError(WalError::StickyFailure)
        ));
        assert!(wal.is_failed());
        // sticky: later appends fail fast even after the fault clears
        io.fail_sync_data.store(false, Ordering::Relaxed);
        assert!(matches!(
            wal.append(0, &[put(0, 2, b"k", b"v")]).unwrap_err(),
            CesiumError::WalError(WalError::StickyFailure)
        ));
        // sync_tail reports the sticky failure too
        assert!(matches!(
            wal.sync_tail().unwrap_err(),
            CesiumError::WalError(WalError::StickyFailure)
        ));

        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// HIGHWATER write failure ⇒ GC defers (file retained, retry counter
    /// advanced); clearing the fault lets the same flush's GC succeed.
    #[test]
    fn highwater_failure_defers_gc_and_retries() {
        let dir = temp_wal_dir("hw_fault");
        let base = dir.parent().unwrap().to_path_buf();
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let io = FaultIo::new();
        let wal = WalManager::open_with_io(
            dir.clone(),
            opts(WalSyncMode::Group),
            lock,
            0,
            None,
            io.clone(),
        )
        .unwrap();

        wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
        settle_like(&wal);
        wal.request_rotate(1);
        wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap();
        settle_like(&wal);

        io.fail_highwater.store(true, Ordering::Relaxed);
        let seg0 = base.join("segments").join("0");
        std::fs::create_dir_all(&seg0).unwrap();
        wal.gc_after_flush(0, &seg0);
        assert!(
            dir.join(format::file_name(0)).exists(),
            "HIGHWATER failure must retain the file"
        );
        assert!(wal.metrics().gc_retries.load(Ordering::Relaxed) >= 1);

        io.fail_highwater.store(false, Ordering::Relaxed);
        wal.gc_after_flush(0, &seg0);
        assert!(!dir.join(format::file_name(0)).exists(), "retry succeeds");

        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Unlink failure is logged and does not stop the GC sequence (HIGHWATER
    /// already advanced — the file is reclaimed by the recovery sweep later).
    #[test]
    fn unlink_failure_is_logged_and_gc_continues() {
        let dir = temp_wal_dir("unlink_fault");
        let base = dir.parent().unwrap().to_path_buf();
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let io = FaultIo::new();
        let wal = WalManager::open_with_io(
            dir.clone(),
            opts(WalSyncMode::Group),
            lock,
            0,
            None,
            io.clone(),
        )
        .unwrap();

        wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
        settle_like(&wal);
        wal.request_rotate(1);
        wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap();
        settle_like(&wal);

        io.fail_unlink.store(true, Ordering::Relaxed);
        io.fail_fsync_dir.store(true, Ordering::Relaxed);
        let seg0 = base.join("segments").join("0");
        std::fs::create_dir_all(&seg0).unwrap();
        wal.gc_after_flush(0, &seg0);
        assert!(
            dir.join(format::file_name(0)).exists(),
            "unlink failed ⇒ file still present"
        );

        // HIGHWATER already advanced past 0, so an in-run retry is skipped
        // (next_id < gc_next): reclamation of the leaked file falls to the
        // recovery sweep (id < HIGHWATER ⇒ attested flushed)
        wal.shutdown_and_join();
        let (files, stats) = wal_recover(&RealWalIo, &dir, 1).unwrap();
        assert!(
            !dir.join(format::file_name(0)).exists(),
            "recovery sweep reclaims the leaked file"
        );
        assert_eq!(stats.swept_files, 1);
        assert!(
            files.iter().all(|f| f.memtable_id != 0),
            "swept generation never replays"
        );

        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Rotation open failure (create denied) ⇒ group fails with sticky error.
    #[test]
    fn rotation_open_failure_is_sticky() {
        let dir = temp_wal_dir("rot_fault");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let io = FaultIo::new();
        let wal = WalManager::open_with_io(
            dir.clone(),
            opts(WalSyncMode::Group),
            lock,
            0,
            None,
            io.clone(),
        )
        .unwrap();

        wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
        io.fail_open_create.store(true, Ordering::Relaxed);
        wal.request_rotate(1);
        wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap_err();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && !wal.is_failed() {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(wal.is_failed());

        wal.shutdown_and_join();
        io.fail_open_create.store(false, Ordering::Relaxed);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Segment-fsync failure at GC ⇒ liveness: file retained, retry counter
    /// advanced.
    #[test]
    fn segment_fsync_failure_defers_gc() {
        let dir = temp_wal_dir("segfsync_fault");
        let base = dir.parent().unwrap().to_path_buf();
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let io = FaultIo::new();
        let wal = WalManager::open_with_io(
            dir.clone(),
            opts(WalSyncMode::Group),
            lock,
            0,
            None,
            io.clone(),
        )
        .unwrap();

        wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
        wal.request_rotate(1);
        wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap();
        settle_like(&wal);

        io.fail_sync_data.store(true, Ordering::Relaxed);
        let seg0 = base.join("segments").join("0");
        std::fs::create_dir_all(&seg0).unwrap();
        // give the segment dir a file so its sync_data actually runs and
        // fails under the fault
        std::fs::write(seg0.join("0"), b"segment-payload").unwrap();
        wal.gc_after_flush(0, &seg0);
        assert!(
            dir.join(format::file_name(0)).exists(),
            "segment fsync failure retains the file"
        );
        assert!(wal.metrics().gc_retries.load(Ordering::Relaxed) >= 1);

        io.fail_sync_data.store(false, Ordering::Relaxed);
        wal.gc_after_flush(0, &seg0);
        assert!(!dir.join(format::file_name(0)).exists(), "retry succeeds");

        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Recovery I/O faults: a torn tail whose truncation (set_len) fails
    /// propagates as a hard error — never a half-quarantined file.
    #[test]
    fn recovery_quarantine_set_len_failure_propagates() {
        use super::recover as wal_recover;
        let dir = temp_wal_dir("rec_fault");
        std::fs::create_dir_all(&dir).unwrap();

        let io = FaultIo::new();
        let wal = {
            let lock = WalManager::acquire_lock(&dir).unwrap();
            WalManager::open_with_io(
                dir.clone(),
                opts(WalSyncMode::Group),
                lock,
                0,
                None,
                io.clone(),
            )
            .unwrap()
        };
        wal.append(0, &[put(0, 1, b"good", b"v")]).unwrap();
        settle_like(&wal);
        wal.shutdown_and_join();

        // cut into the last record: a torn tail
        let path = dir.join(format::file_name(0));
        let data = std::fs::read(&path).unwrap();
        let scan = format::scan_file(&path, &data, 0).unwrap();
        assert_eq!(scan.records.len(), 1);
        // cut INTO the record body (not the preallocated zero tail — those
        // read as legal padding and no tail is torn)
        let cut = 90u64;
        assert!(cut < scan.valid_end);
        std::fs::write(&path, &data[..cut as usize]).unwrap();

        io.fail_set_len.store(true, Ordering::Relaxed);
        let err = wal_recover(&*io, &dir, 0).unwrap_err();
        assert!(
            matches!(err, CesiumError::WalError(WalError::Io(_))),
            "set_len failure propagates as WalError::Io"
        );

        io.fail_set_len.store(false, Ordering::Relaxed);
        // the cut destroyed the record's only fragment: zero batches replay,
        // the tail is quarantined, and the file stays as the active resume
        let (files, stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].batches.len(), 0);
        assert_eq!(stats.quarantined_files, 1);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn settle_like(wal: &WalManager) {
        wal.sync_tail().expect("sync_tail");
    }
}

#[cfg(test)]
mod sweep_fault_tests {
    use super::{
        fault_tests::temp_wal_dir,
        *,
    };

    /// Recovery sweep with an injected unlink failure ⇒ hard error (the
    /// operator must know reclamation failed; replay never silently skips).
    #[test]
    fn sweep_unlink_failure_is_a_hard_error() {
        use super::recover as wal_recover;
        let dir = temp_wal_dir("sweep_fault");
        std::fs::create_dir_all(&dir).unwrap();
        // a file below the HIGHWATER mark: attested flushed, subject to sweep
        let path = dir.join(format::file_name(0));
        std::fs::write(&path, FileHeader::new(0, 0).encode()).unwrap();
        super::write_highwater(&dir, 1).unwrap();

        let io = super::fault_tests::FaultIo::new();
        io.fail_unlink.store(true, Ordering::Relaxed);
        let err = wal_recover(&*io, &dir, 1).unwrap_err();
        assert!(matches!(err, CesiumError::WalError(WalError::Io(_))));
        assert!(path.exists(), "failed sweep keeps the file on disk");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
