// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Write-ahead log manager.
//!
//! Architecture (leader/follower group commit — WAL_PERF.md): writers append
//! pre-serialized records into a pending queue under one short-held mutex
//! (memcpy + push only) and then either **lead** or **follow**. The leader —
//! whichever writer wins [`WalShared::leader_io`]'s `try_lock` — owns **all**
//! file I/O for its tenure: it drains the pending queue, processes rotation,
//! writes, and publishes `written_lsn` (records handed to the OS) and
//! `durable_lsn` (records fdatasynced). Followers wait on the watermark
//! matching their sync mode:
//!
//! | Mode | `Ok` means | fsync |
//! |---|---|---|
//! | `Group` (default) | `lsn ≤ written_lsn` | ≥ every `fsync_interval` (leader time-check per group under load; a ticker thread covers the idle tail) |
//! | `PerCommit` | `lsn ≤ durable_lsn` | every group, before the ack |
//! | `Off` | queued | rotation / shutdown only |
//!
//! Two invariants carry the correctness of the handoff:
//!
//! - **Quiet-release (normative):** the tenure guard is dropped only inside a
//!   queue critical section that verified the pending queue is empty and no
//!   rotation/forced-fsync flag is pending. Any record pushed after that check
//!   finds the tenure free and leads its own group — no lost record, no
//!   stranded queue.
//! - **Wake discipline:** watermark publishes are Release `fetch_max`es on the
//!   `written_lsn`/`durable_lsn` atomics; waiters check them lock-free (a
//!   bounded spin, then a `done_cv` park). Waiters are woken only by the events
//!   that can complete them: tenure release, a durable advance, failure, or
//!   shutdown. A publish never wakes the park herd.
//! - **Flag-only rotation:** `request_rotate` never touches files (callers hold
//!   the outer state mutex); the flag is consumed from a leader's snapshot,
//!   from `sync_tail`, or from the shutdown drain — all of which self-lead when
//!   the tenure is free.
//!
//! Measured note (2026-09-24, superseded committer-thread design): a 200 µs
//! group-linger window REDUCED Group throughput 27.1K → 17.2K ops/s — under
//! load an aggregation window is pure latency, and the dedicated committer
//! thread's round trip (two futex hops per group, P50 63 µs, 80% of RocksDB)
//! was the binding cost. Writers now do the group write themselves.
//!
//! Failure policy: a group write/fsync error wakes that group's
//! waiters with `WalError::StickyFailure`, advances no watermark, and sets
//! the sticky failed flag; subsequent appends fail fast; GC still runs.
//!
//! Recovery replays files above the `HIGHWATER` mark (see
//! [`recovery`]); GC unlinks files contiguously after segment
//! durability, never unlinking the generation the current leader still holds
//! open.

mod gc;
mod recovery;

#[cfg(all(test, feature = "count_allocs"))]
mod alloc_gate;
#[cfg(test)]
mod tests;

#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::{
    cell::RefCell,
    collections::VecDeque,
    fs::{
        File,
        OpenOptions,
        read,
        read_dir,
        remove_file,
        rename,
    },
    hint::spin_loop,
    io::{
        Error,
        ErrorKind,
        Result as IoResult,
        Seek,
        SeekFrom,
        Write,
    },
    mem::{
        replace,
        take,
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
        Builder,
        JoinHandle,
        sleep,
    },
    time::{
        Duration,
        Instant,
        SystemTime,
    },
};

use crc32c::crc32c;
#[cfg(target_os = "macos")]
use libc::{
    F_ALLOCATEALL,
    F_ALLOCATECONTIG,
    F_PEOFPOSMODE,
    F_PREALLOCATE,
    fcntl,
    fstore_t,
    off_t,
};
#[cfg(unix)]
use libc::{
    LOCK_EX,
    LOCK_NB,
    flock,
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
use tracing::error;

use crate::{
    encoding::keypair::{
        KeyBytes,
        ValueBytes,
    },
    infra::{
        errs::{
            CesiumError,
            WalError,
        },
        utils::become_background_thread,
    },
    wal::format::{
        FILE_HEADER_SIZE,
        FileHeader,
        WalOp,
        encode_batch_into,
        encode_batch_kv_into,
        file_name,
        fragment_into,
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
///   power-loss window is bounded by `fsync_interval` (background fsync is a
///   time-check on every committer loop, so the bound holds under sustained
///   load).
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
            // 256 MiB: pending-buffer headroom must absorb a full flush/
            // compaction I/O storm at fill ingest (~47 MB/s of WAL records;
            // a 2 s drain collapse emits ~94 MB of backlog — the old 64 MiB
            // cap overflowed during storms and parked every writer for the
            // drain, the dominant write tail). Pacing (soft line at cap/2)
            // throttles ingest into the zone long before the cap; the cap
            // itself is the last-resort park.
            buffer_bytes: 256 * 1024 * 1024,
        }
    }
}

// Per-thread reusable frame buffer for the leader's write path: framing
// (fragment headers, CRC, block padding) is written into this buffer and
// handed to `write_all` — zero allocations per append after warmup.
std::thread_local! {
    static FRAME_BUF: RefCell<Vec<u8>> =
        RefCell::new(Vec::with_capacity(2 * 32 * 1024));
}

/// The wal-writer thread's scratch (compaction-engine style): staging and
/// written-slot vectors are reused across groups — the group cycle performs
/// zero heap allocations in steady state. Single instance now: only the
/// wal-writer thread leads.
#[derive(Default)]
struct LeaderScratch {
    staging: Vec<PendingRecord>,
    written_slots: Vec<Vec<u8>>,
}

std::thread_local! {
    static LEADER_SCRATCH: RefCell<LeaderScratch> =
        RefCell::new(LeaderScratch::default());
}

/// How long a Group/PerCommit waiter spins on the watermark atomics before
/// parking on `done_cv`. One group cycle is ~20 µs under an 8-thread fill
/// (measured 2026-09-25); a futex park makes BOTH sides pay — the waiter's
/// sleep and the leader's release-wake herd.
const WATERMARK_SPIN: Duration = Duration::from_micros(10);

/// Max pending bytes the wal-writer takes per lock hold (group chunk). A
/// storm-deep queue drained in one hold moves hundreds of thousands of
/// records under the queue mutex and stalls every appender behind it;
/// bounded chunks keep the hold ~µs — the writer loop just comes back for
/// the next chunk.
const WAL_GROUP_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Filesystem operations used by the WAL. Production uses [`RealWalIo`];
/// tests inject faults to drive the I/O-error branches deterministically
///.
pub trait WalIo: Send + Sync {
    fn open_rw(&self, path: &Path, create: bool) -> IoResult<File>;
    fn open_read(&self, path: &Path) -> IoResult<File>;
    fn remove(&self, path: &Path) -> IoResult<()>;
    fn write_all(&self, file: &mut File, bytes: &[u8]) -> IoResult<()>;
    fn sync_data(&self, file: &File) -> IoResult<()>;
    fn set_len(&self, file: &File, len: u64) -> IoResult<()>;
    fn metadata_len(&self, file: &File) -> IoResult<u64>;
    fn fsync_dir(&self, path: &Path) -> IoResult<()>;
    fn write_highwater(&self, wal_dir: &Path, high: u64) -> Result<(), WalError>;
    fn read_dir_names(&self, dir: &Path) -> IoResult<Vec<String>>;
    /// Creates (or truncates) a `.corrupt` forensics file for writing.
    fn open_corrupt(&self, path: &Path) -> IoResult<File>;
    /// Best-effort rename (quarantine); a failure is logged by the caller.
    fn rename(&self, from: &Path, to: &Path);
}

#[derive(Debug, Default)]
pub struct RealWalIo;

impl WalIo for RealWalIo {
    fn open_rw(&self, path: &Path, create: bool) -> IoResult<File> {
        OpenOptions::new()
            .write(true)
            .read(true)
            .create(create)
            .truncate(false)
            .open(path)
    }

    fn open_read(&self, path: &Path) -> IoResult<File> {
        OpenOptions::new().read(true).open(path)
    }

    fn remove(&self, path: &Path) -> IoResult<()> {
        remove_file(path)
    }

    fn write_all(&self, file: &mut File, bytes: &[u8]) -> IoResult<()> {
        write_all_sync(file, bytes)
    }

    fn sync_data(&self, file: &File) -> IoResult<()> {
        File::sync_data(file)
    }

    fn set_len(&self, file: &File, len: u64) -> IoResult<()> {
        file.set_len(len)
    }

    fn metadata_len(&self, file: &File) -> IoResult<u64> {
        file.metadata().map(|m| m.len())
    }

    fn fsync_dir(&self, path: &Path) -> IoResult<()> {
        fsync_dir(path)
    }

    fn write_highwater(&self, wal_dir: &Path, high: u64) -> Result<(), WalError> {
        write_highwater(wal_dir, high)
    }

    fn read_dir_names(&self, dir: &Path) -> IoResult<Vec<String>> {
        let mut out = Vec::new();
        let entries = match read_dir(dir) {
            | Ok(entries) => entries,
            | Err(e) => return Err(e),
        };
        for entry in entries {
            // non-UTF-8 names are dropped by design (glob parses
            // &str only)
            let name = match entry {
                | Ok(entry) => entry.file_name(),
                | Err(e) => return Err(e),
            };
            if let Ok(name) = name.into_string() {
                out.push(name);
            }
        }
        Ok(out)
    }

    fn open_corrupt(&self, path: &Path) -> IoResult<File> {
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
    }

    fn rename(&self, from: &Path, to: &Path) {
        let _ = rename(from, to);
    }
}

/// One pending record: a pre-serialized batch routed to the file for
/// `target` (routing invariant P0, every record lands in a
/// file whose id ≥ its tag).
struct PendingRecord {
    target: u64,
    lsn: u64,
    /// unfragmented batch payload, written into a REUSED slot buffer from
    /// the pool — the write path allocates nothing per record. The leader
    /// adds fragment framing at write time (fragmentation depends on the
    /// file offset, which only the leader knows).
    payload: Vec<u8>,
}

struct Queue {
    pending: VecDeque<PendingRecord>,
    pending_bytes: usize,
    /// next lsn to hand out (1-based; 0 means "nothing yet")
    next_lsn: u64,
    /// highest requested rotation target (`new_memtable` sets this; the
    /// leader consumes it at the next group boundary)
    rotate_to: Option<u64>,
    /// set by sync_tail(): force an fsync on the next group
    forced_fsync: bool,
    /// set by the shutdown drain; after this the tail is durable
    closed: bool,
}

/// The leadership tenure: held by exactly one thread at a time, and the
/// holder runs all file I/O — the queue mutex is never held across I/O.
/// `try_lock` on this mutex is the "may I lead?" test; the guard is dropped
/// only inside a queue critical section that verified the queue is quiet
/// (the normative quiet-release rule, module docs).
/// The wal-writer thread's local file state — owned exclusively by the
/// writer loop; foreground threads enqueue records and never touch a file.
struct WriterState {
    active: Option<ActiveFile>,
    active_id: u64,
    /// last durability fsync — the Group-mode per-batch interval check and
    /// the idle-tail fsync live here
    last_fsync: Instant,
}

/// The active file, owned by whichever thread holds the leadership tenure.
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
    /// watermark: records handed to the OS. Published by the leader with a
    /// Release `fetch_max`; waiters check it lock-free (spin) so a publish
    /// costs the waiters no mutex traffic
    written_lsn: AtomicU64,
    /// watermark: records fdatasynced (same protocol)
    durable_lsn: AtomicU64,
    /// the pending queue; held only for memcpy + push / swap (never I/O)
    queue: Mutex<Queue>,
    /// free payload slots: encoded records are written into reused buffers
    /// and slots return here after their group is written — the append →
    /// frame → write path performs zero heap allocations in steady state
    slot_pool: Mutex<Vec<Vec<u8>>>,
    /// followers park here for a watermark publish, failure, or shutdown
    done_cv: Condvar,
    /// appenders park here on backpressure
    space_cv: Condvar,
    /// the wal-writer thread parks here when the pending queue is empty
    staged_cv: Condvar,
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
    /// the generation the wal-writer thread currently holds open; GC never
    /// unlinks a generation ≥ this (the file may still be open for appends
    /// — a tag-N straggler routed by P0 to the active file would otherwise
    /// be lost to an unlink)
    active_generation: AtomicU64,
    /// wal-writer join handle, taken and joined by shutdown_and_join
    writer: Mutex<Option<JoinHandle<()>>>,
    /// LOCK file — held for the manager's lifetime
    _lock_file: File,
}

impl WalShared {
    /// Lock-free watermark check (Acquire): the leader publishes with a
    /// Release fetch_max after its `write()`s return, so a covered lsn
    /// means the record's bytes are in the kernel
    fn covers(&self, lsn: u64, mode: WalSyncMode) -> bool {
        match mode {
            | WalSyncMode::Group | WalSyncMode::Off => {
                self.written_lsn.load(Ordering::Acquire) >= lsn
            },
            | WalSyncMode::PerCommit => self.durable_lsn.load(Ordering::Acquire) >= lsn,
        }
    }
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
        let opened = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .read(true)
            .open(&path);
        let file = match opened {
            | Ok(file) => file,
            | Err(e) => {
                error!(error = ?e, path = %path.display(), "cannot open WAL lock file");
                return Err(CesiumError::InitializationError(format!(
                    "cannot open WAL lock file {}: {e}",
                    path.display()
                )));
            },
        };
        #[cfg(unix)]
        {
            // SAFETY: plain flock on a valid fd; LOCK_NB makes contention a
            // clean failure rather than a hang.
            let r = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
            if r != 0 {
                let e = Error::last_os_error();
                error!(
                    path = %path.display(),
                    error = ?e,
                    "wal LOCK flock failed (held by another process?)"
                );
                return Err(CesiumError::InitializationError(format!(
                    "another process appears to hold the WAL lock {}: {e}",
                    path.display()
                )));
            }
        }
        #[cfg(not(unix))]
        {
            // Windows: std's cross-platform advisory lock (LockFileEx under
            // the hood) — same try-semantics as the unix flock above.
            match file.try_lock() {
                | Ok(()) => {},
                | Err(e) => {
                    error!(
                        path = %path.display(),
                        error = ?e,
                        "wal LOCK failed (held by another process?)"
                    );
                    return Err(CesiumError::InitializationError(format!(
                        "another process appears to hold the WAL lock {}: {e}",
                        path.display()
                    )));
                },
            }
        }
        Ok(WalLock { file })
    }
}

/// Handle to the WAL. Cheap to clone; all methods are thread-safe.
#[derive(Clone)]
pub struct WalManager {
    shared: Arc<WalShared>,
}

pub(crate) fn fsync_dir(path: &Path) -> IoResult<()> {
    let opened = File::open(path);
    let d = match opened {
        | Ok(d) => d,
        | Err(e) => return Err(e),
    };
    d.sync_all()
}

/// Writes `bytes`, looping on short writes and EINTR (write
/// completion rule).
pub(crate) fn write_all_sync<W: Write>(file: &mut W, mut bytes: &[u8]) -> IoResult<()> {
    while !bytes.is_empty() {
        match file.write(bytes) {
            | Ok(0) => {
                return Err(Error::new(ErrorKind::WriteZero, "wal write returned 0"));
            },
            | Ok(n) => bytes = &bytes[n..],
            | Err(e) if e.kind() == ErrorKind::Interrupted => {},
            | Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Preallocates `target` bytes: F_PREALLOCATE on macOS,
/// fallocate on Linux; failure is non-fatal (appends still work; ENOSPC then
/// surfaces on write).
fn preallocate(file: &File, target: u64) {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `fallocate` on a valid open file descriptor only reserves
        // space in place; the result is ignored by contract (failure is
        // non-fatal — ENOSPC then surfaces on write).
        unsafe {
            let _ = libc::fallocate(file.as_raw_fd(), 0, 0, target as i64);
        }
    }
    #[cfg(not(unix))]
    {
        // No portable Windows preallocation; appends still work and ENOSPC
        // surfaces on write, same as the non-fatal fallback above.
        let _ = (file, target);
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let mut store = fstore_t {
            fst_flags: F_ALLOCATECONTIG,
            fst_posmode: F_PEOFPOSMODE,
            fst_offset: 0,
            fst_length: target as off_t,
            fst_bytesalloc: 0,
        };
        // SAFETY: fcntl with a valid fstore_t pointer.
        let r = unsafe { fcntl(file.as_raw_fd(), F_PREALLOCATE, &mut store) };
        if r != 0 {
            let mut store = fstore_t {
                fst_flags: F_ALLOCATEALL,
                fst_posmode: F_PEOFPOSMODE,
                fst_offset: 0,
                fst_length: target as off_t,
                fst_bytesalloc: 0,
            };
            // SAFETY: fcntl with a valid fstore_t pointer.
            unsafe {
                let _ = fcntl(file.as_raw_fd(), F_PREALLOCATE, &mut store);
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
    let opened = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&path);
    let mut file = match opened {
        | Ok(file) => file,
        | Err(e) => return Err(From::from(e)),
    };
    let mut buf = [0u8; HIGHWATER_SIZE];
    buf[0..8].copy_from_slice(HIGHWATER_MAGIC);
    buf[8..16].copy_from_slice(&high.to_le_bytes());
    let crc = crc32c(&buf[8..16]);
    buf[16..20].copy_from_slice(&crc.to_le_bytes());
    match write_all_sync(&mut file, &buf) {
        | Ok(()) => {},
        | Err(e) => return Err(From::from(e)),
    }
    match file.sync_data() {
        | Ok(()) => {},
        | Err(e) => return Err(From::from(e)),
    }
    match fsync_dir(wal_dir) {
        | Ok(()) => {},
        | Err(e) => return Err(From::from(e)),
    }
    Ok(())
}

/// Reads HIGHWATER: the **next unlink candidate** — every generation `<`
/// this value is attested durably flushed and reclaimed (/
/// with a +1 shift so that generation 0, the first memtable id, starts
/// GC-eligible). 0 for a missing, short, or CRC-invalid file — replay is
/// always safe, only slower.
pub fn read_highwater(wal_dir: &Path) -> u64 {
    let Ok(data) = read(wal_dir.join("HIGHWATER")) else {
        return 0;
    };
    if data.len() < HIGHWATER_SIZE || &data[0..8] != HIGHWATER_MAGIC {
        return 0;
    }
    let high = u64::from_le_bytes(match data[8..16].try_into() {
        | Ok(b) => b,
        | Err(_) => unreachable!("slice length statically guaranteed"),
    });
    let crc = u32::from_le_bytes(match data[16..20].try_into() {
        | Ok(b) => b,
        | Err(_) => unreachable!("slice length statically guaranteed"),
    });
    if crc32c(&data[8..16]) != crc {
        return 0;
    }
    high
}

/// Cheap wall-clock stamp for file headers (forensics only, never ordering).
fn hlc_now() -> u64 {
    match SystemTime::now().duration_since(SystemTime::UNIX_EPOCH) {
        | Ok(d) => d.as_nanos() as u64,
        | Err(_) => 0,
    }
}

impl WalManager {
    /// Reads the HIGHWATER mark (0 when absent/invalid).
    pub fn read_high_water(wal_dir: &Path) -> u64 {
        read_highwater(wal_dir)
    }

    /// The filesystem-operation layer (fault-injectable in tests).
    pub(crate) fn io(&self) -> &dyn WalIo {
        self.shared.io.as_ref()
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
            Arc::new(RealWalIo),
        )
    }

    /// [`Self::open`] with an injected I/O layer (fault injection in tests).
    pub fn open_with_io(
        wal_dir: PathBuf,
        opts: WalOptions,
        lock: WalLock,
        active_memtable_id: u64,
        resume: Option<(PathBuf, u64, usize)>,
        io: Arc<dyn WalIo>,
    ) -> Result<WalManager, CesiumError> {
        // reopen the recovered active file (already truncated to valid_end)
        let resume_active = resume.map(|(path, _valid_end, part)| {
            let opened = io.open_rw(&path, false);
            let mut file = match opened {
                | Ok(file) => file,
                | Err(e) => return Err(CesiumError::WalError(WalError::Io(e))),
            };
            // recovery already truncated the file to its last-good offset;
            // logical length is the file's (real) length
            let measured = io.metadata_len(&file);
            let logical_len = match measured {
                | Ok(len) => len,
                | Err(e) => return Err(CesiumError::WalError(WalError::Io(e))),
            };
            // writes continue at the logical end, not at offset 0 (which
            // would overwrite the header)
            let seeked = file.seek(SeekFrom::Start(logical_len));
            match seeked {
                | Ok(_) => {},
                | Err(e) => return Err(CesiumError::WalError(WalError::Io(e))),
            }
            Ok::<ActiveFile, CesiumError>(ActiveFile {
                memtable_id: active_memtable_id,
                part,
                file,
                logical_len,
            })
        });
        let resume_active = match resume_active {
            | Some(Ok(active)) => Some(active),
            | Some(Err(e)) => return Err(e),
            | None => None,
        };

        let initial_gc_next = read_highwater(&wal_dir);
        let shared = Arc::new(WalShared {
            active_generation: AtomicU64::new(active_memtable_id),
            io,
            opts,
            written_lsn: AtomicU64::new(0),
            durable_lsn: AtomicU64::new(0),
            queue: Mutex::new(Queue {
                pending: VecDeque::new(),
                pending_bytes: 0,
                next_lsn: 1,
                rotate_to: None,
                forced_fsync: false,
                closed: false,
            }),
            slot_pool: Mutex::new(Vec::new()),
            done_cv: Condvar::new(),
            space_cv: Condvar::new(),
            staged_cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            failure: Mutex::new(None),
            metrics: WalMetrics::default(),
            gc_backlog: Mutex::new(Vec::new()),
            gc_state: Mutex::new(initial_gc_next),
            writer: Mutex::new(None),
            _lock_file: lock.file,
            wal_dir,
        });

        // SM-W: the wal-writer thread owns every file write — foreground
        // threads enqueue records and (per tier) wait on watermarks; they
        // never touch a file syscall. Joined by shutdown_and_join. The
        // recovered active generation (if any) seeds the writer's state.
        let shared_for_thread = Arc::clone(&shared);
        let spawned = Builder::new()
            .name("wal-writer".into())
            .spawn(move || Self::writer_loop(shared_for_thread, resume_active, active_memtable_id));
        let handle = match spawned {
            | Ok(handle) => handle,
            | Err(e) => {
                error!(error = ?e, "cannot spawn wal writer thread");
                return Err(CesiumError::InitializationError(format!(
                    "cannot spawn wal writer: {e}"
                )));
            },
        };

        *shared.writer.lock() = Some(handle);

        Ok(WalManager { shared })
    }

    /// Appends one logical batch (the whole write batch as `WalOp`s) tagged
    /// for the memtable generation the writer will insert into. Returns `Ok`
    /// only when the mode's watermark covers the record (, Group failure
    /// semantics per
    pub fn append(&self, target_memtable_id: u64, ops: &[WalOp]) -> Result<(), CesiumError> {
        self.append_encoded(target_memtable_id, |buf| encode_batch_into(ops, buf))
    }

    /// Core append: encodes the batch into a reused pool slot (zero heap
    /// allocations in steady state), assigns its lsn, and either leads the
    /// group write or waits for the mode's watermark.
    fn append_encoded(
        &self,
        target_memtable_id: u64,
        fill: impl FnOnce(&mut Vec<u8>),
    ) -> Result<(), CesiumError> {
        if self.shared.failed.load(Ordering::Acquire) {
            error!("wal append rejected: sticky failure from a previous group error");
            return Err(CesiumError::WalError(WalError::StickyFailure));
        }
        if self.shared.shutdown.load(Ordering::Acquire) {
            error!("wal append rejected: shutdown in progress");
            return Err(CesiumError::WalError(WalError::ShuttingDown));
        }
        self.shared.metrics.appends.fetch_add(1, Ordering::Relaxed);

        let mode = self.shared.opts.sync_mode;

        // Pacing zone (write-tail fix): between the soft line (half the
        // buffer) and the hard cap, ingest paces itself to the drain rate
        // with ONE graded sleep per append, then proceeds. The old shape —
        // run at full speed until the cap, then park EVERY writer until the
        // wal-writer drains tens of MiB — produced 0.6–2 s all-writer
        // stalls whenever a flush/compaction I/O storm slowed the drain
        // (measured P99.99 ≈ 0.9 s; slowest single op 1.6 s, 100% inside
        // this append). Self-regulating: backlog grows → zone deepens →
        // pace lengthens → ingest drops to drain rate; backlog drains →
        // pacing eases to zero. The sleep happens OUTSIDE the queue lock
        // so the wal-writer never waits on a paced writer.
        let cap = self.shared.opts.buffer_bytes;
        if cap >= 2 {
            let soft = cap / 2;
            let pending = { self.shared.queue.lock().pending_bytes };
            if pending > soft {
                let zone = (cap - soft) as f64;
                let fill = ((pending - soft) as f64 / zone).clamp(0.0, 1.0);
                let pace_us = 50u64 << ((fill * 5.0) as u32).min(5);
                sleep(Duration::from_micros(pace_us));
            }
        }

        let lsn = {
            let mut q = self.shared.queue.lock();
            // backpressure: park while the pending buffer is over the cap
            // (; parked writers re-check on wake, so a drain
            // that happened while parked is observed promptly)
            while q.pending_bytes > self.shared.opts.buffer_bytes {
                if self.shared.failed.load(Ordering::Acquire) {
                    error!("wal append aborted while parked on backpressure: sticky failure");
                    return Err(CesiumError::WalError(WalError::StickyFailure));
                }
                if self.shared.shutdown.load(Ordering::Acquire) {
                    error!("wal append aborted while parked on backpressure: shutdown");
                    return Err(CesiumError::WalError(WalError::ShuttingDown));
                }
                self.shared
                    .metrics
                    .waiting_writers
                    .fetch_add(1, Ordering::Relaxed);
                // 2ms wake tick: the timeout is a liveness backstop (the
                // leader notifies space_cv on drain); a 100ms tick made
                // every parked writer eat up to a full tick after the
                // backlog had already drained — measured as the dominant
                // process-tier P99.9/P99.99 write-tail component.
                self.shared
                    .space_cv
                    .wait_for(&mut q, Duration::from_millis(2));
                self.shared
                    .metrics
                    .waiting_writers
                    .fetch_sub(1, Ordering::Relaxed);
            }
            // shutdown may have fired while parked
            if self.shared.shutdown.load(Ordering::Acquire) {
                error!("wal append rejected: shutdown observed after backpressure wait");
                return Err(CesiumError::WalError(WalError::ShuttingDown));
            }

            let lsn = q.next_lsn;
            q.next_lsn += 1;
            let mut slot = match self.shared.slot_pool.lock().pop() {
                | Some(s) => s,
                | None => {
                    error!("wal slot pool empty, defaulting to a fresh buffer");
                    Vec::new()
                },
            };
            fill(&mut slot);
            let len = slot.len();
            q.pending_bytes += len;
            q.pending.push_back(PendingRecord {
                target: target_memtable_id,
                lsn,
                payload: slot,
            });
            lsn
        };

        // All file writes belong to the wal-writer thread (SM-W): wake it,
        // then wait for this record's tier watermark.
        self.shared.staged_cv.notify_one();

        // Off: `Ok` = queued — the record is in the pending queue and will
        // reach the file on the wal-writer thread. Process-crash durability
        // only, by contract.
        if mode == WalSyncMode::Off {
            return Ok(());
        }

        // Group / PerCommit: wait for the mode's watermark. A short
        // lock-free spin resolves most waits within one writer batch;
        // parking on done_cv is the fallback with a 5ms liveness backstop.
        // The wal-writer thread notifies on every watermark advance.
        loop {
            if self.shared.covers(lsn, mode) {
                return Ok(());
            }
            if self.shared.failed.load(Ordering::Acquire) {
                error!(
                    lsn,
                    "wal append failed: sticky failure while waiting for watermark"
                );
                return Err(CesiumError::WalError(WalError::StickyFailure));
            }
            if self.shared.shutdown.load(Ordering::Acquire) {
                if self.shared.covers(lsn, mode) {
                    return Ok(());
                }
                error!(lsn, "wal append aborted: shutdown before watermark");
                return Err(CesiumError::WalError(WalError::ShuttingDown));
            }
            let deadline = Instant::now() + WATERMARK_SPIN;
            while Instant::now() < deadline {
                spin_loop();
                if self.shared.covers(lsn, mode) {
                    return Ok(());
                }
            }
            let mut q = self.shared.queue.lock();
            self.shared
                .metrics
                .waiting_writers
                .fetch_add(1, Ordering::Relaxed);
            self.shared
                .done_cv
                .wait_for(&mut q, Duration::from_millis(5));
            self.shared
                .metrics
                .waiting_writers
                .fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Appends one logical batch encoded directly from the memtable-facing
    /// `(KeyBytes, ValueBytes)` form — the zero-intermediate write path used
    /// by `DbInner::batch` (no `Vec<WalOp>`, no per-op enum). Byte-identical
    /// payload to [`Self::append`].
    pub fn append_batch(
        &self,
        target_memtable_id: u64,
        batch: &[(KeyBytes, ValueBytes)],
    ) -> Result<(), CesiumError> {
        self.append_encoded(target_memtable_id, |buf| encode_batch_kv_into(batch, buf))
    }

    /// Rotation request from `new_memtable`: one flag set under the queue
    /// lock, nothing else — this runs with the OUTER state mutex held, so
    /// it must never block on I/O or on leadership. The flag is consumed
    /// by the wal-writer thread at its next cycle.
    pub fn request_rotate(&self, next_memtable_id: u64) {
        let mut q = self.shared.queue.lock();
        q.rotate_to = Some(match q.rotate_to {
            | Some(r) => r.max(next_memtable_id),
            | None => next_memtable_id,
        });
        self.shared.staged_cv.notify_one();
    }

    /// Durability barrier: forces an fsync of the tail and
    /// waits until `durable_lsn` covers everything appended before this call.
    /// Cheap (no flush, no rotation) and exact.
    pub fn sync_tail(&self) -> Result<(), CesiumError> {
        if self.shared.failed.load(Ordering::Acquire) {
            error!("wal sync_tail failed: sticky failure from a previous group error");
            return Err(CesiumError::WalError(WalError::StickyFailure));
        }
        let target = {
            let mut q = self.shared.queue.lock();
            if q.closed {
                // shutdown drain already fsynced everything written before it
                return Ok(());
            }
            q.forced_fsync = true;
            q.next_lsn - 1
        };
        self.shared.staged_cv.notify_one();
        loop {
            if self.shared.durable_lsn.load(Ordering::Acquire) >= target {
                return Ok(());
            }
            if self.shared.failed.load(Ordering::Acquire) {
                error!(
                    target_lsn = target,
                    "wal sync_tail failed: sticky failure while waiting for durability"
                );
                return Err(CesiumError::WalError(WalError::StickyFailure));
            }
            if self.shared.shutdown.load(Ordering::Acquire) {
                // the wal-writer's shutdown drain fsyncs everything written
                // before shutdown was requested; if this target predates
                // that, it is covered
                if self.shared.durable_lsn.load(Ordering::Acquire) >= target &&
                    self.shared.queue.lock().closed
                {
                    return Ok(());
                }
                error!(
                    target_lsn = target,
                    "wal sync_tail aborted: shutdown before durability"
                );
                return Err(CesiumError::WalError(WalError::ShuttingDown));
            }
            let mut q = self.shared.queue.lock();
            self.shared
                .done_cv
                .wait_for(&mut q, Duration::from_millis(5));
        }
    }

    /// Signals shutdown: the wal-writer thread performs its final drain
    /// (write pending + rotation + tail fsync + close); followers and
    /// parkers wake. Idempotent.
    pub fn shutdown(&self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.staged_cv.notify_one();
        self.shared.done_cv.notify_all();
        self.shared.space_cv.notify_all();
    }

    /// `shutdown` + final drain + join the ticker. State shutdown calls
    /// this so the flock is released only after the tail is durable.
    /// Joins exactly once; later calls are no-ops.
    pub fn shutdown_and_join(&self) {
        self.shutdown();
        // the wal-writer thread performs the final drain (write pending +
        // rotation + tail fsync + close) once it observes the shutdown
        // flag; join it so the flock is released only after the tail is
        // durable. Joins exactly once; later calls are no-ops.
        let handle = self.shared.writer.lock().take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
        self.shared.done_cv.notify_all();
        self.shared.space_cv.notify_all();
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
            avg_fsync_ns: match fsync_ns.checked_div(fsyncs) {
                | Some(v) => v,
                | None => 0,
            },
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

    /// Whether flushed segments must be fsync-attested before their
    /// memtable's WAL generation may be reclaimed.
    ///
    /// Group/PerCommit: yes — the WAL tail is fsynced, so acked ops below
    /// the reclaim line survive power loss ONLY through the attested
    /// segment; reclaiming without the attest would silently downgrade
    /// their durability.
    ///
    /// Off: no — the WAL itself is never fsynced in this tier, so acked
    /// ops already carry no power-loss guarantee and the attest buys
    /// nothing the contract promises. The attest is the largest
    /// synchronous I/O burst in the engine (a whole segment forced through
    /// the device in one go, 16×/fill), and during each burst the device
    /// saturates and the wal-writer's own writes stall behind it — the
    /// measured write tail. Skipping it here changes no guarantee either
    /// way: process-crash survival comes from the page cache, power loss
    /// was already lossy.
    pub fn flush_attest_required(&self) -> bool {
        self.shared.opts.sync_mode != WalSyncMode::Off
    }

    // ------------------------------------------------------------------
    // leader / ticker
    // ------------------------------------------------------------------

    /// Runs groups until the queue is quiet, then releases the leadership
    /// tenure. The quiet-check and the tenure release share one queue
    /// critical section (the normative quiet-release rule, module docs):
    /// a record pushed after the check finds the tenure free and leads its
    /// own group — no lost record, no stranded queue.
    /// SM-W: the wal-writer thread. Owns every file write: drains the
    /// pending queue, writes batches to the active generation, publishes
    /// `written_lsn`, rotates at segment size or memtable generation, and
    /// fsyncs per durability tier. Foreground threads enqueue records and
    /// (per tier) wait on watermarks — they never touch a file syscall.
    /// SM-W: the wal-writer thread. Owns every file write: drains the
    /// pending queue, writes batches to the active generation, publishes
    /// `written_lsn`, rotates at segment size or memtable generation, and
    /// fsyncs per durability tier. Foreground threads enqueue records and
    /// (per tier) wait on watermarks — they never touch a file syscall.
    fn writer_loop(
        shared: Arc<WalShared>,
        resume_active: Option<ActiveFile>,
        active_memtable_id: u64,
    ) {
        become_background_thread();
        let mut state = WriterState {
            active: resume_active,
            active_id: active_memtable_id,
            last_fsync: Instant::now(),
        };
        let mode = shared.opts.sync_mode;
        let idle_tick = if mode == WalSyncMode::Group {
            (shared.opts.fsync_interval / 2).max(Duration::from_millis(1))
        } else {
            Duration::from_millis(50)
        };

        // scratch vectors are reused across groups (zero heap allocations
        // in steady state — the group cycle drains them back to the pool)
        LEADER_SCRATCH.with(|scratch| {
            let mut scratch = scratch.borrow_mut();
            let scratch_ref: &mut LeaderScratch = &mut scratch;
            let LeaderScratch {
                staging,
                written_slots,
            } = scratch_ref;

            loop {
                let rotate_to: u64;
                let force_fsync;
                let shutdown_now;
                let drain_now: bool;
                let do_exit;
                {
                    let mut q = shared.queue.lock();

                    // SLEEPING edge: park until there is work (records,
                    // rotation, forced fsync) or shutdown. The timeout is
                    // the Group idle-tail fsync granularity / a liveness
                    // backstop otherwise.
                    // NB: the predicate reads the QUEUE (pending records,
                    // rotation, forced fsync), never the scratch staging —
                    // staging is drained to empty after every group and is
                    // always true here; a queue-checking predicate is the
                    // only thing that lets the writer wake for appends.
                    // Group idle-tail fsync falls due ⇒ wake too
                    while q.pending.is_empty() &&
                        !q.forced_fsync &&
                        !shared.shutdown.load(Ordering::Acquire) &&
                        !(mode == WalSyncMode::Group &&
                            state.active.is_some() &&
                            shared.written_lsn.load(Ordering::Acquire) >
                                shared.durable_lsn.load(Ordering::Acquire) &&
                            state.last_fsync.elapsed() >= shared.opts.fsync_interval)
                    {
                        shared.staged_cv.wait_for(&mut q, idle_tick);
                    }

                    // Chunked drain: take a bounded group (bytes) per lock
                    // hold. Draining a storm-deep queue in one hold moved
                    // 500K+ records under the mutex and stalled every
                    // appender behind it for tens of ms (measured 20-28ms
                    // residual tail); a bounded pop_front loop keeps the
                    // hold ~µs and smooths the disk write pattern too. The
                    // writer loop just comes back for the next chunk.
                    let mut drained_bytes = 0usize;
                    while !q.pending.is_empty() && drained_bytes < WAL_GROUP_CHUNK_BYTES {
                        let rec = match q.pending.pop_front() {
                            | Some(rec) => rec,
                            | None => break,
                        };
                        drained_bytes += rec.payload.len();
                        staging.push(rec);
                    }
                    q.pending_bytes -= drained_bytes;
                    force_fsync = replace(&mut q.forced_fsync, false);
                    shutdown_now = shared.shutdown.load(Ordering::Acquire);
                    drain_now = shutdown_now && !q.closed;
                    // Rotation-before-routing needs records in the same
                    // group as the rotation: consuming `rotate_to` with an
                    // empty queue would rotate to the next generation
                    // EARLY, and a tag-straddling straggler arriving after
                    // would land in the wrong generation's file (wrong
                    // memtable on replay). The rotation rides with the
                    // next record — or the shutdown drain.
                    // Rotation-before-routing needs records in the SAME
                    // group as the rotation: consume `rotate_to` only when
                    // this group carries records (staging). Consuming it
                    // with an empty group rotates EARLY, and a later
                    // tag-straddling straggler would land in the wrong
                    // generation's file (wrong memtable on replay).
                    rotate_to = if !staging.is_empty() || (shutdown_now && !q.closed) {
                        match q.rotate_to.take() {
                            | Some(r) => r,
                            | None => 0,
                        }
                    } else {
                        0
                    };
                    if !staging.is_empty() {
                        // the drain freed pending capacity
                        shared.space_cv.notify_all();
                    }

                    // final close: everything drained and shutdown was
                    // requested — tail fsync, mark the queue closed, wake
                    // everyone, exit. Idempotent via `closed`.
                    if shutdown_now && staging.is_empty() && rotate_to == 0 && !q.closed {
                        if let Some(af) = state.active.take() {
                            let _ = shared.io.sync_data(&af.file);
                        }
                        shared.active_generation.store(u64::MAX, Ordering::Release);
                        q.closed = true;
                        shared.done_cv.notify_all();
                        shared.space_cv.notify_all();
                        do_exit = true;
                    } else {
                        do_exit = shutdown_now && q.closed && staging.is_empty() && rotate_to == 0;
                    }
                    if do_exit {
                        drop(q);
                        return;
                    }
                }

                // idle-tail fsync (Group): nothing to write but unsynced
                // bytes remain — bound the power-loss window even when
                // writes have stopped.
                if staging.is_empty() && rotate_to == 0 && !force_fsync {
                    if mode == WalSyncMode::Group &&
                        state.active.is_some() &&
                        shared.written_lsn.load(Ordering::Acquire) >
                            shared.durable_lsn.load(Ordering::Acquire) &&
                        state.last_fsync.elapsed() >= shared.opts.fsync_interval
                    {
                        if Self::fsync_active(&shared, &mut state.active) {
                            let w = shared.written_lsn.load(Ordering::Acquire);
                            shared.durable_lsn.fetch_max(w, Ordering::Release);
                            shared.done_cv.notify_all();
                        }
                        state.last_fsync = Instant::now();
                    }
                    continue;
                }

                // ONE process_group call per group (D6/R2-5): the
                // historical double call phantom-counted a group per
                // rotation and issued a second real fdatasync whenever the
                // force flag was set (2× device latency on sync_tail and
                // shutdown drains).
                Self::process_group(
                    &shared,
                    &mut state,
                    staging,
                    written_slots,
                    rotate_to,
                    force_fsync || drain_now || shutdown_now,
                    drain_now || shutdown_now,
                );
                // the wal-writer thread is the only watermark publisher, so
                // it owns the waiter wake (waiters park on done_cv with a
                // 5ms liveness backstop)
                shared.done_cv.notify_all();

                // Group: interval fsync after a group when the window
                // elapsed (under load this is the per-group bound; the
                // idle-tail check above covers between groups).
                if mode == WalSyncMode::Group &&
                    state.last_fsync.elapsed() >= shared.opts.fsync_interval &&
                    shared.written_lsn.load(Ordering::Acquire) >
                        shared.durable_lsn.load(Ordering::Acquire) &&
                    Self::fsync_active(&shared, &mut state.active)
                {
                    let w = shared.written_lsn.load(Ordering::Acquire);
                    shared.durable_lsn.fetch_max(w, Ordering::Release);
                    shared.done_cv.notify_all();
                    state.last_fsync = Instant::now();
                }
            }
        })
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
                shared.done_cv.notify_all();
                shared.space_cv.notify_all();
                false
            },
        }
    }

    fn process_group(
        shared: &Arc<WalShared>,
        state: &mut WriterState,
        staging: &mut Vec<PendingRecord>,
        written_slots: &mut Vec<Vec<u8>>,
        rotate_to: u64,
        force_fsync: bool,
        final_drain: bool,
    ) -> GroupOutcome {
        let mut outcome = GroupOutcome::default();

        // max lsn in DRAIN order (before the stable tag sort reorders rows)
        let group_max_lsn = match staging.iter().map(|r| r.lsn).max() {
            | Some(max) => max,
            | None => 0,
        };
        if staging.is_empty() && rotate_to == 0 && !force_fsync {
            return outcome;
        }

        // stable sort by tag: per-target lsn order preserved, ascending
        // targets first — replaces the per-group BTreeMap
        staging.sort_by_key(|r| r.target);
        let split = staging.partition_point(|r| r.target <= state.active_id);

        let mut write_error: Option<WalError> = None;

        // lazy creation for fresh DBs
        if split > 0 && state.active.is_none() {
            match Self::open_generation(shared, state.active_id, 0) {
                | Ok(af) => state.active = Some(af),
                | Err(e) => write_error = Some(e),
            }
        }
        if write_error.is_none() {
            for record in &mut staging[..split] {
                let Some(af) = state.active.as_mut() else {
                    write_error = Some(WalError::Io(Error::other("wal active file missing")));
                    break;
                };
                let framed_len = FRAME_BUF.with(|buf| {
                    let mut buf = buf.borrow_mut();
                    buf.clear();
                    fragment_into(&record.payload, af.logical_len, &mut buf);
                    let len = buf.len();
                    match shared.io.write_all(&mut af.file, &buf) {
                        | Ok(()) => {},
                        | Err(e) => return Err(e),
                    }
                    Ok(len)
                });
                match framed_len {
                    | Ok(len) => {
                        af.logical_len += len as u64;
                        shared
                            .metrics
                            .bytes_written
                            .fetch_add(len as u64, Ordering::Relaxed);
                        outcome.wrote = true;
                        written_slots.push(take(&mut record.payload));
                    },
                    | Err(e) => {
                        write_error = Some(WalError::Io(e));
                        break;
                    },
                }
            }
            // secondary rotation at segment size: same generation, next
            // part — sorts after its parent on replay
            if write_error.is_none() &&
                let Some(af) = state.active.as_ref() &&
                af.logical_len >= shared.opts.segment_size
            {
                let next_part = af.part + 1;
                let memtable_id = af.memtable_id;
                if let Some(old) = state.active.take() &&
                    let Err(e) = shared.io.sync_data(&old.file)
                {
                    write_error = Some(WalError::Io(e));
                }
                if write_error.is_none() {
                    match Self::open_generation(shared, memtable_id, next_part) {
                        | Ok(af) => state.active = Some(af),
                        | Err(e) => write_error = Some(e),
                    }
                }
            }
        }

        // rotation-before-routing: open active+1 ..= rotate_to so every
        // tag <= rotate_to names an open-or-closed file, never a pending one
        if write_error.is_none() && rotate_to > state.active_id {
            while state.active_id < rotate_to {
                let next_gen = state.active_id + 1;
                if let Some(old) = state.active.take() &&
                    let Err(e) = shared.io.sync_data(&old.file)
                {
                    write_error = Some(WalError::Io(e));
                    // restore: the old file stays active; the rotation
                    // retries on the next group
                    state.active = Some(old);
                    break;
                }
                match Self::open_generation(shared, next_gen, 0) {
                    | Ok(new_af) => {
                        state.active = Some(new_af);
                        state.active_id = next_gen;
                        shared.active_generation.store(next_gen, Ordering::Release);
                    },
                    | Err(e) => {
                        write_error = Some(e);
                        break;
                    },
                }
            }
        }

        // route the rest: tag == active -> its file; tag < active (closed)
        // -> newest open (>= tag: P0); tag > active impossible — the
        // rotation opened everything up to the snapshot's rotate_to
        if write_error.is_none() {
            for record in &mut staging[split..] {
                let Some(af) = state.active.as_mut() else {
                    write_error = Some(WalError::Io(Error::other("wal active file missing")));
                    break;
                };
                let framed_len = FRAME_BUF.with(|buf| {
                    let mut buf = buf.borrow_mut();
                    buf.clear();
                    fragment_into(&record.payload, af.logical_len, &mut buf);
                    let len = buf.len();
                    match shared.io.write_all(&mut af.file, &buf) {
                        | Ok(()) => {},
                        | Err(e) => return Err(e),
                    }
                    Ok(len)
                });
                match framed_len {
                    | Ok(len) => {
                        af.logical_len += len as u64;
                        shared
                            .metrics
                            .bytes_written
                            .fetch_add(len as u64, Ordering::Relaxed);
                        outcome.wrote = true;
                        written_slots.push(take(&mut record.payload));
                    },
                    | Err(e) => {
                        write_error = Some(WalError::Io(e));
                        break;
                    },
                }
            }
        }

        // group failure semantics: wake the group with Err, publish no
        // watermark, set the sticky flag
        if let Some(err) = write_error {
            let mut failure = shared.failure.lock();
            if failure.is_none() {
                *failure = Some(err);
            }
            drop(failure);
            shared.failed.store(true, Ordering::Release);
            {
                let mut q = shared.queue.lock();
                q.pending.clear();
                q.pending_bytes = 0;
            }
            // every payload buffer moves back to the pool — post-failure
            // bytes are irrelevant; replay is idempotent
            shared.slot_pool.lock().extend(written_slots.drain(..));
            shared
                .slot_pool
                .lock()
                .extend(staging.drain(..).map(|r| r.payload));
            shared.done_cv.notify_all();
            shared.space_cv.notify_all();
            return outcome;
        }

        // publish written watermark (Release fetch_max: waiters check
        // the atomic lock-free — no notify here; the tenure release, the
        // durable advance, failure, or shutdown will wake whoever needs it)
        shared
            .written_lsn
            .fetch_max(group_max_lsn, Ordering::Release);

        // every payload buffer moves back to the pool — the group is
        // written, and staging MUST empty so the leader loop's quiet check
        // can fire (a non-empty staging here loops forever). Taken-empty
        // shells (capacity 0) are dropped: a zero-capacity slot re-grows
        // from scratch on every encode, which reintroduces ~6 allocations
        // per record.
        written_slots.retain(|v| v.capacity() > 0);
        shared.slot_pool.lock().extend(written_slots.drain(..));
        staging.retain(|r| r.payload.capacity() > 0);
        shared
            .slot_pool
            .lock()
            .extend(staging.drain(..).map(|r| r.payload));

        // fsync per mode (/PerCommit every group; forced
        // (sync_tail); final drain; Off only at final drain. Group's
        // interval fsync lives in the leader loop's time-check + ticker.
        let need_fsync = force_fsync ||
            shared.opts.sync_mode == WalSyncMode::PerCommit ||
            (shared.opts.sync_mode == WalSyncMode::Off && final_drain);
        if need_fsync && Self::fsync_active(shared, &mut state.active) {
            outcome.fsynced = true;
            // the fdatasync covers the WHOLE active file: every byte handed
            // to the OS so far is now durable — not just this group's
            let w = shared.written_lsn.load(Ordering::Acquire);
            shared.durable_lsn.fetch_max(w, Ordering::Release);
            shared.done_cv.notify_all();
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
        let opened = shared.io.open_rw(&path, true);
        let mut file = match opened {
            | Ok(file) => file,
            | Err(e) => return Err(From::from(e)),
        };
        let measured = shared.io.metadata_len(&file);
        let on_disk_len = match measured {
            | Ok(len) => len,
            | Err(e) => return Err(From::from(e)),
        };
        let is_new = on_disk_len == 0;
        let logical_len = if is_new {
            let header = FileHeader::new(memtable_id, hlc_now());
            match shared.io.write_all(&mut file, &header.encode()) {
                | Ok(()) => {},
                | Err(e) => return Err(From::from(e)),
            }
            preallocate(&file, 8 * 1024 * 1024);
            // Durability of the new file's directory entry belongs to the
            // durability tier: Off promises only process-crash survival
            // (page cache), so paying a synchronous sync_data + fsync_dir
            // here — on the writer thread mid-append — stalled every roll
            // for tens of milliseconds. Group/PerCommit keep it: their ack
            // contract is power-loss durability.
            if shared.opts.sync_mode != WalSyncMode::Off {
                match shared.io.sync_data(&file) {
                    | Ok(()) => {},
                    | Err(e) => return Err(From::from(e)),
                }
                match shared.io.fsync_dir(&shared.wal_dir) {
                    | Ok(()) => {},
                    | Err(e) => return Err(From::from(e)),
                }
            }
            FILE_HEADER_SIZE as u64
        } else {
            on_disk_len
        };
        // writes must go to the logical length, not to EOF (preallocation
        // extended the file). Seek explicitly.
        let seeked = file.seek(SeekFrom::Start(logical_len));
        match seeked {
            | Ok(_) => {},
            | Err(e) => return Err(From::from(e)),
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
pub(crate) fn fsync_segment_tree(segment_dir: &Path, io: &dyn WalIo) -> IoResult<()> {
    // segment files
    let names = match io.read_dir_names(segment_dir) {
        | Ok(names) => names,
        | Err(e) => return Err(e),
    };
    for name in names {
        let p = segment_dir.join(&name);
        if p.is_file() {
            let opened = io.open_read(&p);
            let f = match opened {
                | Ok(f) => f,
                | Err(e) => return Err(e),
            };
            match io.sync_data(&f) {
                | Ok(()) => {},
                | Err(e) => return Err(e),
            }
        }
    }
    // segments/<id>/ and segments/
    match io.fsync_dir(segment_dir) {
        | Ok(()) => {},
        | Err(e) => return Err(e),
    }
    if let Some(parent) = segment_dir.parent() {
        match io.fsync_dir(parent) {
            | Ok(()) => {},
            | Err(e) => return Err(e),
        }
    }
    Ok(())
}
