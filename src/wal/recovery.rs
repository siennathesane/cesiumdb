// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! WAL recovery.
//!
//! Algorithm: list → **unlink sweep of files ≤ HIGHWATER** (their flush is
//! exactly what HIGHWATER attests; this is what makes a crash in the
//! HIGHWATER-written→unlink window self-healing, → replay the rest
//! in (parent, part) order → quarantine torn tails (`.corrupt` + truncate +
//! fsync) → derive ids so they never rewind. The integrity
//! check (manifest-referenced segments exist) runs in `DbStorageState::new`
//! *before* this sweep — fail-open recovery must never meet destructive
//! code.

use std::{
    io::{
        ErrorKind,
        Read,
        Write,
    },
    path::{
        Path,
        PathBuf,
    },
};

use super::{
    WalIo,
    format::{
        Record,
        WalOp,
        corrupt_file_name,
        decode_batch,
        parse_file_name,
        scan_file,
    },
};
use crate::infra::errs::{
    CesiumError,
    WalError,
};

/// One recovered memtable generation's records, in file order.
#[derive(Debug)]
pub struct RecoveryFile {
    pub memtable_id: u64,
    /// Decoded batches in order; each is replayed with `put_batch`.
    pub batches: Vec<Vec<WalOp>>,
}

/// Recovery outcome.
#[derive(Debug, Default)]
pub struct RecoveryStats {
    /// Files ≤ HIGHWATER removed by the recovery unlink sweep.
    pub swept_files: u64,
    /// Files replayed (parents remaining above HIGHWATER).
    pub replayed_files: u64,
    /// Files moved to `.corrupt` (torn tail or header mismatch).
    pub quarantined_files: u64,
    pub batches: u64,
    pub ops: u64,
    pub bytes: u64,
    /// max(HIGHWATER, max parent id seen on disk)
    pub high: u64,
    /// id for the live (recovered or fresh) memtable: the newest remaining
    /// parent, or `high` when the directory is empty (— ids never
    /// rewind).
    pub live_memtable_id: u64,
    /// `max(high, parents…, live…) + 1` — the id of the memtable created by
    /// the first post-recovery swap.
    pub next_memtable_id: u64,
    /// Resume info for the committer: (path, valid_end, part) of the live
    /// memtable's active file — the last part of the newest remaining parent
    ///. `None` when nothing remains (lazy fresh file).
    pub resume_active: Option<(PathBuf, u64, usize)>,
}

/// Reads a whole file through the injectable I/O layer.
fn read_file(io: &dyn WalIo, path: &Path) -> Result<Vec<u8>, WalError> {
    let opened = io.open_read(path);
    let mut f = match opened {
        | Ok(f) => f,
        | Err(e) => return Err(WalError::Io(e)),
    };
    let mut buf = Vec::new();
    match f.read_to_end(&mut buf) {
        | Ok(_) => {},
        | Err(e) => return Err(WalError::Io(e)),
    }
    Ok(buf)
}

/// Lists WAL data files as `(parent, part, path)`, sorted; `.corrupt` never
/// matches.
fn list_files(io: &dyn WalIo, wal_dir: &Path) -> Vec<(u64, usize, PathBuf)> {
    let mut files = Vec::new();
    let names = match io.read_dir_names(wal_dir) {
        | Ok(names) => names,
        | Err(_) => {
            tracing::error!("wal recovery: read_dir failed; treating wal dir as empty");
            Vec::new()
        },
    };
    for name in names {
        if let Some((id, part)) = parse_file_name(&name) {
            let part = match part {
                | Some(p) => p,
                | None => 0,
            };
            files.push((id, part, wal_dir.join(&name)));
        }
    }
    files.sort();
    files
}

/// Runs recovery. `high` is the HIGHWATER mark (0 when absent/invalid).
/// Returns the per-generation records plus stats; `state.rs` rebuilds
/// memtables from `files` (freeze+queue for every parent except the newest;
/// the newest becomes the live memtable).
pub fn recover(
    io: &dyn WalIo,
    wal_dir: &Path,
    high: u64,
) -> Result<(Vec<RecoveryFile>, RecoveryStats), CesiumError> {
    let mut stats = RecoveryStats {
        high,
        ..Default::default()
    };
    let mut all = list_files(io, wal_dir);

    // recovery unlink sweep: files ≤ high are attested flushed.
    // Integrity gating already happened in the caller.
    let mut kept: Vec<(u64, usize, PathBuf)> = Vec::new();
    let mut swept = false;
    for (id, part, path) in all.drain(..) {
        // `high` is the next unlink candidate (last GC'd + 1): every
        // generation < high is attested durably flushed
        if id < high {
            match io.remove(&path) {
                | Ok(()) => {
                    stats.swept_files += 1;
                    swept = true;
                },
                | Err(e) if e.kind() == ErrorKind::NotFound => {},
                | Err(e) => {
                    return Err(CesiumError::WalError(WalError::Io(e)));
                },
            }
        } else {
            kept.push((id, part, path));
        }
    }
    if swept {
        match io.fsync_dir(wal_dir) {
            | Ok(()) => {},
            | Err(e) => return Err(CesiumError::WalError(WalError::Io(e))),
        }
    }

    // replay the remaining parents in ascending order
    let mut files: Vec<RecoveryFile> = Vec::new();
    let mut max_parent_seen: u64 = 0;
    let mut last_file: Option<(u64, usize, PathBuf, u64)> = None;

    let mut idx = 0usize;
    while idx < kept.len() {
        let parent = kept[idx].0;
        let mut batches: Vec<Vec<WalOp>> = Vec::new();
        // all parts of this parent
        while idx < kept.len() && kept[idx].0 == parent {
            let (_, part, path) = kept[idx].clone();
            max_parent_seen = max_parent_seen.max(parent);
            let read = read_file(io, &path);
            let data = match read {
                | Ok(data) => data,
                | Err(e) => return Err(From::from(e)),
            };
            match scan_file(&path, &data, parent) {
                | Ok(scan) => {
                    for record in &scan.records {
                        let Record::Batch(payload) = record;
                        let decoded = decode_batch(payload);
                        let ops = match decoded {
                            | Ok(ops) => ops,
                            | Err(e) => return Err(From::from(e)),
                        };
                        stats.batches += 1;
                        stats.ops += ops.len() as u64;
                        stats.bytes += payload.len() as u64;
                        batches.push(ops);
                    }
                    if scan.torn_tail {
                        match quarantine_tail(
                            io,
                            wal_dir,
                            &path,
                            parent,
                            part,
                            &data,
                            scan.valid_end,
                        ) {
                            | Ok(()) => {},
                            | Err(e) => return Err(e),
                        }
                        stats.quarantined_files += 1;
                    }
                    last_file = Some((parent, part, path.clone(), scan.valid_end));
                },
                | Err(_header_err) => {
                    // header mismatch/bad magic: rename the whole file aside
                    // and skip — never replay a file whose header
                    // disagrees with its name
                    let corrupt =
                        wal_dir.join(corrupt_file_name(parent, (part != 0).then_some(part)));
                    io.rename(&path, &corrupt);
                    match io.fsync_dir(wal_dir) {
                        | Ok(()) => {},
                        | Err(e) => return Err(CesiumError::WalError(WalError::Io(e))),
                    }
                    stats.quarantined_files += 1;
                },
            }
            idx += 1;
        }
        // a parent whose every part was quarantined at the header level is
        // gone — never materialize an empty memtable for it. A parent with a
        // valid (possibly empty, e.g. freshly rotated) file IS pushed: the
        // newest parent must stay the live generation even when it holds no
        // records yet, so post-recovery writes continue in its file.
        if !batches.is_empty() ||
            last_file
                .as_ref()
                .is_some_and(|(id, _, _, _)| *id == parent)
        {
            files.push(RecoveryFile {
                memtable_id: parent,
                batches,
            });
        }
        stats.replayed_files += 1;
    }

    // id derivation: ids never rewind. `high` is one past the last
    // reclaimed generation: an empty directory therefore has live id =
    // high - 1 (the generation whose file was last reclaimed — exactly what
    // a pre-crash DB would have been on), and the first post-recovery swap
    // allocates exactly `high`, matching the GC cursor.
    let live = match files.last() {
        | Some(f) => f.memtable_id,
        | None => high.saturating_sub(1),
    };
    stats.live_memtable_id = live;
    stats.next_memtable_id = stats
        .high
        .max(max_parent_seen.saturating_add(1))
        .max(live.saturating_add(1));

    // the live memtable's own file stays open as the active WAL file: the
    // last part of the newest remaining parent
    stats.resume_active = last_file.map(|(id, part, path, valid_end)| {
        debug_assert_eq!(id, live);
        (path, valid_end, part)
    });

    stats.replayed_files = files.len() as u64;
    Ok((files, stats))
}

/// Moves the torn tail of `path` (bytes from `valid_end` on) to a `.corrupt`
/// forensics file, truncates the file to `valid_end`, and fsyncs both the
/// file and the directory — before serving writes. A crash before
/// the fsync simply re-runs recovery against the same torn file.
fn quarantine_tail(
    io: &dyn WalIo,
    wal_dir: &Path,
    path: &Path,
    parent: u64,
    part: usize,
    data: &[u8],
    valid_end: u64,
) -> Result<(), CesiumError> {
    let corrupt = wal_dir.join(corrupt_file_name(parent, (part != 0).then_some(part)));
    // copy the discarded tail aside for forensics (best-effort), then
    // truncate + fsync the live file + the directory
    if (valid_end as usize) < data.len() &&
        let Ok(mut f) = io.open_corrupt(&corrupt)
    {
        let _ = f.write_all(&data[valid_end as usize..]);
        let _ = io.sync_data(&f);
    }
    let opened = io.open_rw(path, false);
    let file = match opened {
        | Ok(file) => file,
        | Err(e) => return Err(CesiumError::WalError(WalError::Io(e))),
    };
    match io.set_len(&file, valid_end) {
        | Ok(()) => {},
        | Err(e) => return Err(CesiumError::WalError(WalError::Io(e))),
    }
    match io.sync_data(&file) {
        | Ok(()) => {},
        | Err(e) => return Err(CesiumError::WalError(WalError::Io(e))),
    }
    match io.fsync_dir(wal_dir) {
        | Ok(()) => {},
        | Err(e) => return Err(CesiumError::WalError(WalError::Io(e))),
    }
    Ok(())
}
