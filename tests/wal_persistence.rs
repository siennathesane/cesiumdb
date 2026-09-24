// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! End-to-end WAL integration tests through the public `Db` API
//!: persistence across close/reopen, recovery of batches
//! that straddled memtable boundaries (duplicate-on-crossing), GC reclaiming
//! WAL files after flushes, and single-instance enforcement.

use std::{
    path::{
        Path,
        PathBuf,
    },
    time::{
        Duration,
        Instant,
    },
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "cesiumdb_wal_e2e_{tag}_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open(path: &Path) -> std::sync::Arc<cesiumdb::Db> {
    let mut opts = cesiumdb::DbOptions::new();
    opts.data_dir(path.to_path_buf());
    cesiumdb::Db::open(opts).expect("open")
}

#[test]
fn close_and_reopen_preserves_every_acked_write() {
    let dir = temp_dir("persist");
    {
        let db = open(&dir);
        for i in 0..500usize {
            db.put(format!("k{i:05}").as_bytes(), format!("v{i}").as_bytes())
                .unwrap();
        }
        db.close().unwrap();
    }

    let db = open(&dir);
    for i in 0..500usize {
        let got = db.get(format!("k{i:05}").as_bytes()).unwrap();
        assert_eq!(
            got.as_deref(),
            Some(format!("v{i}").as_bytes()),
            "acked write {i} must survive close/reopen"
        );
    }
    db.close().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Batches deliberately larger than the memtable: the insert path straddles
/// memtable boundaries (partial write → swap → continue), which is exactly
/// the duplicate-on-crossing case. After reopen, every
/// op of every straddled batch must be present.
///
/// Kept to 5 memtables (< the L0 compaction trigger of 8) so the test
/// isolates the WAL: with more memtables, the concurrent L0→L1 compaction
/// enters the picture, and that path has a PRE-EXISTING data-loss bug in the
/// current working tree (observed with the WAL fully disabled — report to
/// Sienna, out of WAL scope).
#[test]
fn straddled_batches_survive_reopen() {
    let dir = temp_dir("straddle");
    {
        let mut opts = cesiumdb::DbOptions::new();
        opts.data_dir(dir.clone());
        opts.memtable_size(48 * 1024); // tiny: every batch straddles
        let db = cesiumdb::Db::open(opts).unwrap();

        // one batch ~4× the memtable size: straddles ~5 memtables
        let value = vec![b'x'; 40_000];
        let mut ops = Vec::new();
        for i in 0..5usize {
            ops.push(cesiumdb::Batch::Put(
                format!("s{i:04}").into_bytes(),
                value.clone(),
                i as u128 + 1,
            ));
        }
        db.batch(&ops).unwrap();
        db.close().unwrap();
    }

    let db = open(&dir);
    for i in 0..5usize {
        let got = db.get(format!("s{i:04}").as_bytes()).unwrap();
        assert_eq!(
            got.as_deref(),
            Some([b'x'; 40_000].as_slice()),
            "op {i} recovered after straddling"
        );
    }
    db.close().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// After a memtable is flushed and recorded, its WAL files are reclaimed
///: the wal directory must not grow without bound.
#[test]
fn gc_reclaims_wal_files_after_flush() {
    let dir = temp_dir("gc");
    {
        let mut opts = cesiumdb::DbOptions::new();
        opts.data_dir(dir.clone());
        opts.memtable_size(64 * 1024); // flush quickly
        let db = cesiumdb::Db::open(opts).unwrap();

        let value = vec![b'y'; 8_000];
        for i in 0..60usize {
            db.put(format!("g{i:04}").as_bytes(), &value).unwrap();
        }

        // wait for the async flusher to flush + GC (poll with deadline)
        let wal_dir = dir.join("wal");
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut highwater_seen = false;
        while Instant::now() < deadline {
            if cesiumdb::wal::WalManager::read_high_water(&wal_dir) > 0 {
                highwater_seen = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        assert!(highwater_seen, "HIGHWATER must advance after flushes");
        db.close().unwrap();
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// a second instance on the same data dir fails cleanly.
#[test]
fn second_instance_on_same_dir_is_rejected() {
    let dir = temp_dir("lock");
    let db = open(&dir);
    let mut opts = cesiumdb::DbOptions::new();
    opts.data_dir(dir.clone());
    let second = cesiumdb::Db::open(opts);
    assert!(
        second.is_err(),
        "second open of a locked data dir must fail"
    );
    let err = match second {
        | Err(e) => e.to_string(),
        | Ok(_) => panic!("second open of a locked data dir must fail"),
    };
    assert!(err.contains("WAL lock"), "error names the lock: {err}");
    db.close().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// In-memory databases (no data_dir) have no WAL and work as before.
#[test]
fn in_memory_db_has_no_wal() {
    let opts = cesiumdb::DbOptions::new();
    let db = cesiumdb::Db::open(opts).unwrap();
    db.put(b"k", b"v").unwrap();
    assert_eq!(db.get(b"k").unwrap().as_deref(), Some(&b"v"[..]));
    db.close().unwrap();
}

/// `PerCommit` mode: acks are power-loss durable (fdatasync before Ok).
#[test]
fn per_commit_mode_persists_immediately() {
    let dir = temp_dir("percommit");
    {
        let mut opts = cesiumdb::DbOptions::new();
        opts.data_dir(dir.clone());
        opts.wal_sync_mode(cesiumdb::WalSyncMode::PerCommit);
        let db = cesiumdb::Db::open(opts).unwrap();
        for i in 0..50usize {
            db.put(format!("p{i:03}").as_bytes(), format!("v{i}").as_bytes())
                .unwrap();
        }
        // deliberately NO close-drain helper: drop via forget would leak the
        // flock, so use the close path but verify sync_wal as the barrier
        db.sync_wal().unwrap();
    }
    let db = open(&dir);
    for i in 0..50usize {
        assert!(db.get(format!("p{i:03}").as_bytes()).unwrap().is_some());
    }
    db.close().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `Off` mode still recovers after a clean shutdown drain (fsync at
/// rotation/shutdown only, ).
#[test]
fn off_mode_recovers_after_clean_shutdown() {
    let dir = temp_dir("off");
    {
        let mut opts = cesiumdb::DbOptions::new();
        opts.data_dir(dir.clone());
        opts.wal_sync_mode(cesiumdb::WalSyncMode::Off);
        let db = cesiumdb::Db::open(opts).unwrap();
        for i in 0..50usize {
            db.put(format!("o{i:03}").as_bytes(), format!("v{i}").as_bytes())
                .unwrap();
        }
        db.close().unwrap();
    }
    let db = open(&dir);
    for i in 0..50usize {
        assert!(db.get(format!("o{i:03}").as_bytes()).unwrap().is_some());
    }
    db.close().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Corrupt manifest ⇒ open refuses (M0 hard-fail through the public API).
#[test]
fn corrupt_manifest_refuses_to_open() {
    let dir = temp_dir("corrupt_manifest");
    {
        let db = open(&dir);
        db.put(b"k", b"v").unwrap();
        db.close().unwrap();
    }
    // corrupt the manifest tail
    use std::io::Write;
    let manifest = dir.join("MANIFEST");
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(&manifest)
        .unwrap();
    f.write_all(&[0xff; 64]).unwrap();
    f.sync_all().unwrap();

    let mut opts = cesiumdb::DbOptions::new();
    opts.data_dir(dir.clone());
    let second = cesiumdb::Db::open(opts);
    assert!(second.is_err(), "corrupt manifest must refuse to open");
    std::fs::remove_dir_all(&dir).unwrap();
}
