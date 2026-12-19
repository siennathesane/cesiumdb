// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Crash harness for the WAL: a child process writes
//! acked records (each acknowledged by an fsynced ledger line) and is
//! SIGKILLed mid-stream; the parent reopens the database and asserts every
//! acked write survived — the at-least-once contract, verified end to end
//! through a real process death (page-cache contents survive SIGKILL, so
//! `Group`-mode acks must recover).

use std::{
    io::BufRead,
    path::PathBuf,
    process::Command,
    sync::OnceLock,
};

/// Absolute path to the crash-child binary. It lives in the `xtask`
/// package now (not this package's `src/bin`), so `CARGO_BIN_EXE_*` no
/// longer applies: resolve it once per process — `WAL_CRASH_CHILD`
/// override, then the shared workspace target dir, building it on demand
/// the first time it is needed.
fn wal_crash_child_exe() -> &'static PathBuf {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| {
        if let Some(overridden) = std::env::var_os("WAL_CRASH_CHILD") {
            return PathBuf::from(overridden);
        }
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let profile = if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        };
        let exe = manifest_dir
            .join("target")
            .join(profile)
            .join("wal_crash_child");
        if !exe.exists() {
            let status = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()))
                .args(["build", "-q", "-p", "xtask", "--bin", "wal_crash_child"])
                .status()
                .expect("spawn cargo to build wal_crash_child");
            assert!(status.success(), "building wal_crash_child failed");
        }
        assert!(exe.exists(), "wal_crash_child binary missing at {exe:?}");
        exe
    })
}

fn db_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "cesiumdb_wal_crash_{tag}_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn value_for(i: usize) -> String {
    format!("value-{i:06}-{}", i * 7919 % 1000)
}

/// Reads the ledger, tolerating a torn final line (the child may be killed
/// mid-write; the fsync order is line-then-ledger-sync so a partial line was
/// never acked).
fn read_acked(path: &std::path::Path) -> Vec<usize> {
    let f = std::fs::File::open(path).expect("ledger exists");
    let mut acked = Vec::new();
    for line in std::io::BufReader::new(f).lines().map(|l| l.unwrap()) {
        if let Ok(i) = line.trim().parse::<usize>() {
            acked.push(i);
        }
    }
    acked
}

#[test]
fn kill9_never_loses_acked_writes() {
    let dir = db_dir("kill9");
    let ledger = dir.join("ledger.txt");

    for (trial, kill_at) in [30usize, 74, 149].into_iter().enumerate() {
        let db_dir_i = dir.join(format!("db{trial}"));
        let ledger_i = dir.join(format!("ledger{trial}.txt"));

        let out = Command::new(wal_crash_child_exe())
            .arg("--db")
            .arg(&db_dir_i)
            .arg("--ledger")
            .arg(&ledger_i)
            .arg("--ops")
            .arg("200")
            .arg("--kill-at")
            .arg(kill_at.to_string())
            .output()
            .expect("spawn crash child");

        // the child must have died by SIGKILL (or completed — never a panic)
        assert!(
            out.status.code().is_none() || out.status.success(),
            "child died abnormally: {out:?}"
        );

        let acked = read_acked(&ledger_i);
        assert!(
            acked.len() >= kill_at,
            "at least the pre-kill writes are acked"
        );

        // reopen and verify every acked write
        let mut opts = cesiumdb::DbOptions::new();
        opts.data_dir(db_dir_i.clone());
        let db = cesiumdb::Db::open(opts).expect("reopen after crash");
        for i in &acked {
            let key = format!("key-{i:06}");
            let got = db.get(key.as_bytes()).expect("get after crash");
            assert_eq!(
                got.as_ref().map(|v| v.as_ref()),
                Some(value_for(*i).as_bytes()),
                "acked write {key} lost after SIGKILL"
            );
        }
        db.close().unwrap();
    }
    let _ = (&dir, &ledger);
}
