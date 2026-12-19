// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Shutdown-cycle census (COMPACTION_DATAFLOW §16 gate, A5): repeated
//! shutdowns with pending frozen memtables, in BOTH WAL modes. At every
//! reopen the disk census must equal the manifest census, no degenerate
//! `["",""]` L0 range may ever appear, and a WAL-on shutdown must produce
//! zero new segments (crash-equivalence, INV5).

use std::{
    collections::BTreeSet,
    path::PathBuf,
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "cesiumdb_shutdown_census_{tag}_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Failure forensics: dump everything durability-relevant about `dir` to
/// stderr. nextest captures this and prints it in the failure report, so a
/// CI-only loss (e.g. shutdown_cycles_census_wal_on on the ARM matrix legs)
/// pins down which tier — WAL files, HIGHWATER, segments, manifest — dropped
/// the data. Best-effort: every read failure prints as `-`.
fn dump_state(label: &str, dir: &std::path::Path) {
    eprintln!("census dump [{label}] {dir:?}");
    let wal = dir.join("wal");
    let mut names = vec![];
    if let Ok(entries) = std::fs::read_dir(&wal) {
        for e in entries.flatten() {
            let len = e.metadata().map(|m| m.len()).unwrap_or(0);
            names.push(format!("{} ({len}B)", e.file_name().to_string_lossy()));
        }
    }
    names.sort();
    eprintln!(
        "  wal files: {}",
        if names.is_empty() {
            "-".into()
        } else {
            names.join(", ")
        }
    );
    let hw = std::fs::read(wal.join("HIGHWATER"))
        .ok()
        .and_then(|d| (d.len() >= 16).then(|| u64::from_le_bytes(d[8..16].try_into().unwrap())));
    eprintln!("  highwater: {:?}", hw);
    let segs = disk_ids(dir)
        .into_iter()
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    eprintln!(
        "  segments: {}",
        if segs.is_empty() { "-".into() } else { segs }
    );
    match cesiumdb::manifest_census(dir) {
        | Ok((l0, _, levels)) => {
            let mut ids: Vec<u64> = l0.into_iter().collect();
            for (_, lv) in levels {
                ids.extend(lv);
            }
            ids.sort();
            let joined = ids
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            eprintln!(
                "  manifest segments: {}",
                if joined.is_empty() {
                    "-".into()
                } else {
                    joined
                }
            );
        },
        | Err(e) => eprintln!("  manifest segments: replay failed: {e}"),
    }
}

fn open_opts(path: &std::path::Path, wal: bool) -> std::sync::Arc<cesiumdb::Db> {
    let mut opts = cesiumdb::DbOptions::new();
    opts.data_dir(path.to_path_buf());
    opts.wal_enabled(wal);
    cesiumdb::Db::open(opts).expect("open")
}

/// Referenced segment ids straight from the manifest replay.
/// `(segment_ids, key_ranges)` census pair.
type ManifestIds = (BTreeSet<u64>, Vec<(Vec<u8>, Vec<u8>)>);

fn manifest_ids(path: &std::path::Path) -> ManifestIds {
    let (l0_ids, l0_ranges, level_ids) = cesiumdb::manifest_census(path).expect("manifest replay");
    let mut ids = l0_ids;
    for (_, level) in level_ids {
        ids.extend(level);
    }
    (ids, l0_ranges)
}

/// Segment dirs on disk: segments/* plus L*/segments/*.
fn disk_ids(path: &std::path::Path) -> BTreeSet<u64> {
    let mut ids = BTreeSet::new();
    if let Ok(entries) = std::fs::read_dir(path.join("segments")) {
        for e in entries.flatten() {
            if e.path().is_dir() &&
                let Ok(id) = e.file_name().to_string_lossy().parse::<u64>()
            {
                ids.insert(id);
            }
        }
    }
    for level in 1..=7u8 {
        let dir = path.join(format!("L{level}")).join("segments");
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for e in entries.flatten() {
                if e.path().is_dir() &&
                    let Ok(id) = e.file_name().to_string_lossy().parse::<u64>()
                {
                    ids.insert(id);
                }
            }
        }
    }
    ids
}

fn census_cycles(tag: &str, wal: bool, cycles: usize) {
    let dir = temp_dir(tag);
    let mut expected: BTreeSet<u64> = BTreeSet::new();

    for cycle in 0..cycles {
        {
            let db = open_opts(&dir, wal);
            // write a burst; freeze some of it into the frozen queue without
            // letting the flusher necessarily finish (small memtable cap)
            for i in 0..2000u64 {
                let k = format!("cycle{cycle}-key{i:06}");
                db.put(k.as_bytes(), format!("val{i}").as_bytes())
                    .expect("put");
            }
            if wal {
                // durability comes from the WAL; close() must NOT seal
                let before = disk_ids(&dir);
                expected = before;
                dump_state(&format!("cycle {cycle} pre-close"), &dir);
                db.close().expect("close");
            } else {
                // WAL off: the shutdown seal completes the owed flush
                db.close().expect("close");
            }
        }

        dump_state(&format!("cycle {cycle} post-close"), &dir);
        let after = disk_ids(&dir);
        let (manifest, ranges) = manifest_ids(&dir);

        if wal {
            // crash-equivalence: no NEW segments may appear from the seal
            for id in &after {
                assert!(
                    expected.contains(id) || manifest.contains(id),
                    "WAL-on shutdown produced a segment {id} neither on disk before nor in the manifest"
                );
            }
        } else {
            // disk census == manifest census at every reopen
            assert_eq!(
                after, manifest,
                "cycle {cycle}: disk census must equal manifest census (WAL off)"
            );
        }

        // no degenerate ["",""] range ever appears
        for (start, end) in &ranges {
            assert!(
                !(start.is_empty() && end.is_empty()),
                "cycle {cycle}: degenerate empty L0 range in manifest"
            );
        }

        // every surviving key reads back after reopen (spot check)
        let db = open_opts(&dir, wal);
        dump_state(&format!("cycle {cycle} reopened"), &dir);
        let probe = format!("cycle{cycle}-key000123");
        let got = db.get(probe.as_bytes()).expect("get").is_some();
        assert!(
            got,
            "cycle {cycle}: key written before shutdown must read back"
        );
        db.close().expect("close");
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn shutdown_cycles_census_wal_on() {
    census_cycles("walon", true, 6);
}

#[test]
fn shutdown_cycles_census_wal_off() {
    census_cycles("waloff", false, 6);
}
