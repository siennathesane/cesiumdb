// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Throwaway soak probe: populate once, then reopen+read cycles —
//! verifies correctness and referenced-size stay stable across cycles.

use cesiumdb::DbOptions;

fn key_for(idx: u64) -> Vec<u8> {
    let mut key = format!("user{}", idx).into_bytes();
    key.resize(20, b'0');
    key
}

fn census(db: &cesiumdb::Db, cycles: usize, from: u64, step: u64, count: u64) -> (usize, u64) {
    let mut found = 0usize;
    let mut total_bytes = 0u64;
    for j in 0..count {
        // stay inside the written key range regardless of the cycle offset
        let idx = (from + (j as u64 * step)) % 499_000;
        if db.get(&key_for(idx)).unwrap().is_some() {
            found += 1;
        } else {
            println!(
                "MISS cycle={} idx={} key={:?}",
                cycles,
                idx,
                String::from_utf8_lossy(&key_for(idx))
            );
        }
        let _ = cycles;
    }
    let stats = db.version_stats();
    total_bytes = stats.total_size;
    (found, total_bytes)
}

fn main() {
    let dir = "/tmp/soak_db";
    let mk_opts = || {
        let mut opts = DbOptions::default();
        opts.data_dir(dir.into())
            .memtable_size(8 * 1024 * 1024)
            .max_memtables(3)
            .target_segment_size(16 * 1024 * 1024)
            .wal_enabled(false);
        opts
    };

    // populate 500k keys (~210MB logical)
    {
        let db = cesiumdb::Db::open(mk_opts()).unwrap();
        for i in 0..500_000u64 {
            db.put(&key_for(i), &vec![9u8; 100]).unwrap();
        }
        println!("populated: {:?}", db.version_stats());
        db.close().unwrap();
    }

    for cycle in 1..=8usize {
        let db = cesiumdb::Db::open(mk_opts()).unwrap();
        // give the coordinator a window to run compactions
        std::thread::sleep(std::time::Duration::from_millis(500));
        let (found, bytes) = census(&db, cycle, cycle as u64 * 7, 997, 3000);
        let stats = db.version_stats();
        println!(
            "cycle {}: found {found}/3000, stats: total_segments={} total_size={} l0={}",
            cycle, stats.total_segments, stats.total_size, stats.l0_segments
        );
        // correctness gate: every cycled key must be reachable
        if found < 3000 {
            println!("CYCLE {cycle}: DATA LOSS — {found}/3000 reachable");
        }
        // drop without close: exercises the unclean-exit path the bench uses
        drop(db);
    }
    println!("SOAK_DONE");
}
