// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Throwaway read-path probe: populate → close → reopen → get census.

use cesiumdb::DbOptions;

fn key_for(idx: u64) -> Vec<u8> {
    let mut key = format!("user{}", idx).into_bytes();
    key.resize(20, b'0');
    key
}

fn main() {
    let dir = "/tmp/read_probe_db";
    let mk_opts = || {
        let mut opts = DbOptions::default();
        opts.data_dir(dir.into())
            .memtable_size(1024 * 1024)
            .max_memtables(2)
            .target_segment_size(64 * 1024 * 1024)
            .wal_enabled(false);
        opts
    };

    // Phase 1: write 50k keys, close cleanly
    {
        let db = cesiumdb::Db::open(mk_opts()).unwrap();
        for i in 0..50_000u64 {
            db.put(&key_for(i), &vec![7u8; 100]).unwrap();
        }
        println!("phase1 version: {:?}", db.version_stats());
        db.close().unwrap();
    }

    // Phase 2: reopen, let compaction run, census
    {
        let db = cesiumdb::Db::open(mk_opts()).unwrap();
        println!("phase2 version: {:?}", db.version_stats());
        std::thread::sleep(std::time::Duration::from_secs(3));
        println!("phase2 version after settle: {:?}", db.version_stats());
        let mut found = 0;
        let mut first_misses = Vec::new();
        for i in (0..50_000u64).step_by(10) {
            if db.get(&key_for(i)).unwrap().is_some() {
                found += 1;
            } else if first_misses.len() < 5 {
                first_misses.push(i);
            }
        }
        println!(
            "phase2 found {found}/5000, first misses: {:?}",
            first_misses
        );
        db.close().unwrap();
    }
}
