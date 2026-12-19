// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Census probe: open an existing DB and check reachability of every key in
//! the bench's `user{idx}` keyspace. Usage: census <dir> <num_keys> [threads]

use cesiumdb::DbOptions;

fn key_for(idx: u64) -> Vec<u8> {
    let mut key = format!("user{}", idx).into_bytes();
    key.resize(20, b'0');
    key
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "/tmp/census_db".into());
    let num: u64 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(50_000);
    let threads: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(8);

    let mut opts = DbOptions::default();
    opts.data_dir(dir.clone().into())
        .memtable_size(128 * 1024 * 1024)
        .max_memtables(4)
        .target_segment_size(64 * 1024 * 1024)
        .wal_enabled(false);
    let db = cesiumdb::Db::open(opts).unwrap();

    let found = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let misses: std::sync::Arc<std::sync::Mutex<Vec<(u64, u64)>>> =
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let next = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let chunk = 64 * 1024;

    std::thread::scope(|s| {
        for _ in 0..threads {
            let db = &db;
            let found = found.clone();
            let misses = misses.clone();
            let next = next.clone();
            s.spawn(move || {
                loop {
                    let start = next.fetch_add(chunk, std::sync::atomic::Ordering::Relaxed);
                    if start >= num {
                        break;
                    }
                    let end = (start + chunk).min(num);
                    let mut local_found = 0u64;
                    let mut local_miss: Vec<u64> = Vec::new();
                    for i in start..end {
                        if db.get(&key_for(i)).unwrap().is_some() {
                            local_found += 1;
                        } else if local_miss.len() < 8 {
                            local_miss.push(i);
                        }
                    }
                    found.fetch_add(local_found, std::sync::atomic::Ordering::Relaxed);
                    if !local_miss.is_empty() {
                        let mut m = misses.lock().unwrap();
                        if m.len() < 64 {
                            m.push((start, local_miss[0]));
                        }
                    }
                }
            });
        }
    });

    let total = found.load(std::sync::atomic::Ordering::Relaxed);
    println!(
        "census {}: found {} / {} ({:.2}%)",
        &dir,
        total,
        num,
        100.0 * total as f64 / num as f64
    );
    let m = misses.lock().unwrap();
    println!(
        "first misses (chunk_start, first_missing_in_chunk): {:?}",
        &m[..m.len().min(32)]
    );

    // Sequential missing-range pass (single thread, exact boundaries).
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let mut run_start: Option<u64> = None;
    for i in 0..num {
        let hit = db.get(&key_for(i)).unwrap().is_some();
        match (hit, run_start) {
            | (false, None) => run_start = Some(i),
            | (true, Some(s)) => {
                ranges.push((s, i - 1));
                run_start = None;
            },
            | _ => {},
        }
    }
    if let Some(s) = run_start {
        ranges.push((s, num - 1));
    }
    println!("missing ranges ({}):", ranges.len());
    for (s, e) in ranges.iter().take(40) {
        println!("  [{} .. {}] ({} keys)", s, e, e - s + 1);
    }
    println!("version: {:?}", db.version_stats());
    db.close().unwrap();
}
