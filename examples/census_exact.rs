// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Exact-census probe: replays the bench fillrandom RNG streams (same seeds,
//! same draw order) to recover the exact set of keys written, then checks
//! reachability of precisely that set. Any miss is a true lost record.
//!
//! Usage: census_exact <dir> <num_keys> <ops_total> <threads> <seed>

use cesiumdb::DbOptions;
use rand::{
    Rng,
    SeedableRng,
    rngs::StdRng,
};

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
    let num: u64 = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(2_000_000);
    let ops: u64 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(num);
    let threads: u64 = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(8);
    let seed: u64 = args
        .get(5)
        .map(|s| s.parse().unwrap())
        .unwrap_or(1779858607);

    // Replay the bench streams: per thread, (idx draw, value draw) pairs,
    // count_per_thread = ops / threads.
    let per_thread = ops / threads;
    let mut written = vec![false; num as usize];
    let mut drawn = 0u64;
    for tid in 0..threads {
        let mut rng = StdRng::seed_from_u64(seed.wrapping_add(tid));
        for _ in 0..per_thread {
            let idx = rng.random::<u64>() % num;
            let _vseed = rng.random::<u64>();
            written[idx as usize] = true;
            drawn += 1;
        }
    }
    let distinct = written.iter().filter(|w| **w).count();
    println!(
        "replayed {} draws over keyspace {} -> {} distinct keys written (expected {:.1}%)",
        drawn,
        num,
        distinct,
        100.0 * (1.0 - (-1.0f64).exp())
    );

    let mut opts = DbOptions::default();
    opts.data_dir(dir.into())
        .memtable_size(128 * 1024 * 1024)
        .max_memtables(4)
        .target_segment_size(64 * 1024 * 1024)
        .wal_enabled(false);
    let db = cesiumdb::Db::open(opts).unwrap();

    let mut found = 0u64;
    let mut misses: Vec<u64> = Vec::new();
    for (idx, w) in written.iter().enumerate() {
        if *w {
            if db.get(&key_for(idx as u64)).unwrap().is_some() {
                found += 1;
            } else if misses.len() < 32 {
                misses.push(idx as u64);
            }
        }
    }
    println!(
        "exact census: found {} / {} written ({:.3}%)",
        found,
        distinct,
        100.0 * found as f64 / distinct as f64
    );
    println!("first lost keys: {:?}", misses);
    db.close().unwrap();
}
