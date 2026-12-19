// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Throwaway allocation probe: counts allocations for fixed put/get
//! workloads through the crate's counting allocator. Build with
//! `cargo run --features count_allocs --example alloc_probe` — the probe
//! only exists (and only measures anything) when the counting allocator
//! is installed.

use std::sync::Arc;

// the library installs no allocator in consumer builds; the probe pins the
// counting allocator so the census actually measures anything
#[cfg(feature = "count_allocs")]
#[global_allocator]
static COUNTING: cesiumdb::count_alloc::CountingAlloc = cesiumdb::count_alloc::CountingAlloc;

fn main() {
    // without the feature the counting allocator isn't installed and the
    // census would silently measure the system allocator — print nothing,
    // do nothing
    #[cfg(feature = "count_allocs")]
    run();
}

#[cfg(feature = "count_allocs")]
fn snap() -> (usize, usize) {
    (
        cesiumdb::count_alloc::global_count(),
        cesiumdb::count_alloc::global_bytes(),
    )
}

#[cfg(not(feature = "count_allocs"))]
fn snap() -> (usize, usize) {
    (0, 0)
}

#[cfg(feature = "count_allocs")]
fn key_for(idx: u64) -> Vec<u8> {
    let mut key = format!("user{}", idx).into_bytes();
    key.resize(20, b'0');
    key
}

#[cfg(feature = "count_allocs")]
fn run() {
    let dir = "/tmp/alloc_probe_db";
    let _ = std::fs::remove_dir_all(dir);
    let wal_on = std::env::var("WAL").map(|v| v != "0").unwrap_or(true);
    let mut opts = cesiumdb::DbOptions::default();
    opts.data_dir(dir.into())
        .memtable_size(64 * 1024 * 1024)
        .max_memtables(3)
        .wal_enabled(wal_on);
    println!("WAL: {}", wal_on);
    let db = Arc::new(cesiumdb::Db::open(opts).unwrap());

    let n = 20_000u64;
    let value = vec![7u8; 400];

    // warmup (open, first-touch allocations)
    for i in 0..100u64 {
        db.put(&key_for(i), &value).unwrap();
    }

    // pre-build keys so the census measures only db.put
    let keys: Vec<Vec<u8>> = (0..n).map(key_for).collect();

    // --- put workload ---
    let before = snap();
    for k in &keys[100..] {
        db.put(k, &value).unwrap();
    }
    let after = snap();
    let put_ops = (n - 100) as usize;
    println!(
        "PUT  {:>6} ops: {:>8} allocs ({:.2}/op), {:>10} bytes ({:.0}/op)",
        put_ops,
        after.0 - before.0,
        (after.0 - before.0) as f64 / put_ops as f64,
        after.1 - before.1,
        (after.1 - before.1) as f64 / put_ops as f64,
    );

    // --- memtable get workload ---
    let before = snap();
    for k in &keys[100..] {
        let _ = db.get(k).unwrap();
    }
    let after = snap();
    let get_ops = (n - 100) as usize;
    println!(
        "GET memtable: {:>8} allocs ({:.2}/op), {:>10} bytes ({:.0}/op)",
        after.0 - before.0,
        (after.0 - before.0) as f64 / get_ops as f64,
        after.1 - before.1,
        (after.1 - before.1) as f64 / get_ops as f64,
    );

    // force flush + compaction a bit, then read from L0/L1
    for i in n..n + 30_000u64 {
        db.put(&key_for(i), &value).unwrap();
    }
    std::thread::sleep(std::time::Duration::from_secs(2));

    let before = snap();
    for i in 100..n {
        let _ = db.get(&key_for(i)).unwrap();
    }
    let after = snap();
    println!(
        "GET lsm:      {:>8} allocs ({:.2}/op), {:>10} bytes ({:.0}/op)",
        after.0 - before.0,
        (after.0 - before.0) as f64 / get_ops as f64,
        after.1 - before.1,
        (after.1 - before.1) as f64 / get_ops as f64,
    );

    let _ = Arc::try_unwrap(db);
    let _ = std::fs::remove_dir_all(dir);
}
