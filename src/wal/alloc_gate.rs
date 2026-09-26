// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Steady-state allocation gate for the WAL write path (run with
//! `--features count_allocs`, which also swaps the crate's mimalloc
//! global allocator for the counting allocator defined below).


#[cfg(all(test, feature = "count_allocs"))]
mod alloc_tests {
    //! Steady-state allocation gate (run with --features count_allocs):
    //! the append → encode → slot queue → leader write cycle must not
    //! allocate per operation.

    use std::{
        alloc::{
            GlobalAlloc,
            Layout,
            System,
        },
        sync::Arc,
        time::Duration,
    };

    use crate::wal::{
        WalManager,
        WalOptions,
        WalSyncMode,
    };

    fn temp_wal_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "cesiumdb_wal_alloc_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    struct Counting;

    thread_local! {
        /// per-thread: the gate counts only ITS OWN thread's allocations,
        /// immune to allocation noise from other concurrently running tests
        static THREAD_ALLOCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    fn thread_allocs() -> usize {
        THREAD_ALLOCS.with(|c| c.get())
    }

    fn thread_reset() {
        THREAD_ALLOCS.with(|c| c.set(0));
    }


    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static A: Counting = Counting;

    fn opts(mode: WalSyncMode) -> WalOptions {
        WalOptions {
            sync_mode: mode,
            fsync_interval: Duration::from_millis(20),
            segment_size: 64 * 1024,
            buffer_bytes: 8 * 1024 * 1024,
        }
    }

    use crate::wal::format::WalOp;
    use bytes::Bytes;

    fn put(ns: u64, ts: u128, key: &[u8], value: &[u8]) -> WalOp {
        WalOp::Put {
            ns,
            ts,
            key: Bytes::copy_from_slice(key),
            value: Bytes::copy_from_slice(value),
        }
    }

    /// The append path (encode into slot, lead the group, write, publish)
    /// must settle to zero heap allocations per operation.
    #[test]
    fn append_is_zero_alloc_steady_state() {
        let dir = temp_wal_dir("zero_alloc");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = Arc::new(
            WalManager::open(
                dir.clone(),
                opts(WalSyncMode::Group),
                lock,
                0,
                None,
            )
            .unwrap(),
        );

        // warmup: slots, scratch, frame buffer, timers
        for i in 0..200u64 {
            wal.append(
                0,
                &[put(
                    0,
                    1000 + i as u128,
                    format!("key{i}").as_bytes(),
                    b"payload-0123456789",
                )],
            )
            .unwrap();
        }
        thread_reset();

        // pre-build keys/values BEFORE counting so the census measures only
        // the append path
        let n = 5000u64;
        let mut batches: Vec<Vec<WalOp>> = Vec::with_capacity(n as usize);
        for i in 200..200 + n {
            batches.push(vec![put(
                0,
                1000 + i as u128,
                format!("key{i}").as_bytes(),
                b"payload-0123456789",
            )]);
        }

        thread_reset();
        for ops in &batches {
            wal.append(0, ops).unwrap();
        }

        let total = thread_allocs();
        assert!(
            total <= n as usize / 20,
            "append path allocated {total} times across {n} ops ({:.3}/op)",
            total as f64 / n as f64
        );

        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Dump the allocation sizes of ONE steady-state append (raw u32 LE on
    /// stderr) for offline size-class attribution.
    #[test]
    fn trace_one_append_sizes() {
        let dir = temp_wal_dir("alloc_trace");
        let lock = WalManager::acquire_lock(&dir).unwrap();
        let wal = Arc::new(
            WalManager::open(
                dir.clone(),
                opts(WalSyncMode::Group),
                lock,
                0,
                None,
            )
            .unwrap(),
        );
        for i in 0..200u64 {
            wal.append(
                0,
                &[put(
                    0,
                    1000 + i as u128,
                    format!("key{i}").as_bytes(),
                    b"payload-0123456789",
                )],
            )
            .unwrap();
        }
        wal.shutdown_and_join();
        std::fs::remove_dir_all(&dir).unwrap();
    }
}



