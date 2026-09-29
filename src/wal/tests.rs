// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! WAL test suite: unit tests, fault-injection tests, worker-loop tests
//! (WAL_DESIGN §10). Kept in a sibling file to keep the implementation
//! module focused.


#![allow(unused_imports)]

use super::*;

mod tests {
    use bytes::Bytes;
    use crate::wal::*;


        use super::{
            fault_tests::FaultIo,
            recover as wal_recover,
            *,
        };
        use crate::wal::format::WalOp;

        pub(super) fn temp_wal_dir(tag: &str) -> PathBuf {
            let dir = std::env::temp_dir().join(format!(
                "cesiumdb_wal_test_{tag}_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .subsec_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            dir
        }

        fn put(ns: u64, ts: u128, key: &[u8], value: &[u8]) -> WalOp {
            use bytes::Bytes;
            WalOp::Put {
                ns,
                ts,
                key: Bytes::copy_from_slice(key),
                value: Bytes::copy_from_slice(value),
            }
        }

        fn del(ns: u64, ts: u128, key: &[u8]) -> WalOp {
            WalOp::Delete {
                ns,
                ts,
                key: Bytes::copy_from_slice(key),
            }
        }

        pub(crate) fn opts(mode: WalSyncMode) -> WalOptions {
            WalOptions {
                sync_mode: mode,
                fsync_interval: Duration::from_millis(20),
                segment_size: 64 * 1024, // small so part-rotation is testable
                buffer_bytes: 8 * 1024 * 1024,
            }
        }

        /// Drains the committer and makes every append so far durable — the
        /// deterministic stand-in for "the OS flushed us" in tests.
        fn settle(wal: &WalManager) {
            wal.sync_tail().expect("sync_tail");
        }

        #[test]
        fn group_mode_append_is_acked_and_durable_after_sync_tail() {
            let dir = temp_wal_dir("group_basic");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

            wal.append(0, &[put(0, 1, b"k1", b"v1")]).unwrap();
            settle(&wal);
            wal.append(0, &[del(0, 2, b"k1")]).unwrap();
            settle(&wal);

            wal.shutdown_and_join();

            // recovery sees both batches on generation 0
            let (files, stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
            assert_eq!(files.len(), 1);
            assert_eq!(files[0].memtable_id, 0);
            assert_eq!(files[0].batches.len(), 2);
            assert_eq!(files[0].batches[0][0].key(), &Bytes::from_static(b"k1"));
            assert!(files[0].batches[1][0].tombstone());
            assert_eq!(stats.live_memtable_id, 0);
            assert_eq!(stats.next_memtable_id, 1);
            assert!(stats.resume_active.is_some());
            assert_eq!(stats.quarantined_files, 0);

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn per_commit_mode_acks_only_after_fsync() {
            let dir = temp_wal_dir("percommit");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal =
                WalManager::open(dir.clone(), opts(WalSyncMode::PerCommit), lock, 0, None).unwrap();

            // Ok in PerCommit means durable: immediately after Ok the record is
            // fdatasynced — verify no crash-window by checking metrics advanced
            wal.append(0, &[put(0, 1, b"k", b"v")]).unwrap();
            assert!(wal.metrics().fsyncs.load(Ordering::Relaxed) >= 1);

            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn rotation_moves_records_to_new_generation_file() {
            let dir = temp_wal_dir("rotate");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

            wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
            wal.request_rotate(1);
            // a straggler append tagged 0 after rotation request: P0 routing
            // puts it in file ≥ 0 — the committer routes tag ≤ active to the
            // active file BEFORE rotating
            wal.append(0, &[put(0, 2, b"b", b"2")]).unwrap();
            wal.append(1, &[put(0, 3, b"c", b"3")]).unwrap();
            settle(&wal);

            wal.shutdown_and_join();

            let (files, stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
            for f in &files {
                eprintln!(
                    "ROTDBG file id={} batches={}",
                    f.memtable_id,
                    f.batches.len()
                );
            }
            let gen0 = files
                .iter()
                .find(|f| f.memtable_id == 0)
                .expect("gen 0 file");
            let gen1 = files
                .iter()
                .find(|f| f.memtable_id == 1)
                .expect("gen 1 file");
            assert_eq!(gen0.batches.len(), 2, "both tag-0 records in file 0");
            assert_eq!(gen1.batches.len(), 1);
            assert_eq!(stats.live_memtable_id, 1);
            assert_eq!(stats.next_memtable_id, 2);

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn segment_size_rotation_creates_part_files() {
            let dir = temp_wal_dir("parts");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

            // 64 KiB segment size: write enough to spill into part files
            let big = vec![b'v'; 20_000];
            for i in 0..8u128 {
                wal.append(0, &[put(0, i, format!("k{i}").as_bytes(), &big)])
                    .unwrap();
            }
            settle(&wal);
            wal.shutdown_and_join();

            let part1 = dir.join(format::part_file_name(0, 1));
            assert!(part1.exists(), "part file must exist after size rotation");

            let (files, _stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
            assert_eq!(files.len(), 1);
            assert_eq!(files[0].batches.len(), 8, "all batches replay across parts");

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn torn_tail_is_quarantined_and_prefix_replays() {
            let dir = temp_wal_dir("torn");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

            wal.append(0, &[put(0, 1, b"good1", b"v")]).unwrap();
            wal.append(0, &[put(0, 2, b"good2", b"v")]).unwrap();
            settle(&wal);
            wal.shutdown_and_join();

            let path = dir.join(format::file_name(0));

            // simulate a torn write: the file is preallocated, so cut into the
            // SECOND record — fragment 1 ends at 48 + frag(ops1).len(); two
            // bytes into record 2's fragment header is mid-record
            let ops1 = vec![put(0, 1, b"good1", b"v")];
            let frag1 = format::fragment_record(&format::encode_batch(&ops1), 48);
            let cut = FILE_HEADER_SIZE as u64 + frag1.len() as u64 + 2;
            let f = OpenOptions::new().write(true).open(&path).unwrap();
            f.set_len(cut).unwrap();
            drop(f);

            let (files, stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
            assert_eq!(files[0].batches.len(), 1, "second record was torn");
            assert_eq!(files[0].batches[0][0].key(), &Bytes::from_static(b"good1"));
            assert_eq!(stats.quarantined_files, 1, "tail renamed to .corrupt");
            assert!(dir.join(format::corrupt_file_name(0, None)).exists());

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn header_mismatch_quarantines_whole_file() {
            let dir = temp_wal_dir("badheader");
            std::fs::create_dir_all(&dir).unwrap();
            // forge a file whose header id disagrees with its name
            let path = dir.join(format::file_name(7));
            std::fs::write(&path, FileHeader::new(9, 0).encode()).unwrap();

            let (files, stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
            assert!(files.is_empty());
            assert_eq!(stats.quarantined_files, 1);
            assert!(dir.join(format::corrupt_file_name(7, None)).exists());
            assert!(!path.exists());

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn gc_unlinks_flushed_generations_contiguously_and_writes_highwater() {
            let dir = temp_wal_dir("gc");
            let base = dir.parent().unwrap().to_path_buf();
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

            wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
            settle(&wal);

            // flush "generation 0": GC must defer while generation 0 is active
            let seg0 = base.join("segments").join("0");
            std::fs::create_dir_all(&seg0).unwrap();
            wal.gc_after_flush(0, &seg0);
            assert!(
                dir.join(format::file_name(0)).exists(),
                "active generation must not be unlinked"
            );

            // rotate to 1, flush generation 0 → now file 0 is reclaimable
            wal.request_rotate(1);
            wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap();
            settle(&wal);
            wal.gc_after_flush(0, &seg0);
            assert!(
                !dir.join(format::file_name(0)).exists(),
                "file 0 unlinked after flush + rotation"
            );
            assert_eq!(WalManager::read_high_water(&dir), 1, "HIGHWATER advanced");

            // out-of-order flush: generation 2 flushes before 1 — contiguity
            // defers 2 until 1 arrives
            wal.request_rotate(2);
            wal.append(2, &[put(0, 3, b"c", b"3")]).unwrap();
            settle(&wal);
            let seg2 = base.join("segments").join("2");
            std::fs::create_dir_all(&seg2).unwrap();
            wal.gc_after_flush(2, &seg2);
            assert!(dir.join(format::file_name(2)).exists(), "2 blocked by 1");

            wal.gc_after_flush(1, &seg0);
            assert!(!dir.join(format::file_name(1)).exists());
            assert!(
                dir.join(format::file_name(2)).exists(),
                "2 deferred: it is the committer's active generation"
            );

            // rotate past 2: its file is no longer open → GC catches up
            wal.request_rotate(3);
            wal.append(3, &[put(0, 4, b"d", b"4")]).unwrap();
            settle(&wal);
            wal.gc_after_flush(2, &seg2);
            assert!(!dir.join(format::file_name(2)).exists(), "GC caught up");
            assert_eq!(WalManager::read_high_water(&dir), 3, "next candidate = 3");

            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn empty_dir_recovery_ids_never_rewind() {
            let dir = temp_wal_dir("rewind");
            std::fs::create_dir_all(&dir).unwrap();
            // HIGHWATER says everything through generation 5 is reclaimed
            super::write_highwater(&dir, 6).unwrap();

            let (files, stats) = wal_recover(&RealWalIo, &dir, 6).unwrap();
            assert!(files.is_empty());
            assert_eq!(stats.live_memtable_id, 5, "live id = high - 1");
            assert_eq!(stats.next_memtable_id, 6, "first swap reuses the cursor id");

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn lock_file_blocks_second_holder() {
            let dir = temp_wal_dir("lock");
            std::fs::create_dir_all(&dir).unwrap();
            let _lock1 = WalManager::acquire_lock(&dir).unwrap();
            let second = WalManager::acquire_lock(&dir);
            assert!(
                second.is_err(),
                "second flock on the same directory must fail"
            );
            drop(_lock1);
            // release allows re-acquire
            let _lock2 = WalManager::acquire_lock(&dir).unwrap();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn concurrent_appends_all_acked() {
            let dir = temp_wal_dir("concurrent");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = Arc::new(
                WalManager::open(dir.clone(), opts(WalSyncMode::PerCommit), lock, 0, None).unwrap(),
            );

            let mut handles = Vec::new();
            for t in 0..4u64 {
                let w = Arc::clone(&wal);
                handles.push(std::thread::spawn(move || {
                    for i in 0..25u64 {
                        w.append(0, &[put(0, u128::from(t * 1000 + i), b"key", b"value")])
                            .unwrap();
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            settle(&wal);
            wal.shutdown_and_join();

            let (files, _stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
            let total: usize = files[0].batches.len();
            assert_eq!(total, 100, "every concurrent append is durable");

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn off_mode_queues_and_replays_after_rotation_fsync() {
            let dir = temp_wal_dir("off");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Off), lock, 0, None).unwrap();

            // Off-mode append returns before durability — only rotation/drain
            // fsyncs. shutdown performs the final drain + fsync.
            wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
            wal.shutdown_and_join();

            let (files, _stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
            assert_eq!(files[0].batches.len(), 1);

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn shutdown_is_idempotent_and_stranded_writers_fail_cleanly() {
            let dir = temp_wal_dir("shutdown");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = Arc::new(
                WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap(),
            );
            wal.shutdown_and_join();
            // second call must not hang or panic
            wal.shutdown_and_join();
            // appends after shutdown fail cleanly
            let err = wal.append(0, &[put(0, 1, b"k", b"v")]).unwrap_err();
            assert!(matches!(err, CesiumError::WalError(WalError::ShuttingDown)));
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn options_default_frozen() {
            let o = WalOptions::default();
            assert_eq!(o.sync_mode, WalSyncMode::Group);
            assert_eq!(o.fsync_interval, Duration::from_millis(100));
            assert_eq!(o.segment_size, 64 * 1024 * 1024);
            // raised from 8 MiB 2026-09-27: at fill load the old cap filled
            // in ~30ms and every overflow parked writers for up to a 100ms
            // wake tick — the dominant process-tier write-tail component.
            // Raised again to 256 MiB 2026-09-28: a flush/compaction I/O
            // storm can stall the drain ~2 s ≈ 94 MB of WAL backlog at fill
            // ingest; the cap must absorb a storm, and pacing (soft line at
            // cap/2) throttles ingest long before the cap is reached.
            assert_eq!(o.buffer_bytes, 256 * 1024 * 1024);
        }

        #[test]
        fn sync_tail_on_fresh_manager_with_no_file() {
            // fsync_active with no active file must be satisfied, not error
            let dir = temp_wal_dir("fresh_sync");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();
            wal.sync_tail().unwrap();
            assert!(!wal.is_failed());
            // metrics handle reachable
            assert_eq!(wal.metrics().appends.load(Ordering::Relaxed), 0);
            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn lock_error_names_path_when_dir_missing() {
            let missing = temp_wal_dir("lock_missing").join("nope");
            assert!(
                WalManager::acquire_lock(&missing).is_err(),
                "lock on a missing directory must fail"
            );
        }

        #[test]
        fn write_all_sync_handles_zero_writes_and_interrupts() {
            struct Flaky {
                zero_first: bool,
                interrupt: bool,
                calls: u32,
            }
            impl Write for Flaky {
                fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                    self.calls += 1;
                    let _ = buf;
                    if self.zero_first && self.calls == 1 {
                        return Ok(0);
                    }
                    if self.interrupt && self.calls == 2 {
                        return Err(io::Error::new(io::ErrorKind::Interrupted, "eintr"));
                    }
                    // write one byte at a time afterwards
                    Ok(1)
                }

                fn flush(&mut self) -> io::Result<()> {
                    Ok(())
                }
            }

            // zero-write is contractually an error (std::io::Write::write_all
            // convention): the loop must not spin
            let mut w = Flaky {
                zero_first: true,
                interrupt: false,
                calls: 0,
            };
            let err = write_all_sync(&mut w, b"abc").unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::WriteZero);

            // interrupt then byte-at-a-time
            let mut w = Flaky {
                zero_first: false,
                interrupt: true,
                calls: 0,
            };
            write_all_sync(&mut w, b"abc").unwrap();

            // permanent zero writes must error
            struct AlwaysZero;
            impl Write for AlwaysZero {
                fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                    Ok(0)
                }

                fn flush(&mut self) -> io::Result<()> {
                    Ok(())
                }
            }
            let mut w = AlwaysZero;
            assert!(write_all_sync(&mut w, b"abc").is_err());
            w.flush().unwrap();

            // a plain (non-interrupt) error propagates immediately
            struct AlwaysErr;
            impl Write for AlwaysErr {
                fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                    Err(io::Error::other("injected"))
                }

                fn flush(&mut self) -> io::Result<()> {
                    Ok(())
                }
            }
            let mut w = AlwaysErr;
            let err = write_all_sync(&mut w, b"abc").unwrap_err();
            assert_ne!(err.kind(), io::ErrorKind::Interrupted);
            assert_ne!(err.kind(), io::ErrorKind::WriteZero);
            w.flush().unwrap();

            // empty input is a no-op
            let mut w = Flaky {
                zero_first: false,
                interrupt: false,
                calls: 0,
            };
            write_all_sync(&mut w, b"").unwrap();
            assert_eq!(w.calls, 0);
        }

        #[test]
        fn backpressure_parks_writers_until_drained() {
            let dir = temp_wal_dir("backpressure");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = Arc::new(
                WalManager::open(
                    dir.clone(),
                    WalOptions {
                        sync_mode: WalSyncMode::Off, // nothing drains it but the committer
                        fsync_interval: Duration::from_millis(10),
                        segment_size: 64 * 1024 * 1024,
                        buffer_bytes: 4096, // tiny cap
                    },
                    lock,
                    0,
                    None,
                )
                .unwrap(),
            );

            // write 1 MiB in 8 KiB batches: exceeds the 4 KiB cap → writers must
            // park and complete only as the committer drains
            let big = vec![b'v'; 8192];
            let w = Arc::clone(&wal);
            let handle = std::thread::spawn(move || {
                for i in 0..128u128 {
                    w.append(0, &[put(0, i, b"k", &big)]).unwrap();
                }
            });
            handle.join().unwrap();
            settle(&wal);
            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn sticky_failure_on_unwritable_directory() {
            let dir = temp_wal_dir("sticky");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                // first record goes through (creates the active file)
                wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
                settle(&wal);
                // make the dir read-only: the rotation to generation 1 cannot
                // create its file → group error → sticky failure
                let mut perm = std::fs::metadata(&dir).unwrap().permissions();
                perm.set_mode(0o555);
                std::fs::set_permissions(&dir, perm).unwrap();

                wal.request_rotate(1);
                wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap_err();

                // wait for the committer to process the failing group
                let deadline = Instant::now() + Duration::from_secs(5);
                while Instant::now() < deadline && !wal.is_failed() {
                    std::thread::sleep(Duration::from_millis(10));
                }
                assert!(wal.is_failed(), "rotation failure must set sticky state");
                // subsequent appends fail fast
                let err = wal.append(1, &[put(0, 3, b"c", b"3")]).unwrap_err();
                assert!(matches!(
                    err,
                    CesiumError::WalError(WalError::StickyFailure)
                ));

                // restore for cleanup
                let mut perm = std::fs::metadata(&dir).unwrap().permissions();
                perm.set_mode(0o755);
                std::fs::set_permissions(&dir, perm).unwrap();
            }
            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn gc_advances_past_generations_that_never_created_a_file() {
            let dir = temp_wal_dir("gc_absent");
            let base = dir.parent().unwrap().to_path_buf();
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();

            // real flow: generation 0 gets writes, is flushed, GC'd after the
            // rotation past it
            wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
            settle(&wal);
            let seg0 = base.join("segments").join("0");
            std::fs::create_dir_all(&seg0).unwrap();
            wal.request_rotate(1);
            wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap();
            settle(&wal);
            wal.gc_after_flush(0, &seg0);
            assert!(!dir.join(format::file_name(0)).exists());
            assert_eq!(WalManager::read_high_water(&dir), 1);

            // generations 2 and 3 were flushed EMPTY (a sync() with no writes
            // swaps empty memtables): their WAL files never existed. GC advances
            // the cursor past them silently — an absent file attests no flush,
            // so HIGHWATER must not move
            let seg2 = base.join("segments").join("2");
            let seg3 = base.join("segments").join("3");
            std::fs::create_dir_all(&seg2).unwrap();
            std::fs::create_dir_all(&seg3).unwrap();
            wal.gc_after_flush(2, &seg2);
            wal.gc_after_flush(3, &seg3);
            assert_eq!(
                WalManager::read_high_water(&dir),
                1,
                "absent generations advance the cursor without HIGHWATER"
            );

            // the next real flush picks the cursor back up: GC(1) succeeds once
            // 1 is closed; 4 must wait until the rotation past it (it is the
            // committer's active file)
            wal.request_rotate(4);
            wal.append(4, &[put(0, 3, b"c", b"3")]).unwrap();
            settle(&wal);
            wal.gc_after_flush(1, &seg0);
            assert!(!dir.join(format::file_name(1)).exists());
            assert!(
                dir.join(format::file_name(4)).exists(),
                "generation 4 is active: GC defers"
            );

            wal.request_rotate(5);
            wal.append(5, &[put(0, 4, b"d", b"4")]).unwrap();
            settle(&wal);
            let seg4 = base.join("segments").join("4");
            std::fs::create_dir_all(&seg4).unwrap();
            wal.gc_after_flush(4, &seg4);
            assert!(!dir.join(format::file_name(4)).exists());
            assert_eq!(WalManager::read_high_water(&dir), 5);

            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn read_highwater_rejects_crc_mismatch() {
            let dir = temp_wal_dir("hw_crc");
            std::fs::create_dir_all(&dir).unwrap();
            super::write_highwater(&dir, 9).unwrap();
            // flip a payload byte: magic + framing stay valid, CRC must fail
            let path = dir.join("HIGHWATER");
            let mut data = std::fs::read(&path).unwrap();
            data[8] ^= 0x01;
            std::fs::write(&path, &data).unwrap();
            assert_eq!(WalManager::read_high_water(&dir), 0);
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn read_highwater_rejects_short_file() {
            let dir = temp_wal_dir("hw_short");
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("HIGHWATER"), &[0u8; 10]).unwrap();
            assert_eq!(WalManager::read_high_water(&dir), 0);
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn write_failure_during_group_is_sticky() {
            let dir = temp_wal_dir("write_fault");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let io = FaultIo::new();
            let wal = WalManager::open_with_io(
                dir.clone(),
                opts(WalSyncMode::Group),
                lock,
                0,
                None,
                io.clone(),
            )
            .unwrap();

            // lazy creation succeeds, then the record write itself fails
            io.fail_write.store(true, Ordering::Relaxed);
            wal.append(0, &[put(0, 1, b"a", b"1")])
                .expect_err("write failure must fail the append in Group mode");
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline && !wal.is_failed() {
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(wal.is_failed());

            wal.shutdown_and_join();
            io.fail_write.store(false, Ordering::Relaxed);
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn shutdown_while_parked_wakes_writer_with_shutting_down() {
            let dir = temp_wal_dir("park_shutdown");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = Arc::new(
                WalManager::open(
                    dir.clone(),
                    WalOptions {
                        sync_mode: WalSyncMode::Off,
                        fsync_interval: Duration::from_millis(10),
                        segment_size: 64 * 1024 * 1024,
                        buffer_bytes: 4096, // tiny: appends park immediately after the first
                    },
                    lock,
                    0,
                    None,
                )
                .unwrap(),
            );

            // fill past the cap so the next append parks in backpressure
            let big = vec![b'v'; 8192];
            wal.append(0, &[put(0, 1, b"k", &big)]).unwrap();

            // writer loops so it is parked in backpressure when shutdown lands
            let w = Arc::clone(&wal);
            let handle = std::thread::spawn(move || {
                for i in 1..128u128 {
                    w.append(0, &[put(0, i, b"k", &big)])?;
                }
                Ok(())
            });

            // let the writer get into the park-drain cycle, then shut down
            std::thread::sleep(Duration::from_millis(200));
            wal.shutdown_and_join();

            let result = handle.join().unwrap();
            assert!(
                matches!(
                    result,
                    Ok(()) | Err(CesiumError::WalError(WalError::ShuttingDown))
                ),
                "writer either finished its last append or got ShuttingDown"
            );
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn parked_writer_gets_sticky_failure_when_group_write_fails() {
            let dir = temp_wal_dir("park_sticky");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let io = FaultIo::new();
            let wal = Arc::new(
                WalManager::open_with_io(
                    dir.clone(),
                    WalOptions {
                        sync_mode: WalSyncMode::Group,
                        fsync_interval: Duration::from_millis(10),
                        segment_size: 64 * 1024 * 1024,
                        buffer_bytes: 4096,
                    },
                    lock,
                    0,
                    None,
                    io.clone(),
                )
                .unwrap(),
            );

            // record 1 fills past the cap; record 2 exceeds it while the
            // first group is in flight. The write fault fails the group:
            // the leader's own append and any parked writer both exit with
            // the sticky failure.
            wal.append(0, &[put(0, 1, b"k", &vec![b'v'; 8192])])
                .unwrap();
            io.fail_write.store(true, Ordering::Relaxed);
            let w = Arc::clone(&wal);
            let handle = std::thread::spawn(move || w.append(0, &[put(0, 2, b"k", &vec![b'v'; 8192])]));

            let result = handle.join().unwrap();
            assert!(matches!(
                result,
                Err(CesiumError::WalError(WalError::StickyFailure))
            ));
            assert!(wal.is_failed());

            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn concurrent_group_appends_all_acked() {
            // 8 threads × 50 appends in Group mode: followers park on the
            // watermark while leaders rotate through tenures — the handoff
            // must lose nothing and cover every lsn
            let dir = temp_wal_dir("concurrent_group");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = Arc::new(
                WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap(),
            );

            let mut handles = Vec::new();
            for t in 0..8u64 {
                let w = Arc::clone(&wal);
                handles.push(std::thread::spawn(move || {
                    for i in 0..50u64 {
                        w.append(0, &[put(0, u128::from(t * 1000 + i), b"key", b"value")])
                            .unwrap();
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            settle(&wal);
            wal.shutdown_and_join();

            let (files, _stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
            let total: usize = files[0].batches.len();
            assert_eq!(total, 400, "every concurrent group append is durable");

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn backpressure_under_concurrency_all_acked() {
            // 4 concurrent Off writers with a 4 KiB cap: records pile up
            // while a leader is mid-group, so appenders must park on the
            // capacity condvar and complete only as leadership drains
            let dir = temp_wal_dir("backpressure_conc");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = Arc::new(
                WalManager::open(
                    dir.clone(),
                    WalOptions {
                        sync_mode: WalSyncMode::Off,
                        fsync_interval: Duration::from_millis(10),
                        segment_size: 64 * 1024 * 1024,
                        buffer_bytes: 4096,
                    },
                    lock,
                    0,
                    None,
                )
                .unwrap(),
            );

            let mut handles = Vec::new();
            for t in 0..4u64 {
                let w = Arc::clone(&wal);
                handles.push(std::thread::spawn(move || {
                    let big = vec![b'v'; 8192];
                    for i in 0..32u64 {
                        w.append(0, &[put(0, u128::from(t * 100 + i), b"k", &big)])
                            .unwrap();
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            settle(&wal);
            wal.shutdown_and_join();

            let (files, _stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
            let total: usize = files[0].batches.len();
            assert_eq!(total, 128, "every parked append is durable");

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn ticker_fsyncs_idle_tail_without_leader() {
            // Group mode, 100 ms interval: one self-led append publishes
            // `written` but the leader's per-group interval check cannot
            // fire yet (open was < interval ago). After the writers go
            // quiet, the ticker must fdatasync the idle tail on its own.
            let dir = temp_wal_dir("ticker_idle");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = WalManager::open(
                dir.clone(),
                WalOptions {
                    sync_mode: WalSyncMode::Group,
                    fsync_interval: Duration::from_millis(100),
                    segment_size: 64 * 1024 * 1024,
                    buffer_bytes: 8 * 1024 * 1024,
                },
                lock,
                0,
                None,
            )
            .unwrap();

            wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
            assert!(
                wal.metrics().fsyncs.load(Ordering::Relaxed) == 0,
                "leader interval fsync must not have fired within the interval"
            );

            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline
                && wal.metrics().fsyncs.load(Ordering::Relaxed) == 0
            {
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(
                wal.metrics().fsyncs.load(Ordering::Relaxed) >= 1,
                "ticker must fsync the idle tail without a leader"
            );
            assert!(!wal.is_failed());
            // the durability barrier sees the ticker's progress immediately
            wal.sync_tail().unwrap();

            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn group_interval_fsync_bound_holds_under_load() {
            // 4 threads appending for well past the 20 ms interval while
            // tenures change hands: the power-loss window bound requires
            // durable to keep advancing under sustained load (leader
            // time-check and/or ticker — the contract is the fsync count)
            let dir = temp_wal_dir("group_load_fsync");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = Arc::new(
                WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap(),
            );

            let mut handles = Vec::new();
            for t in 0..4u64 {
                let w = Arc::clone(&wal);
                handles.push(std::thread::spawn(move || {
                    // Sustained load: keep appending well past several fsync
                    // intervals. A fixed small count finishes inside one
                    // interval on a fast machine and observes zero fsyncs —
                    // a correct measurement of an undersustained load.
                    let deadline = std::time::Instant::now() + Duration::from_millis(120);
                    let mut i = 0u64;
                    while std::time::Instant::now() < deadline {
                        w.append(0, &[put(0, u128::from(t * 1_000_000 + i), b"key", b"value")])
                            .unwrap();
                        i += 1;
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            assert!(
                wal.metrics().fsyncs.load(Ordering::Relaxed) >= 1,
                "interval fsyncs must fire under sustained Group load"
            );

            settle(&wal);
            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn group_idle_tick_fsyncs_with_no_active_file() {
            // Group mode + idle: the interval tick runs fsync_active with no
            // active file and must stay healthy
            let dir = temp_wal_dir("idle_tick");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();
            std::thread::sleep(Duration::from_millis(60));
            assert!(!wal.is_failed());
            wal.sync_tail().unwrap();
            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn sync_tail_after_closed_returns_ok() {
            let dir = temp_wal_dir("sync_closed");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal = WalManager::open(dir.clone(), opts(WalSyncMode::Group), lock, 0, None).unwrap();
            wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
            settle(&wal);
            wal.shutdown_and_join();
            // closed tail is already fully drained + fsynced
            wal.sync_tail().unwrap();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn lazy_creation_failure_fails_append() {
            let dir = temp_wal_dir("lazy_fault");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let io = FaultIo::new();
            let wal = WalManager::open_with_io(
                dir.clone(),
                opts(WalSyncMode::Group),
                lock,
                0,
                None,
                io.clone(),
            )
            .unwrap();

            // no active file yet: the first group's lazy creation fails
            io.fail_open_create.store(true, Ordering::Relaxed);
            wal.append(0, &[put(0, 1, b"a", b"1")])
                .expect_err("lazy creation failure must fail the append");
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline && !wal.is_failed() {
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(wal.is_failed());

            wal.shutdown_and_join();
            io.fail_open_create.store(false, Ordering::Relaxed);
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn real_io_layer_reads_and_recovers_via_io_layer() {
            // (APFS rejects non-UTF-8 names, so the read_dir_names drop arm is
            // exercised on Linux only; here we cover the real layer end to end)
            let dir = temp_wal_dir("utf8");
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("wal-00000000000000000009.log"), b"junk").unwrap();

            let io = RealWalIo;
            // header junk ⇒ quarantine; recovery itself drives open_rw/open_read/
            // remove/sync_data/set_len/fsync_dir through the io layer
            let (files, stats) = wal_recover(&io, &dir, 0).unwrap();
            assert!(files.is_empty());
            assert_eq!(stats.quarantined_files, 1);
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn preallocate_fallback_uses_allocate_all() {
            // a target too large for contiguous allocation forces the
            // F_ALLOCATEALL fallback; both failures are non-fatal
            let dir = temp_wal_dir("prealloc");
            let path = dir.join("prealloc.bin");
            let f = OpenOptions::new()
                .create(true)
                .write(true)
                .read(true)
                .open(&path)
                .unwrap();
            preallocate(&f, u64::MAX);
            drop(f);
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn read_highwater_tolerates_missing_and_corrupt() {
            let dir = temp_wal_dir("hw");
            std::fs::create_dir_all(&dir).unwrap();
            assert_eq!(WalManager::read_high_water(&dir), 0);
            std::fs::write(dir.join("HIGHWATER"), b"garbage").unwrap();
            assert_eq!(WalManager::read_high_water(&dir), 0);
            super::write_highwater(&dir, 9).unwrap();
            assert_eq!(WalManager::read_high_water(&dir), 9);
            std::fs::remove_dir_all(&dir).unwrap();
        }

}


mod fault_tests {
    use crate::wal::*;


        /// Fault-injected coverage of the I/O-error branches (
        /// INV3 fault injection). Every liveness retry and sticky-failure path is
        /// driven deterministically through [`FaultIo`].

        use std::sync::atomic::AtomicBool;

        use super::{
            recover as wal_recover,
            tests::opts,
            *,
        };

        /// Delegates to [`RealWalIo`]; each failure flag, when set, makes the
        /// corresponding operation fail once requested.
        pub(super) struct FaultIo {
            pub(super) inner: RealWalIo,
            pub(super) fail_sync_data: AtomicBool,
            pub(super) fail_highwater: AtomicBool,
            pub(super) fail_unlink: AtomicBool,
            pub(super) fail_open_create: AtomicBool,
            pub(super) fail_fsync_dir: AtomicBool,
            pub(super) fail_write: AtomicBool,
            pub(super) fail_set_len: AtomicBool,
        }

        impl FaultIo {
            pub(super) fn new() -> Arc<FaultIo> {
                Arc::new(FaultIo {
                    inner: RealWalIo,
                    fail_sync_data: AtomicBool::new(false),
                    fail_highwater: AtomicBool::new(false),
                    fail_unlink: AtomicBool::new(false),
                    fail_open_create: AtomicBool::new(false),
                    fail_fsync_dir: AtomicBool::new(false),
                    fail_write: AtomicBool::new(false),
                    fail_set_len: AtomicBool::new(false),
                })
            }
        }

        impl WalIo for FaultIo {
            fn open_rw(&self, path: &Path, create: bool) -> io::Result<File> {
                if create && self.fail_open_create.load(Ordering::Relaxed) {
                    return Err(io::Error::other("injected open failure"));
                }
                self.inner.open_rw(path, create)
            }

            fn open_read(&self, path: &Path) -> io::Result<File> {
                self.inner.open_read(path)
            }

            fn remove(&self, path: &Path) -> io::Result<()> {
                if self.fail_unlink.load(Ordering::Relaxed) {
                    return Err(io::Error::other("injected unlink failure"));
                }
                self.inner.remove(path)
            }

            fn write_all(&self, file: &mut File, bytes: &[u8]) -> io::Result<()> {
                if self.fail_write.load(Ordering::Relaxed) {
                    return Err(io::Error::other("injected write failure"));
                }
                self.inner.write_all(file, bytes)
            }

            fn sync_data(&self, file: &File) -> io::Result<()> {
                if self.fail_sync_data.load(Ordering::Relaxed) {
                    return Err(io::Error::other("injected sync failure"));
                }
                self.inner.sync_data(file)
            }

            fn set_len(&self, file: &File, len: u64) -> io::Result<()> {
                if self.fail_set_len.load(Ordering::Relaxed) {
                    return Err(io::Error::other("injected set_len failure"));
                }
                self.inner.set_len(file, len)
            }

            fn metadata_len(&self, file: &File) -> io::Result<u64> {
                self.inner.metadata_len(file)
            }

            fn fsync_dir(&self, path: &Path) -> io::Result<()> {
                if self.fail_fsync_dir.load(Ordering::Relaxed) {
                    return Err(io::Error::other("injected dir fsync failure"));
                }
                self.inner.fsync_dir(path)
            }

            fn write_highwater(&self, wal_dir: &Path, high: u64) -> Result<(), WalError> {
                if self.fail_highwater.load(Ordering::Relaxed) {
                    return Err(WalError::Io(io::Error::other("injected HIGHWATER failure")));
                }
                self.inner.write_highwater(wal_dir, high)
            }

            fn read_dir_names(&self, dir: &Path) -> io::Result<Vec<String>> {
                self.inner.read_dir_names(dir)
            }

            fn open_corrupt(&self, path: &Path) -> io::Result<File> {
                self.inner.open_corrupt(path)
            }

            fn rename(&self, from: &Path, to: &Path) {
                self.inner.rename(from, to)
            }
        }

        pub(super) fn temp_wal_dir(tag: &str) -> PathBuf {
            let dir = std::env::temp_dir().join(format!(
                "cesiumdb_wal_fault_{tag}_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .subsec_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            dir
        }

        fn put(ns: u64, ts: u128, key: &[u8], value: &[u8]) -> WalOp {
            use bytes::Bytes;
            WalOp::Put {
                ns,
                ts,
                key: Bytes::copy_from_slice(key),
                value: Bytes::copy_from_slice(value),
            }
        }

        /// PerCommit + fail_sync_data: the append's fdatasync fails ⇒ the group
        /// fails, the writer receives `StickyFailure`, and the sticky flag blocks
        /// all later appends.
        #[test]
        fn fsync_failure_is_sticky_and_blocks_writes() {
            let dir = temp_wal_dir("sticky_fsync");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let io = FaultIo::new();
            let wal = WalManager::open_with_io(
                dir.clone(),
                WalOptions {
                    sync_mode: WalSyncMode::PerCommit,
                    ..opts(WalSyncMode::PerCommit)
                },
                lock,
                0,
                None,
                io.clone(),
            )
            .unwrap();

            io.fail_sync_data.store(true, Ordering::Relaxed);
            let err = wal
                .append(0, &[put(0, 1, b"k", b"v")])
                .expect_err("fsync failure must fail the append");
            assert!(matches!(
                err,
                CesiumError::WalError(WalError::StickyFailure)
            ));
            assert!(wal.is_failed());
            // sticky: later appends fail fast even after the fault clears
            io.fail_sync_data.store(false, Ordering::Relaxed);
            assert!(matches!(
                wal.append(0, &[put(0, 2, b"k", b"v")]).unwrap_err(),
                CesiumError::WalError(WalError::StickyFailure)
            ));
            // sync_tail reports the sticky failure too
            assert!(matches!(
                wal.sync_tail().unwrap_err(),
                CesiumError::WalError(WalError::StickyFailure)
            ));

            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        /// HIGHWATER write failure ⇒ GC defers (file retained, retry counter
        /// advanced); clearing the fault lets the same flush's GC succeed.
        #[test]
        fn highwater_failure_defers_gc_and_retries() {
            let dir = temp_wal_dir("hw_fault");
            let base = dir.parent().unwrap().to_path_buf();
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let io = FaultIo::new();
            let wal = WalManager::open_with_io(
                dir.clone(),
                opts(WalSyncMode::Group),
                lock,
                0,
                None,
                io.clone(),
            )
            .unwrap();

            wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
            settle_like(&wal);
            wal.request_rotate(1);
            wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap();
            settle_like(&wal);

            io.fail_highwater.store(true, Ordering::Relaxed);
            let seg0 = base.join("segments").join("0");
            std::fs::create_dir_all(&seg0).unwrap();
            wal.gc_after_flush(0, &seg0);
            assert!(
                dir.join(format::file_name(0)).exists(),
                "HIGHWATER failure must retain the file"
            );
            assert!(wal.metrics().gc_retries.load(Ordering::Relaxed) >= 1);

            io.fail_highwater.store(false, Ordering::Relaxed);
            wal.gc_after_flush(0, &seg0);
            assert!(!dir.join(format::file_name(0)).exists(), "retry succeeds");

            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        /// Unlink failure is logged and does not stop the GC sequence (HIGHWATER
        /// already advanced — the file is reclaimed by the recovery sweep later).
        #[test]
        fn unlink_failure_is_logged_and_gc_continues() {
            let dir = temp_wal_dir("unlink_fault");
            let base = dir.parent().unwrap().to_path_buf();
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let io = FaultIo::new();
            let wal = WalManager::open_with_io(
                dir.clone(),
                opts(WalSyncMode::Group),
                lock,
                0,
                None,
                io.clone(),
            )
            .unwrap();

            wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
            settle_like(&wal);
            wal.request_rotate(1);
            wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap();
            settle_like(&wal);

            io.fail_unlink.store(true, Ordering::Relaxed);
            io.fail_fsync_dir.store(true, Ordering::Relaxed);
            let seg0 = base.join("segments").join("0");
            std::fs::create_dir_all(&seg0).unwrap();
            wal.gc_after_flush(0, &seg0);
            assert!(
                dir.join(format::file_name(0)).exists(),
                "unlink failed ⇒ file still present"
            );

            // HIGHWATER already advanced past 0, so an in-run retry is skipped
            // (next_id < gc_next): reclamation of the leaked file falls to the
            // recovery sweep (id < HIGHWATER ⇒ attested flushed)
            wal.shutdown_and_join();
            let (files, stats) = wal_recover(&RealWalIo, &dir, 1).unwrap();
            assert!(
                !dir.join(format::file_name(0)).exists(),
                "recovery sweep reclaims the leaked file"
            );
            assert_eq!(stats.swept_files, 1);
            assert!(
                files.iter().all(|f| f.memtable_id != 0),
                "swept generation never replays"
            );

            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        /// Rotation open failure (create denied) ⇒ group fails with sticky error.
        #[test]
        fn rotation_open_failure_is_sticky() {
            let dir = temp_wal_dir("rot_fault");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let io = FaultIo::new();
            let wal = WalManager::open_with_io(
                dir.clone(),
                opts(WalSyncMode::Group),
                lock,
                0,
                None,
                io.clone(),
            )
            .unwrap();

            wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
            io.fail_open_create.store(true, Ordering::Relaxed);
            wal.request_rotate(1);
            wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap_err();
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline && !wal.is_failed() {
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(wal.is_failed());

            wal.shutdown_and_join();
            io.fail_open_create.store(false, Ordering::Relaxed);
            std::fs::remove_dir_all(&dir).unwrap();
        }

        /// Segment-fsync failure at GC ⇒ liveness: file retained, retry counter
        /// advanced.
        #[test]
        fn segment_fsync_failure_defers_gc() {
            let dir = temp_wal_dir("segfsync_fault");
            let base = dir.parent().unwrap().to_path_buf();
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let io = FaultIo::new();
            let wal = WalManager::open_with_io(
                dir.clone(),
                opts(WalSyncMode::Group),
                lock,
                0,
                None,
                io.clone(),
            )
            .unwrap();

            wal.append(0, &[put(0, 1, b"a", b"1")]).unwrap();
            wal.request_rotate(1);
            wal.append(1, &[put(0, 2, b"b", b"2")]).unwrap();
            settle_like(&wal);

            io.fail_sync_data.store(true, Ordering::Relaxed);
            let seg0 = base.join("segments").join("0");
            std::fs::create_dir_all(&seg0).unwrap();
            // give the segment dir a file so its sync_data actually runs and
            // fails under the fault
            std::fs::write(seg0.join("0"), b"segment-payload").unwrap();
            wal.gc_after_flush(0, &seg0);
            assert!(
                dir.join(format::file_name(0)).exists(),
                "segment fsync failure retains the file"
            );
            assert!(wal.metrics().gc_retries.load(Ordering::Relaxed) >= 1);

            io.fail_sync_data.store(false, Ordering::Relaxed);
            wal.gc_after_flush(0, &seg0);
            assert!(!dir.join(format::file_name(0)).exists(), "retry succeeds");

            wal.shutdown_and_join();
            std::fs::remove_dir_all(&dir).unwrap();
        }

        /// Recovery I/O faults: a torn tail whose truncation (set_len) fails
        /// propagates as a hard error — never a half-quarantined file.
        #[test]
        fn recovery_quarantine_set_len_failure_propagates() {
            use super::recover as wal_recover;
            let dir = temp_wal_dir("rec_fault");
            std::fs::create_dir_all(&dir).unwrap();

            let io = FaultIo::new();
            let wal = {
                let lock = WalManager::acquire_lock(&dir).unwrap();
                WalManager::open_with_io(
                    dir.clone(),
                    opts(WalSyncMode::Group),
                    lock,
                    0,
                    None,
                    io.clone(),
                )
                .unwrap()
            };
            wal.append(0, &[put(0, 1, b"good", b"v")]).unwrap();
            settle_like(&wal);
            wal.shutdown_and_join();

            // cut into the last record: a torn tail
            let path = dir.join(format::file_name(0));
            let data = std::fs::read(&path).unwrap();
            let scan = format::scan_file(&path, &data, 0).unwrap();
            assert_eq!(scan.records.len(), 1);
            // cut INTO the record body (not the preallocated zero tail — those
            // read as legal padding and no tail is torn)
            let cut = 90u64;
            assert!(cut < scan.valid_end);
            std::fs::write(&path, &data[..cut as usize]).unwrap();

            io.fail_set_len.store(true, Ordering::Relaxed);
            let err = wal_recover(&*io, &dir, 0).unwrap_err();
            assert!(
                matches!(err, CesiumError::WalError(WalError::Io(_))),
                "set_len failure propagates as WalError::Io"
            );

            io.fail_set_len.store(false, Ordering::Relaxed);
            // the cut destroyed the record's only fragment: zero batches replay,
            // the tail is quarantined, and the file stays as the active resume
            let (files, stats) = wal_recover(&RealWalIo, &dir, 0).unwrap();
            assert_eq!(files.len(), 1);
            assert_eq!(files[0].batches.len(), 0);
            assert_eq!(stats.quarantined_files, 1);

            std::fs::remove_dir_all(&dir).unwrap();
        }

        fn settle_like(wal: &WalManager) {
            wal.sync_tail().expect("sync_tail");
        }

}


mod sweep_fault_tests {
    use crate::wal::*;


        use super::{
            fault_tests::temp_wal_dir,
            *,
        };

        /// Recovery sweep with an injected unlink failure ⇒ hard error (the
        /// operator must know reclamation failed; replay never silently skips).
        #[test]
        fn sweep_unlink_failure_is_a_hard_error() {
            use super::recover as wal_recover;
            let dir = temp_wal_dir("sweep_fault");
            std::fs::create_dir_all(&dir).unwrap();
            // a file below the HIGHWATER mark: attested flushed, subject to sweep
            let path = dir.join(format::file_name(0));
            std::fs::write(&path, FileHeader::new(0, 0).encode()).unwrap();
            super::write_highwater(&dir, 1).unwrap();

            let io = super::fault_tests::FaultIo::new();
            io.fail_unlink.store(true, Ordering::Relaxed);
            let err = wal_recover(&*io, &dir, 1).unwrap_err();
            assert!(matches!(err, CesiumError::WalError(WalError::Io(_))));
            assert!(path.exists(), "failed sweep keeps the file on disk");
            std::fs::remove_dir_all(&dir).unwrap();
        }

        /// Mirrors the fill-probe shape that surfaced the corruption: Off
        /// mode, single-op batches, one memtable generation, tens of
        /// thousands of records crossing many 32 KiB block boundaries.
        /// Every appended op must replay byte-identical with no quarantine.
        #[test]
        fn off_mode_many_small_appends_replay_clean() {
            use bytes::Bytes;
            use super::recover as wal_recover;
            fn put(ns: u64, ts: u128, key: &[u8], value: &[u8]) -> WalOp {
                WalOp::Put {
                    ns,
                    ts,
                    key: Bytes::copy_from_slice(key),
                    value: Bytes::copy_from_slice(value),
                }
            }
            let dir = temp_wal_dir("many_small_off");
            let lock = WalManager::acquire_lock(&dir).unwrap();
            let wal_opts = WalOptions {
                sync_mode: WalSyncMode::Off,
                fsync_interval: Duration::from_millis(20),
                segment_size: 8 * 1024 * 1024,
                buffer_bytes: 64 * 1024 * 1024,
            };
            let wal = WalManager::open(dir.clone(), wal_opts, lock, 0, None).unwrap();

            let n: u64 = 20_000;
            for i in 0..n {
                let key = format!("key_{i:010}");
                let value = format!("value_{i:010}");
                wal.append(
                    0,
                    &[put(
                        0,
                        i as u128,
                        key.as_bytes(),
                        value.as_bytes(),
                    )],
                )
                .unwrap();
            }
            wal.shutdown_and_join();

            let high = WalManager::read_high_water(&dir);
            let (files, stats) =
                wal_recover(&*std::sync::Arc::new(crate::wal::RealWalIo), &dir, high)
                    .unwrap();
            let total: u64 = files
                .iter()
                .map(|f| f.batches.iter().map(|b| b.len() as u64).sum::<u64>())
                .sum();
assert_eq!(stats.quarantined_files, 0, "no torn tails");
            assert_eq!(total, n, "every appended op replays");
            std::fs::remove_dir_all(&dir).unwrap();
        }

}


