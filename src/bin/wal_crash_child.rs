// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Child process for tests/wal_crash.rs: writes acked records and kills
//! itself with SIGKILL at the requested operation. Each ack appends the key
//! index to the ledger and fsyncs it, so the parent can verify the WAL's
//! at-least-once contract after a true process death.

use std::{
    io::Write,
    os::unix::io::AsRawFd,
};

fn main() {
    let mut args = std::env::args().skip(1);
    let mut db = None;
    let mut ledger = None;
    let mut ops = 100usize;
    let mut kill_at = 50usize;
    while let Some(a) = args.next() {
        match a.as_str() {
            | "--db" => db = Some(args.next().unwrap()),
            | "--ledger" => ledger = Some(args.next().unwrap()),
            | "--ops" => ops = args.next().unwrap().parse().unwrap(),
            | "--kill-at" => kill_at = args.next().unwrap().parse().unwrap(),
            | other => panic!("unknown arg {other}"),
        }
    }
    let db_path = db.expect("--db");
    let ledger_path = ledger.expect("--ledger");

    let mut opts = cesiumdb::DbOptions::new();
    opts.data_dir(std::path::PathBuf::from(&db_path));
    let database = cesiumdb::Db::open(opts).expect("child opens db");

    let mut ledger = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&ledger_path)
        .expect("ledger");

    for i in 0..ops {
        let key = format!("key-{i:06}");
        let value = format!("value-{i:06}-{}", i * 7919 % 1000);
        match database.put(key.as_bytes(), value.as_bytes()) {
            | Ok(()) => {
                // ack = ledger line, then fsync (the ack is only real once
                // the ledger itself survives the kill)
                writeln!(ledger, "{i}").expect("ledger write");
                ledger.flush().expect("ledger flush");
                unsafe {
                    libc::fsync(ledger.as_raw_fd());
                }
            },
            | Err(e) => panic!("write failed before kill: {e}"),
        }
        if i == kill_at {
            // true process death: no Drop, no flush, no cleanup
            unsafe {
                libc::kill(std::process::id() as i32, libc::SIGKILL);
            }
            unreachable!("SIGKILL");
        }
    }

    // completed without reaching kill_at: exit cleanly
    drop(database);
    std::process::exit(0);
}
