//! CesiumDB benchmark binary — db_bench equivalent
//!
//! Usage:
//!   cargo run --release --bin bench -- --benchmarks=fillrandom,stats
//! --db=/tmp/cesiumdb_bench   cargo run --release --bin bench --
//! --benchmarks=readwhilewriting --db=/tmp/cesiumdb_bench --duration=60
//! --threads=8
//!
//! Workload semantics mirror RocksDB db_bench so `compare_bench.sh` can pair
//! the two engines: same benchmark names, same output shape
//! (`ops/sec`, `micros/op`, `MB/s`, percentiles, `(X of Y found)` on reads),
//! and fixed-count runs report exact operation counts — duration-limited
//! runs count every completed op rather than extrapolating.

use std::{
    env,
    fs,
    io::Write as _,
    ops::Bound,
    path::PathBuf,
    sync::{
        Arc,
        Mutex,
        atomic::{
            AtomicBool,
            AtomicU64,
            Ordering,
        },
    },
    thread,
    time::{
        Duration,
        Instant,
        SystemTime,
    },
};

use cesiumdb::{
    Db,
    DbOptions,
};
use rand::{
    Rng,
    SeedableRng,
    rngs::StdRng,
};

// ============================================================================
// CLI Arguments
// ============================================================================

#[derive(Clone)]
struct Args {
    benchmarks: Vec<String>,
    db: String,
    num: u64,
    key_size: usize,
    value_size: usize,
    threads: usize,
    duration: u64,
    writes: u64,
    use_existing_db: bool,
    sync: bool,
    seed: u64,
    report_file: Option<String>,
    memtable_size: u64,
    max_memtables: u64,
    target_segment_size: u64,
    l0_trigger: usize,
    l0_stop: usize,
    max_background_jobs: usize,
    max_db_size_gb: u64,
    wal_mode: String,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            benchmarks: vec!["fillseq".to_string()],
            db: "/tmp/cesiumdb_bench".to_string(),
            num: 1_000_000,
            key_size: 20,
            value_size: 400,
            threads: 1,
            duration: 0,
            writes: 0,
            use_existing_db: false,
            sync: false,
            seed: 0,
            report_file: None,
            memtable_size: 64 * 1024 * 1024,
            max_memtables: 8,
            target_segment_size: 64 * 1024 * 1024,
            l0_trigger: 8,
            l0_stop: 16,
            max_background_jobs: 8,
            max_db_size_gb: 0,
            wal_mode: "group".to_string(),
        }
    }
}

fn next_arg(i: &mut usize) -> String {
    *i += 1;
    env::args().nth(*i).unwrap_or_else(|| {
        eprintln!("Expected value after argument");
        std::process::exit(1);
    })
}

fn parse_args() -> Args {
    let mut args = Args::default();
    let mut i = 1;
    while i < env::args().len() {
        let raw = env::args().nth(i).unwrap();
        // Support both --key=value and --key value
        let (key, mut value) = if let Some(eq) = raw.find('=') {
            (raw[..eq].to_string(), Some(raw[eq + 1..].to_string()))
        } else {
            (raw.clone(), None)
        };

        let get_val = |v: &mut Option<String>, i: &mut usize| -> String {
            v.take().unwrap_or_else(|| next_arg(i))
        };

        let parse = |v: String| -> u64 {
            v.parse().unwrap_or_else(|_| {
                eprintln!("Invalid numeric value: {v}");
                std::process::exit(1);
            })
        };

        match key.as_str() {
            | "--benchmarks" => {
                let v = get_val(&mut value, &mut i);
                args.benchmarks = v.split(',').map(|s| s.to_string()).collect();
            },
            | "--db" => args.db = get_val(&mut value, &mut i),
            | "--num" => args.num = parse(get_val(&mut value, &mut i)),
            | "--key_size" => args.key_size = parse(get_val(&mut value, &mut i)) as usize,
            | "--value_size" => args.value_size = parse(get_val(&mut value, &mut i)) as usize,
            | "--threads" => args.threads = parse(get_val(&mut value, &mut i)) as usize,
            | "--duration" => args.duration = parse(get_val(&mut value, &mut i)),
            | "--writes" => args.writes = parse(get_val(&mut value, &mut i)),
            | "--use_existing_db" => {
                args.use_existing_db = get_val(&mut value, &mut i) == "1";
            },
            | "--sync" => args.sync = get_val(&mut value, &mut i) == "1",
            | "--seed" => args.seed = parse(get_val(&mut value, &mut i)),
            | "--report_file" => args.report_file = Some(get_val(&mut value, &mut i)),
            | "--memtable_size" => {
                args.memtable_size = parse(get_val(&mut value, &mut i));
            },
            | "--max_memtables" => {
                args.max_memtables = parse(get_val(&mut value, &mut i));
            },
            | "--target_segment_size" => {
                args.target_segment_size = parse(get_val(&mut value, &mut i));
            },
            | "--l0_trigger" => args.l0_trigger = parse(get_val(&mut value, &mut i)) as usize,
            | "--l0_stop" => args.l0_stop = parse(get_val(&mut value, &mut i)) as usize,
            | "--max_background_jobs" => {
                args.max_background_jobs = parse(get_val(&mut value, &mut i)) as usize;
            },
            | "--wal_mode" => {
                args.wal_mode = get_val(&mut value, &mut i).to_lowercase();
            },
            | "--max_db_size_gb" => {
                args.max_db_size_gb = parse(get_val(&mut value, &mut i));
            },
            | _ => {
                eprintln!("Unknown argument: {}", raw);
                std::process::exit(1);
            },
        }
        i += 1;
    }
    args
}

// ============================================================================
// Key / Value Generation
// ============================================================================

fn generate_key(key_size: usize, idx: u64) -> Vec<u8> {
    let mut key = format!("user{}", idx).into_bytes();
    key.resize(key_size, b'0');
    key
}

fn generate_value(value_size: usize, seed: u64) -> Vec<u8> {
    let mut data = vec![0u8; value_size];
    let mut s = seed;
    for byte in data.iter_mut() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        *byte = (s >> 32) as u8;
    }
    data
}

// ============================================================================
// Benchmark Metrics
// ============================================================================

const MAX_LATENCY_SAMPLES: usize = 1_000_000;

struct BenchmarkResult {
    name: String,
    ops: u64,
    /// Gets that found a live value (read workloads only).
    found: u64,
    seconds: f64,
    bytes: u64,
    latencies: Vec<u64>, // microseconds, sorted
}

impl BenchmarkResult {
    fn ops_per_sec(&self) -> f64 {
        self.ops as f64 / self.seconds.max(0.0001)
    }

    fn mb_per_sec(&self) -> f64 {
        (self.bytes as f64 / (1024.0 * 1024.0)) / self.seconds.max(0.0001)
    }

    fn micros_per_op(&self) -> f64 {
        (self.seconds * 1_000_000.0) / self.ops.max(1) as f64
    }

    fn percentile(&self, p: f64) -> f64 {
        if self.latencies.is_empty() {
            return 0.0;
        }
        let idx = ((self.latencies.len() as f64 - 1.0) * p) as usize;
        self.latencies[idx] as f64
    }

    fn print(&self) {
        // db_bench semantics: the rate is AGGREGATE ops/sec across all
        // threads (for RWW: reads across all reader threads, writer excluded);
        // found/sec is NOT the rate — a low-hit-rate workload would otherwise
        // underreport reads by the miss ratio. "(X of Y found)" only appears
        // when hits were tracked.
        let rate_label = if self.found > 0 {
            "reads/sec"
        } else {
            "ops/sec"
        };
        let found_suffix = if self.found > 0 {
            format!(" ({} of {} found)", self.found, self.ops)
        } else {
            String::new()
        };
        let ops_per_sec = self.ops_per_sec();
        println!(
            "{:>14} : {:>10.3} micros/op {:>10.0} {} {:>10.3} seconds {:>15} operations; {:>10.1} MB/s{}",
            self.name,
            self.micros_per_op(),
            ops_per_sec,
            rate_label,
            self.seconds,
            self.ops,
            self.mb_per_sec(),
            found_suffix
        );
        if !self.latencies.is_empty() {
            println!(
                "               P50: {:.1} us  P99: {:.1} us  P99.9: {:.1} us  P99.99: {:.1} us",
                self.percentile(0.50),
                self.percentile(0.99),
                self.percentile(0.999),
                self.percentile(0.9999)
            );
        }
    }
}

/// Bounded latency reservoir shared across workers. When full, a new sample
/// replaces a pseudo-random existing slot (deterministic stride — good
/// enough for percentile shape at 1M samples).
struct LatencyReservoir {
    samples: Mutex<Vec<u64>>,
}

impl LatencyReservoir {
    fn new() -> Self {
        Self {
            samples: Mutex::new(Vec::with_capacity(1_000_000)),
        }
    }

    fn record_batch(&self, batch: &mut Vec<u64>) {
        let mut vec = self.samples.lock().unwrap();
        for &micros in batch.iter() {
            if vec.len() < MAX_LATENCY_SAMPLES {
                vec.push(micros);
            } else {
                let idx = (micros as usize) % vec.len();
                vec[idx] = micros;
            }
        }
        batch.clear();
    }

    fn sorted(self) -> Vec<u64> {
        let mut vec = self.samples.into_inner().unwrap();
        vec.sort_unstable();
        vec
    }
}

/// Per-worker latency accumulator; flushed to the shared reservoir in
/// batches to avoid lock traffic on every op.
struct LocalLatencies {
    local: Vec<u64>,
}

impl LocalLatencies {
    fn new() -> Self {
        Self {
            local: Vec::with_capacity(100_000),
        }
    }

    fn push(&mut self, micros: u64) {
        self.local.push(micros);
    }

    fn flush(&mut self, reservoir: &LatencyReservoir) {
        if !self.local.is_empty() {
            reservoir.record_batch(&mut self.local);
        }
    }
}

// ============================================================================
// Shared Runner Plumbing
// ============================================================================

/// What one benchmark operation did — drives ops/found accounting.
enum OpOutcome {
    Write,
    Read { hit: bool },
}

struct RunCounters {
    ops: AtomicU64,
    found: AtomicU64,
    shutdown: AtomicBool,
}

impl RunCounters {
    fn new() -> Self {
        Self {
            ops: AtomicU64::new(0),
            found: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
        }
    }

    fn record(&self, outcome: OpOutcome) {
        self.ops.fetch_add(1, Ordering::Relaxed);
        if let OpOutcome::Read { hit: true } = outcome {
            self.found.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// How long the workload runs: a fixed op count split across threads, or a
/// wall-clock deadline (exact op counting in both modes).
enum Workload {
    Count(u64),
    For(Duration),
}

/// Spawns `threads` workers, each looping the closure until its workload is
/// exhausted. The closure receives the worker's seeded RNG and returns the
/// outcome of one operation.
fn run_workers(
    db: &Arc<Db>,
    args: &Args,
    workload: Workload,
    mut op: impl FnMut(&Arc<Db>, &mut StdRng) -> OpOutcome + Send + Sync + Clone + 'static,
) -> (u64, u64, f64, Vec<u64>) {
    let threads = args.threads.max(1);
    let counters = Arc::new(RunCounters::new());
    let reservoir = Arc::new(LatencyReservoir::new());
    let start = Instant::now();

    let (count_per_thread, deadline) = match workload {
        | Workload::Count(total) => (Some(total / threads as u64), None),
        | Workload::For(d) => (None, Some(Instant::now() + d)),
    };

    let workers: Vec<_> = (0..threads)
        .map(|tid| {
            let db = db.clone();
            let counters = counters.clone();
            let reservoir = reservoir.clone();
            let op = op.clone();
            let seed = args.seed.wrapping_add(tid as u64);
            thread::spawn(move || {
                let mut rng = StdRng::seed_from_u64(seed);
                let mut op = op;
                let mut lat = LocalLatencies::new();
                let mut done = 0u64;
                loop {
                    if let Some(count) = count_per_thread &&
                        done >= count
                    {
                        break;
                    }
                    if let Some(deadline) = deadline &&
                        Instant::now() >= deadline
                    {
                        break;
                    }
                    if counters.shutdown.load(Ordering::Relaxed) {
                        break;
                    }
                    let op_start = Instant::now();
                    let outcome = op(&db, &mut rng);
                    lat.push(op_start.elapsed().as_micros() as u64);
                    counters.record(outcome);
                    done += 1;
                    if lat.local.len() >= 100_000 {
                        lat.flush(&reservoir);
                    }
                }
                lat.flush(&reservoir);
            })
        })
        .collect();

    for w in workers {
        let _ = w.join();
    }

    let elapsed = start.elapsed().as_secs_f64();
    let ops = counters.ops.load(Ordering::Relaxed);
    let found = counters.found.load(Ordering::Relaxed);
    let latencies = Arc::try_unwrap(reservoir)
        .map(|r| r.sorted())
        .unwrap_or_else(|_| Vec::new());
    (ops, found, elapsed, latencies)
}

// ============================================================================
// Database Setup
// ============================================================================

fn open_db(args: &Args) -> Arc<Db> {
    let mut opts = DbOptions::default();
    opts.data_dir(PathBuf::from(&args.db))
        .memtable_size(args.memtable_size)
        .max_memtables(args.max_memtables);

    let mut scheduler = cesiumdb::compaction::SchedulerConfig::default();
    scheduler.l0_compaction_trigger = args.l0_trigger;
    scheduler.l0_stop_writes_trigger = args.l0_stop;
    scheduler.target_segment_size = args.target_segment_size;
    opts.scheduler_config(scheduler);

    match args.wal_mode.as_str() {
        | "group" => {
            opts.wal_enabled(true);
            opts.wal_sync_mode(cesiumdb::WalSyncMode::Group);
        },
        | "percommit" => {
            opts.wal_enabled(true);
            opts.wal_sync_mode(cesiumdb::WalSyncMode::PerCommit);
        },
        | "off" => {
            opts.wal_enabled(true);
            opts.wal_sync_mode(cesiumdb::WalSyncMode::Off);
        },
        | "none" => {
            opts.wal_enabled(false);
        },
        | other => panic!("unknown --wal_mode {other} (group|percommit|off|none)"),
    }

    Db::open(opts).unwrap()
}

// ============================================================================
// Benchmarks
// ============================================================================

fn run_fillseq(db: &Arc<Db>, args: &Args) -> BenchmarkResult {
    // RocksDB db_bench semantics: fillseq runs on all --threads threads, each
    // pulling the next sequential key index from one shared generator, for
    // `--writes`-or-num TOTAL ops. A shared AtomicU64 reproduces that handoff
    // deterministically (db_bench's shared counter is a data race).
    let num = if args.writes > 0 {
        args.writes
    } else {
        args.num
    };
    let reservoir = Arc::new(LatencyReservoir::new());
    let next = Arc::new(AtomicU64::new(0));
    let ops = Arc::new(AtomicU64::new(0));
    let start = Instant::now();

    let key_size = args.key_size;
    let value_size = args.value_size;
    let sync = args.sync;
    std::thread::scope(|s| {
        for _tid in 0..args.threads.max(1) {
            let db = db.clone();
            let reservoir = reservoir.clone();
            let next = next.clone();
            let ops = ops.clone();
            s.spawn(move || {
                let mut lat = LocalLatencies::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= num {
                        break;
                    }
                    let key = generate_key(key_size, i);
                    let value = generate_value(value_size, i);
                    let op_start = Instant::now();
                    if db.put(&key, &value).is_ok() {
                        ops.fetch_add(1, Ordering::Relaxed);
                    }
                    if sync {
                        let _ = db.sync();
                    }
                    lat.push(op_start.elapsed().as_micros() as u64);
                    if lat.local.len() >= 100_000 {
                        lat.flush(&reservoir);
                    }
                }
                lat.flush(&reservoir);
            });
        }
    });

    let elapsed = start.elapsed().as_secs_f64();
    let done = ops.load(Ordering::Relaxed);
    BenchmarkResult {
        name: "fillseq".to_string(),
        ops: done,
        found: 0,
        seconds: elapsed,
        bytes: done * args.value_size as u64,
        latencies: Arc::try_unwrap(reservoir)
            .map(|r| r.sorted())
            .unwrap_or_else(|_| Vec::new()),
    }
}

/// Random writes. With `--use_existing_db` this is `overwrite` semantics
/// (keys already exist); on a fresh DB it is `fillrandom`.
fn run_fillrandom(db: &Arc<Db>, args: &Args, name: &str) -> BenchmarkResult {
    let workload = if args.duration > 0 {
        Workload::For(Duration::from_secs(args.duration))
    } else if args.writes > 0 {
        Workload::Count(args.writes)
    } else {
        Workload::Count(args.num)
    };

    let key_size = args.key_size;
    let value_size = args.value_size;
    let num = args.num;
    let (ops, _found, elapsed, latencies) = run_workers(db, args, workload, move |db, rng| {
        let idx = rng.random::<u64>() % num;
        let key = generate_key(key_size, idx);
        let value = generate_value(value_size, rng.random::<u64>());
        db.put(&key, &value).unwrap();
        OpOutcome::Write
    });

    BenchmarkResult {
        name: name.to_string(),
        ops,
        found: 0,
        seconds: elapsed,
        bytes: ops * args.value_size as u64,
        latencies,
    }
}

fn run_readrandom(db: &Arc<Db>, args: &Args) -> BenchmarkResult {
    let workload = if args.duration > 0 {
        Workload::For(Duration::from_secs(args.duration))
    } else {
        Workload::Count(args.num)
    };

    let key_size = args.key_size;
    let num = args.num;
    let (ops, found, elapsed, latencies) = run_workers(db, args, workload, move |db, rng| {
        let idx = rng.random::<u64>() % num;
        let key = generate_key(key_size, idx);
        let hit = matches!(db.get(&key), Ok(Some(_)));
        OpOutcome::Read { hit }
    });

    BenchmarkResult {
        name: "readrandom".to_string(),
        ops,
        found,
        seconds: elapsed,
        bytes: ops * args.value_size as u64,
        latencies,
    }
}

/// RocksDB db_bench semantics: 1 writer, N-1 readers, duration-driven
/// (defaults to 30s when no --duration is given).
fn run_readwhilewriting(db: &Arc<Db>, args: &Args) -> BenchmarkResult {
    let duration = if args.duration > 0 {
        Duration::from_secs(args.duration)
    } else {
        Duration::from_secs(30)
    };

    // RocksDB db_bench semantics: "1 writer, N threads doing random reads" —
    // all --threads threads read, plus one background writer (N readers + 1
    // writer total, NOT N-1).
    let read_threads = args.threads.max(1);

    let start = Instant::now();
    let read_counters = Arc::new(RunCounters::new());
    let write_counters = Arc::new(RunCounters::new());
    let reservoir = Arc::new(LatencyReservoir::new());
    let shutdown = Arc::new(AtomicBool::new(false));
    let deadline = Instant::now() + duration;

    let num = args.num;
    let key_size = args.key_size;
    let value_size = args.value_size;

    let mut workers = Vec::new();

    // Readers (N-1)
    for tid in 0..read_threads {
        let db = db.clone();
        let counters = read_counters.clone();
        let reservoir = reservoir.clone();
        let shutdown = shutdown.clone();
        let seed = args.seed.wrapping_add(tid as u64).wrapping_add(1_000_000);
        workers.push(thread::spawn(move || {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut lat = LocalLatencies::new();
            while Instant::now() < deadline && !shutdown.load(Ordering::Relaxed) {
                let idx = rng.random::<u64>() % num;
                let key = generate_key(key_size, idx);
                let op_start = Instant::now();
                let hit = matches!(db.get(&key), Ok(Some(_)));
                lat.push(op_start.elapsed().as_micros() as u64);
                counters.record(OpOutcome::Read { hit });
                if lat.local.len() >= 100_000 {
                    lat.flush(&reservoir);
                }
            }
            lat.flush(&reservoir);
        }));
    }

    // Writer (1)
    {
        let db = db.clone();
        let counters = write_counters.clone();
        let shutdown = shutdown.clone();
        let seed = args.seed.wrapping_add(2_000_000);
        workers.push(thread::spawn(move || {
            let mut rng = StdRng::seed_from_u64(seed);
            while Instant::now() < deadline && !shutdown.load(Ordering::Relaxed) {
                let idx = rng.random::<u64>() % num;
                let key = generate_key(key_size, idx);
                let value = generate_value(value_size, rng.random::<u64>());
                let _ = db.put(&key, &value);
                counters.record(OpOutcome::Write);
            }
        }));
    }

    for w in workers {
        let _ = w.join();
    }

    let elapsed = start.elapsed().as_secs_f64();
    let read_ops = read_counters.ops.load(Ordering::Relaxed);
    let found = read_counters.found.load(Ordering::Relaxed);
    let write_ops = write_counters.ops.load(Ordering::Relaxed);

    BenchmarkResult {
        name: "readwhilewriting".to_string(),
        ops: read_ops,
        found,
        seconds: elapsed,
        bytes: write_ops * args.value_size as u64,
        latencies: Arc::try_unwrap(reservoir)
            .map(|r| r.sorted())
            .unwrap_or_else(|_| Vec::new()),
    }
}

fn run_seekrandom(db: &Arc<Db>, args: &Args) -> BenchmarkResult {
    let workload = if args.duration > 0 {
        Workload::For(Duration::from_secs(args.duration))
    } else {
        Workload::Count(args.num)
    };

    let key_size = args.key_size;
    let num = args.num;
    let (ops, _found, elapsed, latencies) = run_workers(db, args, workload, move |db, rng| {
        let idx = rng.random::<u64>() % num;
        let key = generate_key(key_size, idx);
        let _count = db
            .scan(Bound::Included(&key), Bound::Unbounded)
            .unwrap()
            .take(10)
            .count();
        OpOutcome::Read { hit: false }
    });

    BenchmarkResult {
        name: "seekrandom".to_string(),
        ops,
        found: 0,
        seconds: elapsed,
        bytes: ops * args.value_size as u64,
        latencies,
    }
}

fn run_stats(db: &Arc<Db>, user_bytes: u64) {
    println!("\n=== DB Statistics ===");
    let vstats = db.version_stats();
    println!("Version sequence: {}", vstats.sequence);
    println!("Total segments: {}", vstats.total_segments);
    println!(
        "Total size: {} bytes ({:.2} GB)",
        vstats.total_size,
        vstats.total_size as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!("L0 segments: {}", vstats.l0_segments);
    println!("Num levels: {}", vstats.num_levels);

    if let Ok(stats) = db.compaction_stats() {
        println!("\n=== Compaction Statistics ===");
        println!("{}", stats);
    }

    let wal_bytes = db.wal_metrics().map(|m| m.bytes_written).unwrap_or(0);

    let io = db.io_stats();
    let compact_written = io.compact_bytes_written();
    let compact_read = io.compact_bytes_read();
    let total_written = wal_bytes + io.flush_bytes_written + compact_written;
    if user_bytes > 0 {
        println!("\n=== Write Amplification ===");
        println!("user_bytes: {}", user_bytes);
        println!("wal_bytes: {}", wal_bytes);
        println!(
            "flush_bytes: {} (flushes: {})",
            io.flush_bytes_written, io.flush_count
        );
        println!("compact_read_bytes: {}", compact_read);
        println!("compact_write_bytes: {}", compact_written);
        println!("total_write_bytes: {}", total_written);
        println!(
            "shadow_bytes: session={} flush={} (device bytes never installed — excluded from WA)",
            io.shadow_bytes.0, io.shadow_bytes.1
        );
        // Identity gate (§17.6/R6-6): the printed row IS the counter
        // arithmetic — zero tolerance by construction; the WA denominator
        // deliberately excludes manifest IO, dir metadata, fsync/journal
        // writes, unlink discards, prealloc churn, and quarantine renames
        // (the enumerated device-slip classes of S6).
        println!(
            "write_amp: {:.3} x",
            total_written as f64 / user_bytes as f64
        );
        // R2-7: a row prints on r>0 OR w>0 — the skip(1) filter made L0's
        // read row unprintable.
        let levels: Vec<String> = io
            .compact_by_level
            .iter()
            .enumerate()
            .filter(|(_, (r, w))| *r > 0 || *w > 0)
            .map(|(lvl, (r, w))| format!("L{lvl}:r{r}/w{w}"))
            .collect();
        println!("compact_write_by_level: {}", levels.join(" "));
    }

    if let Some(m) = db.wal_metrics() {
        println!("\n=== WAL Metrics ===");
        println!(
            "Appends: {}  Groups: {}  Fsyncs: {}",
            m.appends, m.groups, m.fsyncs
        );
        println!(
            "Avg fsync: {:.1} us  Bytes written: {:.2} MB  Duplicate crossings: {}",
            m.avg_fsync_ns as f64 / 1000.0,
            m.bytes_written as f64 / (1024.0 * 1024.0),
            m.duplicate_crossings
        );
        println!(
            "GC passes: {}  Files unlinked: {}  Retries: {}  Deferred: {}",
            m.gc_passes, m.gc_files_unlinked, m.gc_retries, m.gc_deferred
        );
        println!(
            "Recovered: {} ops / {:.2} MB / {} corrupt files",
            m.recovered_ops,
            m.recovered_bytes as f64 / (1024.0 * 1024.0),
            m.corrupt_files
        );
    }

    let read_amp = db.read_amp_stats();
    println!("\n=== Read Amplification ===");
    println!("Total gets: {}", read_amp.total_gets);
    println!("L0 segments checked: {}", read_amp.l0_segments_checked);
    println!("LN segments checked: {}", read_amp.ln_segments_checked);
    if read_amp.total_gets > 0 {
        println!(
            "Avg L0 checks per get: {:.2}",
            read_amp.l0_segments_checked as f64 / read_amp.total_gets as f64
        );
        println!(
            "Avg LN checks per get: {:.2}",
            read_amp.ln_segments_checked as f64 / read_amp.total_gets as f64
        );
    }

    let stalls = db.stall_stats();
    println!("\n=== Write Stalls ===");
    println!(
        "L0-stop gate: {} events, {:.1} ms total, {} writers blocked",
        stalls.l0_stop_events,
        stalls.l0_stop_ns_total as f64 / 1_000_000.0,
        stalls.l0_stop_writers
    );
    println!(
        "Frozen-capacity gate: {} events, {:.1} ms total, {} writers blocked",
        stalls.frozen_events,
        stalls.frozen_ns_total as f64 / 1_000_000.0,
        stalls.frozen_writers
    );
    println!();
}

fn run_flush(db: &Arc<Db>) {
    println!("Flushing memtables...");
    let start = Instant::now();
    db.sync().unwrap();
    println!("Flush completed in {:.3}s", start.elapsed().as_secs_f64());
}

fn run_waitforcompaction(db: &Arc<Db>, args: &Args) {
    println!("Waiting for compactions to finish...");
    let timeout = if args.duration > 0 {
        args.duration
    } else {
        300
    };
    let start = Instant::now();
    // Settle contract = RocksDB's WaitForCompact ("probably done"): the
    // background queue is empty. Must hold across two polls — a single
    // empty snapshot races the coordinator's 100ms idle tick and exits
    // while work is still being admitted. Waiting for a deeper drain than
    // an empty queue would bill this run for compaction work that
    // RocksDB's counter window defers, skewing the write-amp comparison.
    let mut consecutive_idle = 0u32;
    loop {
        let idle = db
            .compaction_stats()
            .map(|stats| stats.queued_jobs == 0 && stats.in_progress_jobs == 0)
            .unwrap_or(true);
        if idle {
            consecutive_idle += 1;
            if consecutive_idle >= 2 {
                println!(
                    "Compactions finished in {:.1}s",
                    start.elapsed().as_secs_f64()
                );
                return;
            }
        } else {
            consecutive_idle = 0;
        }
        if start.elapsed().as_secs() >= timeout {
            println!("Timeout waiting for compactions");
            return;
        }
        thread::sleep(Duration::from_secs(1));
    }
}

fn run_benchmark(
    bench_name: &str,
    db: &Arc<Db>,
    args: &Args,
    user_bytes: u64,
) -> Option<BenchmarkResult> {
    match bench_name {
        | "fillseq" => Some(run_fillseq(db, args)),
        | "fillrandom" => Some(run_fillrandom(db, args, "fillrandom")),
        | "overwrite" => Some(run_fillrandom(db, args, "overwrite")),
        | "readrandom" => Some(run_readrandom(db, args)),
        | "readwhilewriting" => Some(run_readwhilewriting(db, args)),
        | "seekrandom" => Some(run_seekrandom(db, args)),
        | "stats" => {
            run_stats(db, user_bytes);
            None
        },
        | "flush" => {
            run_flush(db);
            None
        },
        | "waitforcompaction" => {
            run_waitforcompaction(db, args);
            None
        },
        | _ => {
            eprintln!("Unknown benchmark: {}", bench_name);
            None
        },
    }
}

// ============================================================================
// Report / TSV Output
// ============================================================================

fn write_report(report_file: &str, results: &[BenchmarkResult], args: &Args) {
    let mut file = fs::File::create(report_file).unwrap();
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    writeln!(file, "# CesiumDB benchmark report — epoch={}", now).unwrap();
    writeln!(
        file,
        "# db={} num={} key_size={} value_size={} threads={}",
        args.db, args.num, args.key_size, args.value_size, args.threads
    )
    .unwrap();
    writeln!(
        file,
        "# ops_sec\tfound\tmb_sec\tmicros_op\tp50\tp99\tp99.9\tp99.99\ttest"
    )
    .unwrap();

    for r in results {
        writeln!(
            file,
            "{:.0}\t{}\t{:.1}\t{:.3}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{}",
            r.ops_per_sec(),
            r.found,
            r.mb_per_sec(),
            r.micros_per_op(),
            r.percentile(0.50),
            r.percentile(0.99),
            r.percentile(0.999),
            r.percentile(0.9999),
            r.name
        )
        .unwrap();
    }
}

// ============================================================================
// Main
// ============================================================================

fn main() {
    let mut args = parse_args();

    if !args.use_existing_db {
        let _ = fs::remove_dir_all(&args.db);
    }
    if args.max_db_size_gb > 0 {
        let max_bytes = args.max_db_size_gb * 1024 * 1024 * 1024;
        let bytes_per_key = (args.key_size + args.value_size) as u64;
        args.num = (max_bytes / bytes_per_key) * 90 / 100; // 10% safety margin for LSM overhead
        println!(
            "MAX_DB_SIZE_GB={} -> NUM_KEYS={} (value_size={} + key_size={})",
            args.max_db_size_gb, args.num, args.value_size, args.key_size
        );
    }

    let db = open_db(&args);

    println!("CesiumDB Benchmark");
    println!("DB: {}", args.db);
    println!("WAL mode: {}", args.wal_mode);
    println!(
        "Keys: {}  Key size: {}  Value size: {}",
        args.num, args.key_size, args.value_size
    );
    println!(
        "Threads: {}  Duration: {}s  Writes: {}",
        args.threads, args.duration, args.writes
    );
    println!();

    let mut results: Vec<BenchmarkResult> = Vec::new();
    for bench_name in &args.benchmarks {
        // User bytes for write-amplification accounting: only write
        // benchmarks contribute (each op writes one key+value record);
        // read benchmarks report their read volume separately.
        let user_bytes: u64 = results
            .iter()
            .filter(|r| matches!(r.name.as_str(), "fillseq" | "fillrandom" | "overwrite"))
            .map(|r| r.ops * (args.key_size + args.value_size) as u64)
            .sum();
        if let Some(result) = run_benchmark(bench_name, &db, &args, user_bytes) {
            result.print();
            results.push(result);
        }
    }

    if let Some(ref report_file) = args.report_file {
        write_report(report_file, &results, &args);
        println!("Report written to: {}", report_file);
    }

    let _ = db.close();
}
