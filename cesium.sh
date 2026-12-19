#!/usr/bin/env bash
# cesium.sh — the one benchmarking entry point for CesiumDB.
#
# Subcommands:
#   ./cesium.sh bench <test>            run the cesium bench binary standalone
#                                       (db_bench-style workloads; see `help`)
#   ./cesium.sh compare [BENCH_TYPE]    cesium vs rocksdb, same workload,
#                                       same window (WAL_TIER env selects the
#                                       durability contract)
#   ./cesium.sh sweep                   every benchmark × every WAL tier,
#                                       back-to-back per comparison
#   ./cesium.sh help                    this message
#
# All three share one configuration block, one build-if-missing helper, and
# one results directory.
set -euo pipefail
cd "$(dirname "$0")"

# ---------------------------------------------------------------------------
# Shared configuration (the single source of benchmark defaults)
# ---------------------------------------------------------------------------

# Sizes
K=1024
M=$((1024 * K))
G=$((1024 * M))

# The bench binary: built from xtask (cesium.sh build handles it)
BENCH_BIN="${BENCH_BIN:-target/release/bench}"
ROCKS_BENCH="${ROCKS_BENCH:-../rocksdb/build/db_bench}"

# Workload defaults
DB_DIR="${DB_DIR:-/tmp/cesiumdb_bench}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp}"
NUM_KEYS="${NUM_KEYS:-1000000}"
KEY_SIZE="${KEY_SIZE:-20}"
VALUE_SIZE="${VALUE_SIZE:-400}"
NUM_THREADS="${NUM_THREADS:-8}"
DURATION="${DURATION:-0}"
WRITES="${WRITES:-0}"
SEED="${SEED:-$(date +%s)}"
USE_EXISTING_DB="${USE_EXISTING_DB:-0}"
MAX_DB_SIZE_GB="${MAX_DB_SIZE_GB:-0}"

# Engine shape defaults — realistic settings that avoid pathological write
# amplification: equal-sized levels (multiplier=1) cause endless rewrite
# cycles; exponential growth (multiplier=10) is the standard leveled default.
MEMTABLE_SIZE_MB="${MEMTABLE_SIZE_MB:-128}"
MAX_MEMTABLES="${MAX_MEMTABLES:-4}"

# Comparison-specific defaults (compare/sweep only)
CMP_DB_ROOT="${DB_ROOT:-/tmp}"
CMP_NUM_KEYS="${NUM_KEYS:-11504376}"  # ~5 GiB default; override for smaller runs
MEMTABLE_SIZE_CMP=134217728           # 128 MiB
TARGET_SEGMENT_SIZE_CMP=67108864      # 64 MiB
L0_TRIGGER_CMP=4
L0_STOP_CMP=24
MAX_BACKGROUND_JOBS="${MAX_BACKGROUND_JOBS:-8}"

# Results
SUM=sweep_results.txt
LOG_DIR=sweep_logs

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

usage() {
    cat <<'EOF'
usage: ./cesium.sh <subcommand> [args]

subcommands:
  bench <test>          run the bench binary standalone
                        tests: fillseq fillrandom overwrite readrandom
                        readwhilewriting seekrandom stats flush
                        waitforcompaction fillseq-readrandom
                        fillrandom-readwhilewriting
  compare [BENCH_TYPE]  cesium vs rocksdb on one workload
                        (fillseq|fillrandom|overwrite|readrandom|
                         readwhilewriting|seekrandom; default fillrandom)
  sweep                 full matrix: every benchmark × every WAL tier,
                        back-to-back per comparison
  build                 build the bench binary if missing
  help                  this message

environment (shared):
  BENCH_BIN        path to the bench binary (default target/release/bench)
  DB_DIR           cesium bench DB dir (bench; default /tmp/cesiumdb_bench)
  DB_ROOT          comparison DB root (compare/sweep; default /tmp)
  NUM_KEYS         keyspace size        KEY_SIZE / VALUE_SIZE  entry sizes
  NUM_THREADS      thread count         DURATION / WRITES      time vs count
  SEED             random seed          USE_EXISTING_DB        keep DB
  MEMTABLE_SIZE_MB MAX_MEMTABLES        engine shape
  MAX_DB_SIZE_GB   derive NUM_KEYS from a target DB size (bench)
  WAL_TIER         durability contract for compare/sweep
                   (process|perop|group|none; default process)
  ROCKS_BENCH      path to rocksdb db_bench (default ../rocksdb/build/db_bench)
EOF
}

# Build the bench binary if absent. Idempotent; safe to call repeatedly.
ensure_bench_bin() {
    if [ ! -x "$BENCH_BIN" ]; then
        echo "CesiumDB bench not found at $BENCH_BIN. Building..."
        cargo build --release -p xtask --bin bench
    fi
    if [ ! -x "$BENCH_BIN" ]; then
        echo "error: bench binary still missing after build" >&2
        exit 2
    fi
}

# ---------------------------------------------------------------------------
# `bench` — standalone cesium bench runs (the old benchmark.sh)
# ---------------------------------------------------------------------------

bench_usage() {
    echo "usage: ./cesium.sh bench [--help] <test>"
    echo ""
    echo "Available benchmark tests:"
    echo -e "\tfillseq\t\t\tSequential fill (single-threaded)"
    echo -e "\tfillrandom\t\tRandom fill (multi-threaded)"
    echo -e "\toverwrite\t\tRandom overwrites on existing DB"
    echo -e "\treadrandom\t\tRandom point reads (multi-threaded)"
    echo -e "\treadwhilewriting\tConcurrent reads + writes"
    echo -e "\tseekrandom\t\tRandom range scans"
    echo -e "\tstats\t\t\tPrint DB statistics"
    echo -e "\tflush\t\t\tFlush memtables"
    echo -e "\twaitforcompaction\tWait for background compactions"
    echo -e "\tfillseq-readrandom\tfillseq, then readrandom"
    echo -e "\tfillrandom-readwhilewriting\tfillrandom, then readwhilewriting"
    echo ""
    echo "Environment variables:"
    echo -e "\tDB_DIR\t\t\tDatabase directory (default: /tmp/cesiumdb_bench)"
    echo -e "\tOUTPUT_DIR\t\tOutput directory for reports (default: /tmp)"
    echo -e "\tNUM_KEYS\t\tNumber of keys (default: 1000000)"
    echo -e "\tKEY_SIZE\t\tKey size in bytes (default: 20)"
    echo -e "\tVALUE_SIZE\t\tValue size in bytes (default: 400)"
    echo -e "\tNUM_THREADS\t\tNumber of threads (default: 8)"
    echo -e "\tDURATION\t\tDuration in seconds for time-based tests (default: 0)"
    echo -e "\tWRITES\t\t\tNumber of writes for count-based tests (default: 0)"
    echo -e "\tMEMTABLE_SIZE_MB\tMemtable size in MB (default: 128)"
    echo -e "\tMAX_MEMTABLES\t\tMax memtables before backpressure (default: 4)"
    echo -e "\tSEED\t\t\tRandom seed (default: current time)"
    echo -e "\tUSE_EXISTING_DB\t\t1 = use existing DB, 0 = clean start (default: 0)"
    echo -e "\tMAX_DB_SIZE_GB\t\tDerive NUM_KEYS from target DB size (default: 0 = off)"
    echo -e "\tBENCH_BIN\t\tPath to bench binary (default: target/release/bench)"
}

bench_main() {
    local bench_cmd="${1:-}"
    [ -z "$bench_cmd" ] && bench_cmd="--help"
    if [ "$bench_cmd" = "--help" ] || [ "$bench_cmd" = "help" ]; then
        bench_usage
        return 0
    fi

    ensure_bench_bin

    local db_dir="$DB_DIR"
    local output_dir="$OUTPUT_DIR"
    local memtable_size=$((MEMTABLE_SIZE_MB * M))

    # If MAX_DB_SIZE_GB is set, derive NUM_KEYS from it
    if [ "$MAX_DB_SIZE_GB" -gt 0 ]; then
        local max_db_size_bytes=$((MAX_DB_SIZE_GB * G))
        local bytes_per_key=$((KEY_SIZE + VALUE_SIZE))
        local computed_keys=$((max_db_size_bytes / bytes_per_key))
        # 90% safety margin so LSM overhead doesn't exceed the target
        computed_keys=$((computed_keys * 90 / 100))
        NUM_KEYS=$computed_keys
        echo "MAX_DB_SIZE_GB=${MAX_DB_SIZE_GB} -> NUM_KEYS=${NUM_KEYS} (value_size=${VALUE_SIZE}, key_size=${KEY_SIZE})"
    fi

    local common_params="
  --db=$db_dir
  --num=$NUM_KEYS
  --key_size=$KEY_SIZE
  --value_size=$VALUE_SIZE
  --threads=$NUM_THREADS
  --seed=$SEED
  --use_existing_db=$USE_EXISTING_DB
  --memtable_size=$memtable_size
  --max_memtables=$MAX_MEMTABLES
"
    if [ "$DURATION" -gt 0 ]; then
        common_params="$common_params --duration=$DURATION"
    fi
    if [ "$WRITES" -gt 0 ]; then
        common_params="$common_params --writes=$WRITES"
    fi

    mkdir -p "$output_dir"

    run_benchmark() {
        local name=$1
        local benchmarks=$2
        local extra_params=${3:-}
        local log_file="$output_dir/benchmark_${name}.log"

        echo "Running $name..."
        echo "Command: $BENCH_BIN --benchmarks=$benchmarks $common_params $extra_params"
        echo "Command: $BENCH_BIN --benchmarks=$benchmarks $common_params $extra_params" > "$log_file"

        $BENCH_BIN \
            --benchmarks="$benchmarks" \
            $common_params \
            $extra_params \
            2>&1 | tee -a "$log_file"
    }

    case $bench_cmd in
        fillseq)                        run_benchmark "fillseq" "fillseq,stats" "--threads=1" ;;
        fillrandom)                     run_benchmark "fillrandom" "fillrandom,stats" ;;
        overwrite)                      run_benchmark "overwrite" "overwrite,stats" "--use_existing_db=1" ;;
        readrandom)                     run_benchmark "readrandom" "readrandom,stats" "--use_existing_db=1" ;;
        readwhilewriting)               run_benchmark "readwhilewriting" "readwhilewriting,stats" "--use_existing_db=1" ;;
        seekrandom)                     run_benchmark "seekrandom" "seekrandom,stats" "--use_existing_db=1" ;;
        stats)                          run_benchmark "stats" "stats" "--use_existing_db=1" ;;
        flush)                          run_benchmark "flush" "flush,stats" "--use_existing_db=1" ;;
        waitforcompaction)              run_benchmark "waitforcompaction" "waitforcompaction,stats" "--use_existing_db=1" ;;
        fillseq-readrandom)
            run_benchmark "fillseq" "fillseq" "--threads=1 --use_existing_db=0"
            run_benchmark "readrandom" "readrandom,stats" "--use_existing_db=1"
            ;;
        fillrandom-readwhilewriting)
            run_benchmark "fillrandom" "fillrandom" "--use_existing_db=0"
            run_benchmark "readwhilewriting" "readwhilewriting,stats" "--use_existing_db=1"
            ;;
        *)
            echo "Unknown benchmark: $bench_cmd" >&2
            bench_usage
            return 1
            ;;
    esac

    echo "Benchmark complete. Logs written to $output_dir/benchmark_*.log"
}

# ---------------------------------------------------------------------------
# `compare` — cesium vs rocksdb (the old compare_bench.sh)
# ---------------------------------------------------------------------------

# WAL durability tier — the contract under test for this comparison. Both
# engines are pinned to the SAME tier so every run answers exactly one
# question:
#   process  ack = survives a process crash (WAL written to the OS, never
#            fsynced by the engine)
#            cesium: wal_mode=off         rocks: --sync=0 (rocks default)
#   perop    ack = survived a power loss, per operation
#            cesium: wal_mode=percommit   rocks: --sync=1
#            SLOW on both engines — keep NUM_KEYS small (e.g. 50000)
#   group    ack = bytes durable within a bounded fsync window (~20ms
#            group commit); returns once the OS has the bytes
#            cesium: wal_mode=group       rocks: NO equivalent knob —
#            bracketed by the process tier (sync=0, weaker) and perop tier
#            (sync=1, stronger); rocks row runs at its default
#   none     no WAL at all (nothing survives any crash)
#            cesium: wal_mode=none        rocks: --disable_wal=1
wal_tier_config() {
    case "$WAL_TIER" in
        process) CESIUM_WAL_MODE=off;       ROCKS_SYNC=0; ROCKS_DISABLE_WAL=0
                 TIER_CONTRACT="ack = survives process crash (no engine-driven fsync)" ;;
        perop)   CESIUM_WAL_MODE=percommit; ROCKS_SYNC=1; ROCKS_DISABLE_WAL=0
                 TIER_CONTRACT="ack = survived power loss, per operation" ;;
        group)   CESIUM_WAL_MODE=group;     ROCKS_SYNC=0; ROCKS_DISABLE_WAL=0
                 TIER_CONTRACT="ack = durable within ~20ms fsync window (rocks row = weaker process tier)" ;;
        none)    CESIUM_WAL_MODE=none;      ROCKS_SYNC=0; ROCKS_DISABLE_WAL=1
                 TIER_CONTRACT="no WAL (data lost on any crash)" ;;
        *) echo "Unknown WAL_TIER: $WAL_TIER (process|perop|group|none)" >&2; exit 1 ;;
    esac
}

run_cesium() {
    local bench="$1"
    local existing="${2:-0}"

    # No implicit waitforcompaction: the compaction subsystem is stripped
    # pending the redesign (Db::compact/compaction_stats are todo!), and with
    # no background compaction running, the io_stats snapshot taken by the
    # trailing stats pass already covers the whole workload.
    $BENCH_BIN \
        --benchmarks="${bench},stats" \
        --db="$CMP_DB_ROOT/cesiumdb_cmp" \
        --num="$CMP_NUM_KEYS" \
        --key_size="$KEY_SIZE" \
        --value_size="$VALUE_SIZE" \
        --threads="$NUM_THREADS" \
        --seed="$SEED" \
        --use_existing_db="$existing" \
        --wal_mode="$CESIUM_WAL_MODE" \
        --memtable_size="$MEMTABLE_SIZE_CMP" \
        --max_memtables="$MAX_MEMTABLES" \
        2>&1 | tee "/tmp/cesium_bench_${bench}.log"
}

run_rocksdb() {
    local bench="$1"
    local existing="${2:-0}"

    # db_bench --num is the TOTAL keyspace and TOTAL op count (rand % num,
    # ops split across threads) — same semantics as cesium's bench. Never
    # divide by thread count here; that shrinks rocks' keyspace by THREADS×.

    local existing_flag=""
    if [ "$existing" -eq 1 ]; then
        existing_flag="--use_existing_db=1"
    fi

    local wal_flag=""
    if [ "$ROCKS_DISABLE_WAL" -eq 1 ]; then
        wal_flag="--disable_wal=1"
    fi

    # Duration parity: cesium's readwhilewriting defaults to a 30s window;
    # rocks' is op-count based unless --duration is given.
    local duration_flag=""
    if [ "$bench" = "readwhilewriting" ]; then
        duration_flag="--duration=30"
    fi

    # Write-count parity: db_bench's DoWrite runs `num` ops PER THREAD on
    # write benchmarks (total = num × threads) unless --writes caps each
    # thread. --writes=num/threads makes rocks' total write ops = CMP_NUM_KEYS,
    # matching cesium's bench (num ops split across threads). Reads already
    # split num/threads per thread on both engines.
    local writes_flag=""
    case "$bench" in
        fillseq|fillrandom|overwrite) writes_flag="--writes=$((CMP_NUM_KEYS / NUM_THREADS))" ;;
    esac

    # Identical benchmark list to the cesium side (no implicit
    # waitforcompaction) so both engines measure the same workload window.
    $ROCKS_BENCH \
        --benchmarks="$bench" \
        --db="$CMP_DB_ROOT/rocksdb_cmp" \
        --num="$CMP_NUM_KEYS" \
        --key_size="$KEY_SIZE" \
        --value_size="$VALUE_SIZE" \
        --value_size_distribution_type=fixed \
        --threads="$NUM_THREADS" \
        --seed="$SEED" \
        --sync="$ROCKS_SYNC" \
        --histogram=1 \
        --mmap_read=1 \
        --statistics=1 \
        --use_existing_db="$existing" \
        --write_buffer_size="$MEMTABLE_SIZE_CMP" \
        --max_write_buffer_number="$MAX_MEMTABLES" \
        --target_file_size_base="$TARGET_SEGMENT_SIZE_CMP" \
        --max_bytes_for_level_base=671088640 \
        --max_bytes_for_level_multiplier=10 \
        --level_compaction_dynamic_level_bytes=true \
        --level0_file_num_compaction_trigger="$L0_TRIGGER_CMP" \
        --level0_stop_writes_trigger="$L0_STOP_CMP" \
        --max_background_jobs="$MAX_BACKGROUND_JOBS" \
        --compression_type=none \
        $wal_flag \
        $duration_flag \
        $writes_flag \
        $existing_flag \
        2>&1 | tee "/tmp/rocksdb_bench_${bench}.log"
}

fill_both() {
    echo ">>> Filling CesiumDB (read workload needs a populated DB)..."
    run_cesium fillrandom 0
    echo ""
    echo ">>> Filling RocksDB..."
    run_rocksdb fillrandom 0
    echo ""
}

# --- metric extraction from the tee'd logs ---------------------------------

extract_metric() {
    grep "$2" "$1" 2>/dev/null | head -1 | awk '{for(i=1;i<=NF;i++) if($i=="ops/sec" || $i=="reads/sec") print $(i-1)}' || true
}

extract_mbs() {
    grep "$2" "$1" 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+ MB/s' | grep -oE '[0-9]+\.[0-9]+' || echo "0"
}

extract_time() {
    grep "$2" "$1" 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+ seconds' | grep -oE '[0-9]+\.[0-9]+' || echo "0"
}

extract_p9999() {
    # Cesium prints "P99.99: 41.0 us" on its own line; rocks prints
    # "Percentiles: P50: .. P99.99: 4683.75" (microseconds, no unit).
    local cesium
    cesium=$(grep -A1 "$2" "$1" 2>/dev/null | grep -oE 'P99\.99: [0-9]+\.[0-9]+ us' | head -1 | awk '{print $2}')
    if [ -n "$cesium" ]; then
        echo "$cesium"
    else
        grep -oE 'P99\.99: [0-9]+\.[0-9]+' "$1" 2>/dev/null | head -1 | awk '{print $2}' || echo "0"
    fi
}

extract_found() {
    grep "$2" "$1" 2>/dev/null | head -1 | grep -oE '\([0-9]+ of [0-9]+ found\)' | grep -oE '[0-9]+' | head -1 || echo "?"
}

# Write amplification: total storage bytes written (WAL + flush + compaction)
# per byte of user data. Neither side quiesces via waitforcompaction (the
# cesium compaction API is todo! pending the redesign): cesium's counters are
# inherently settled because no background compaction exists, while RocksDB's
# tickers are snapshotted at exit and may lag trailing background work.
extract_wa() {
    grep "^write_amp:" "$1" 2>/dev/null | head -1 | awk '{print $2}' || true
}

rocks_ticker() {
    grep -oE "$2 COUNT : [0-9]+" "$1" 2>/dev/null | head -1 | grep -oE '[0-9]+$' || echo "0"
}

rocks_wa() {
    local log="$1" user_bytes="$2"
    local wal flush compact
    wal=$(rocks_ticker "$log" "rocksdb.wal.bytes")
    flush=$(rocks_ticker "$log" "rocksdb.flush.write.bytes")
    compact=$(rocks_ticker "$log" "rocksdb.compact.write.bytes")
    awk -v w="$wal" -v f="$flush" -v c="$compact" -v u="$user_bytes" \
        'BEGIN { if (u > 0) printf "%.3f", (w + f + c) / u; else print "0" }'
}

compare_main() {
    local BENCH_TYPE="${1:-fillrandom}"
    WAL_TIER="${WAL_TIER:-process}"
    wal_tier_config

    # Read workloads run against an existing DB (db_bench does not auto-fill);
    # overwrite also targets the existing DB (db_bench sets fresh_db=false for
    # it — it rewrites whatever the previous fill left, on both engines)
    local USE_EXISTING=0
    case "$BENCH_TYPE" in
        readrandom|seekrandom|readwhilewriting|overwrite) USE_EXISTING=1 ;;
    esac

    ensure_bench_bin
    if [ ! -x "$ROCKS_BENCH" ]; then
        echo "RocksDB db_bench not found at $ROCKS_BENCH" >&2
        echo "Build it first: cd ../rocksdb && cmake --build build --target db_bench" >&2
        exit 2
    fi

    echo "========================================"
    echo "Benchmark: $BENCH_TYPE   |   WAL tier: $WAL_TIER"
    echo "Contract: $TIER_CONTRACT"
    echo "Keys: $CMP_NUM_KEYS total  |  Key size: $KEY_SIZE  |  Value size: $VALUE_SIZE"
    echo "Threads: $NUM_THREADS  |  Seed: $SEED"
    echo "Memtable: $MEMTABLE_SIZE_CMP  |  Max memtables: $MAX_MEMTABLES"
    echo "Target segment: $TARGET_SEGMENT_SIZE_CMP"
    echo "L0 trigger: $L0_TRIGGER_CMP  |  L0 stop: $L0_STOP_CMP"
    echo "WAL: cesium=$CESIUM_WAL_MODE  |  rocks=enabled, sync=$ROCKS_SYNC, disable_wal=$ROCKS_DISABLE_WAL"
    echo "========================================"
    echo ""

    if [ "$USE_EXISTING" -eq 1 ]; then
        # Read workload: both engines need a populated DB. Fill when absent;
        # never wipe here — the fill data IS the read workload.
        local cesium_db_dir="$CMP_DB_ROOT/cesiumdb_cmp"
        if [ ! -d "$cesium_db_dir" ] || [ -z "$(ls -A "$cesium_db_dir" 2>/dev/null)" ]; then
            fill_both
        else
            echo ">>> Using existing filled DBs in $cesium_db_dir and $CMP_DB_ROOT/rocksdb_cmp"
            echo "    (remove them or run a fill benchmark to rebuild)"
            echo ""
        fi
    fi

    # --- CesiumDB ---
    echo ">>> Running CesiumDB..."
    run_cesium "$BENCH_TYPE" "$USE_EXISTING"
    echo ""

    # --- RocksDB ---
    echo ">>> Running RocksDB..."
    run_rocksdb "$BENCH_TYPE" "$USE_EXISTING"
    echo ""

    # --- Extract & compare ---
    local cesium_log="/tmp/cesium_bench_${BENCH_TYPE}.log"
    local rocks_log="/tmp/rocksdb_bench_${BENCH_TYPE}.log"
    CE_OPS=$(extract_metric "$cesium_log" "$BENCH_TYPE")
    CE_MB=$(extract_mbs "$cesium_log" "$BENCH_TYPE")
    CE_TIME=$(extract_time "$cesium_log" "$BENCH_TYPE")
    CE_P9999=$(extract_p9999 "$cesium_log" "$BENCH_TYPE")
    CE_FOUND=$(extract_found "$cesium_log" "$BENCH_TYPE")

    RK_OPS=$(extract_metric "$rocks_log" "$BENCH_TYPE")
    RK_MB=$(extract_mbs "$rocks_log" "$BENCH_TYPE")
    RK_TIME=$(extract_time "$rocks_log" "$BENCH_TYPE")
    RK_P9999=$(extract_p9999 "$rocks_log" "$BENCH_TYPE")
    RK_FOUND=$(extract_found "$rocks_log" "$BENCH_TYPE")

    echo "========================================"
    echo "           RESULTS COMPARISON           "
    echo "WAL tier: $WAL_TIER — $TIER_CONTRACT"
    echo "========================================"
    printf "%-20s %15s %15s %10s\n" "Metric" "CesiumDB" "RocksDB" "Winner"
    printf "%-20s %15s %15s %10s\n" "------" "------" "------" "------"
    printf "%-20s %15s %15s %10s\n" "ops/sec" "${CE_OPS:-0}" "${RK_OPS:-0}" "$( [ "${CE_OPS:-0}" -gt "${RK_OPS:-0}" ] && echo CesiumDB || echo RocksDB )"
    printf "%-20s %15s %15s %10s\n" "MB/s" "$CE_MB" "$RK_MB" "$( awk -v a="$CE_MB" -v b="$RK_MB" 'BEGIN {print (a>b) ? "CesiumDB" : "RocksDB"}' )"
    printf "%-20s %15s %15s %10s\n" "Time (s)" "$CE_TIME" "$RK_TIME" "$( awk -v a="$CE_TIME" -v b="$RK_TIME" 'BEGIN {print (a<b) ? "CesiumDB" : "RocksDB"}' )"
    printf "%-20s %15s %15s %10s\n" "P99.99 (us)" "$CE_P9999" "$RK_P9999" "$( awk -v a="$CE_P9999" -v b="$RK_P9999" 'BEGIN {print (a>0 && (b==0 || a<b)) ? "CesiumDB" : "RocksDB"}' )"
    if [ "$USE_EXISTING" -eq 1 ]; then
        printf "%-20s %15s %15s\n" "found" "$CE_FOUND" "$RK_FOUND"
    fi

    # Write-amplification rows: meaningful only for write workloads on a fresh
    # or overwritten keyspace.
    case "$BENCH_TYPE" in
        fillseq|fillrandom|overwrite)
            local USER_BYTES=$((CMP_NUM_KEYS * (KEY_SIZE + VALUE_SIZE)))
            local CE_WA RK_WA
            CE_WA=$(extract_wa "$cesium_log")
            RK_WA=$(rocks_wa "$rocks_log" "$USER_BYTES")
            printf "%-20s %15s %15s %10s\n" "write amp (x)" "${CE_WA:-?}" "${RK_WA:-?}" "$( awk -v a="${CE_WA:-0}" -v b="${RK_WA:-0}" 'BEGIN {print (a>0 && (b==0 || a<b)) ? "CesiumDB" : "RocksDB"}' )"
            ;;
    esac
    echo ""
    echo "(Same-window discipline: the two engines ran back-to-back; only"
    echo " comparisons within one invocation are valid — machine throughput"
    echo " drifts between sessions.)"
}

# ---------------------------------------------------------------------------
# `sweep` — every benchmark × every WAL tier (the old full_sweep.sh)
# ---------------------------------------------------------------------------

sweep_one() {
    local tier="$1"
    shift
    echo "===== tier=$tier bench=$1 =====" >> "$SUM"
    WAL_TIER="$tier" "$0" compare "$@" 2>&1 | grep -vE "^DIAG" | sed -n "/RESULTS COMPARISON/,\$p" >> "$SUM"
    cp /tmp/cesium_bench_*.log /tmp/rocksdb_bench_*.log "$LOG_DIR/$tier/" 2>/dev/null
}

sweep_main() {
    export DB_ROOT="${CMP_DB_ROOT}"
    : > "$SUM"
    mkdir -p "$LOG_DIR/process" "$LOG_DIR/group" "$LOG_DIR/perop"

    for bench_type in fillseq fillrandom overwrite readrandom seekrandom readwhilewriting; do
        sweep_one process "$bench_type"
    done

    sweep_one group fillrandom
    NUM_KEYS=50000 sweep_one perop fillrandom

    echo "SWEEP DONE" >> "$SUM"
    echo "SWEEP DONE — results in $SUM, logs in $LOG_DIR/"
}

# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

case "${1:-help}" in
    bench)   shift; bench_main "$@" ;;
    compare) shift; compare_main "$@" ;;
    sweep)   sweep_main ;;
    build)   ensure_bench_bin ;;
    help|--help|-h) usage ;;
    *) echo "Unknown subcommand: ${1:-<none>}" >&2; usage; exit 1 ;;
esac
