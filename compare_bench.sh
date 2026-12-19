#!/usr/bin/env bash
# Comparative benchmark: CesiumDB vs RocksDB
#
# Workload parity with RocksDB db_bench: same benchmark names, same key/value
# sizing, same level-shape knobs, no compression on either side, mmap reads on
# both sides, and WAL durability matched (cesium --wal_mode=group ⇔ rocks WAL
# enabled with --sync=0 — both buffer WAL writes and fsync via background
# group commit rather than per-op).
#
# Usage: ./compare_bench.sh [fillseq|fillrandom|overwrite|readrandom|readwhilewriting|seekrandom]
#
# Read benchmarks (readrandom/seekrandom/readwhilewriting) run against an
# existing database: the script fills both engines first when the DBs are
# absent, then reads with --use_existing_db=1. Never read a DB that a prior
# command may have wiped — db_bench does not auto-fill before reading, and a
# read against an empty DB silently reports miss-speed as throughput.

set -euo pipefail

BENCH_TYPE="${1:-fillrandom}"

# DB root overridable so hosts with a small tmpfs-backed /tmp (dev VMs) can
# point the databases at real disk: DB_ROOT=~/bench_data ./compare_bench.sh
DB_ROOT="${DB_ROOT:-/tmp}"
DB_DIR_CESIUM="$DB_ROOT/cesiumdb_cmp"
DB_DIR_ROCKS="$DB_ROOT/rocksdb_cmp"

# ---------------------------------------------------------------------------
# Workload (identical for both engines)
# ---------------------------------------------------------------------------
NUM_KEYS="${NUM_KEYS:-11504376}"  # ~5 GiB default; override for smaller runs
KEY_SIZE=20
VALUE_SIZE=400
THREADS=8
SEED=1779858607

# Memtable settings — larger buffers amortise flush overhead
MEMTABLE_SIZE=134217728  # 128 MiB
MAX_MEMTABLES=4

# Level targeting — exponential growth (multiplier=10) is standard for
# leveled compaction.  Without this every level is the same size and data
# gets rewritten endlessly.
TARGET_SEGMENT_SIZE=67108864   # 64 MiB base file size
TARGET_FILE_SIZE_MULTIPLIER=10 # L2=640M, L3=6.4G, etc.

# L0 tuning — trigger compaction a bit earlier so we don't build a
# massive L0 backlog, but allow a generous stop limit to avoid stalls.
L0_TRIGGER=4
L0_STOP=24

MAX_BACKGROUND_JOBS="${MAX_BACKGROUND_JOBS:-8}"

# ---------------------------------------------------------------------------
# WAL durability tier — the contract under test for this comparison. Both
# engines are pinned to the SAME tier so every run answers exactly one
# question:
#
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
# ---------------------------------------------------------------------------
WAL_TIER="${WAL_TIER:-process}"
case "$WAL_TIER" in
    process) CESIUM_WAL_MODE=off;       ROCKS_SYNC=0; ROCKS_DISABLE_WAL=0
             TIER_CONTRACT="ack = survives process crash (no engine-driven fsync)" ;;
    perop)   CESIUM_WAL_MODE=percommit; ROCKS_SYNC=1; ROCKS_DISABLE_WAL=0
             TIER_CONTRACT="ack = survived power loss, per operation" ;;
    group)   CESIUM_WAL_MODE=group;     ROCKS_SYNC=0; ROCKS_DISABLE_WAL=0
             TIER_CONTRACT="ack = durable within ~20ms fsync window (rocks row = weaker process tier)" ;;
    none)    CESIUM_WAL_MODE=none;      ROCKS_SYNC=0; ROCKS_DISABLE_WAL=1
             TIER_CONTRACT="no WAL (data lost on any crash)" ;;
    *) echo "Unknown WAL_TIER: $WAL_TIER (process|perop|group|none)"; exit 1 ;;
esac

# Binaries
CESIUM_BENCH="./target/release/bench"
ROCKS_BENCH="../rocksdb/build/db_bench"

# Read workloads run against an existing DB (db_bench does not auto-fill);
# overwrite also targets the existing DB (db_bench sets fresh_db=false for
# it — it rewrites whatever the previous fill left, on both engines)
case "$BENCH_TYPE" in
    readrandom|seekrandom|readwhilewriting|overwrite) USE_EXISTING=1 ;;
    *) USE_EXISTING=0 ;;
esac

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

function check_binaries() {
    if [ ! -x "$CESIUM_BENCH" ]; then
        echo "CesiumDB bench not found. Building..."
        cargo build --release -p xtask --bin bench
    fi

    if [ ! -x "$ROCKS_BENCH" ]; then
        echo "RocksDB db_bench not found at $ROCKS_BENCH"
        echo "Build it first: cd ../rocksdb && cmake --build build --target db_bench"
        exit 1
    fi
}

function run_cesium() {
    local bench="$1"
    local existing="${2:-0}"

    # waitforcompaction quiesces the engine before the stats dump so the
    # cumulative I/O counters (flush + compaction + WAL) cover the whole
    # workload — write amplification is a settled-run quantity.
    $CESIUM_BENCH \
        --benchmarks="${bench},waitforcompaction,stats" \
        --db="$DB_DIR_CESIUM" \
        --num="$NUM_KEYS" \
        --key_size="$KEY_SIZE" \
        --value_size="$VALUE_SIZE" \
        --threads="$THREADS" \
        --seed="$SEED" \
        --use_existing_db="$existing" \
        --wal_mode="$CESIUM_WAL_MODE" \
        --memtable_size="$MEMTABLE_SIZE" \
        --max_memtables="$MAX_MEMTABLES" \
        --target_segment_size="$TARGET_SEGMENT_SIZE" \
        --l0_trigger="$L0_TRIGGER" \
        --l0_stop="$L0_STOP" \
        --max_background_jobs="$MAX_BACKGROUND_JOBS" \
        2>&1 | tee /tmp/cesium_bench_${bench}.log
}

function run_rocksdb() {
    local bench="$1"
    local existing="${2:-0}"

    # db_bench --num is the TOTAL keyspace and TOTAL op count (rand % num,
    # ops split across threads) — same semantics as cesium's bench. Never
    # divide by thread count here; that shrinks rocks' keyspace by THREADS×.
    local rocks_num="$NUM_KEYS"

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
    # thread. --writes=num/threads makes rocks' total write ops = NUM_KEYS,
    # matching cesium's bench (num ops split across threads). Reads already
    # split num/threads per thread on both engines.
    local writes_flag=""
    case "$bench" in
        fillseq|fillrandom|overwrite) writes_flag="--writes=$((NUM_KEYS / THREADS))" ;;
    esac

    $ROCKS_BENCH \
        --benchmarks="$bench,waitforcompaction" \
        --db="$DB_DIR_ROCKS" \
        --num="$rocks_num" \
        --key_size="$KEY_SIZE" \
        --value_size="$VALUE_SIZE" \
        --value_size_distribution_type=fixed \
        --threads="$THREADS" \
        --seed="$SEED" \
        --sync="$ROCKS_SYNC" \
        --histogram=1 \
        --mmap_read=1 \
        --statistics=1 \
        --use_existing_db="$existing" \
        --write_buffer_size="$MEMTABLE_SIZE" \
        --max_write_buffer_number="$MAX_MEMTABLES" \
        --target_file_size_base="$TARGET_SEGMENT_SIZE" \
        --max_bytes_for_level_base=671088640 \
        --max_bytes_for_level_multiplier=10 \
        --level_compaction_dynamic_level_bytes=true \
        --level0_file_num_compaction_trigger="$L0_TRIGGER" \
        --level0_stop_writes_trigger="$L0_STOP" \
        --max_background_jobs="$MAX_BACKGROUND_JOBS" \
        --compression_type=none \
        $wal_flag \
        $duration_flag \
        $writes_flag \
        $existing_flag \
        2>&1 | tee /tmp/rocksdb_bench_${bench}.log
}

function fill_both() {
    echo ">>> Filling CesiumDB (read workload needs a populated DB)..."
    run_cesium fillrandom 0
    echo ""
    echo ">>> Filling RocksDB..."
    run_rocksdb fillrandom 0
    echo ""
}

function extract_metric() {
    local log="$1"
    local label="$2"
    grep "$label" "$log" 2>/dev/null | head -1 | awk '{for(i=1;i<=NF;i++) if($i=="ops/sec" || $i=="reads/sec") print $(i-1)}' || true
}

function extract_mbs() {
    local log="$1"
    local label="$2"
    grep "$label" "$log" 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+ MB/s' | grep -oE '[0-9]+\.[0-9]+' || echo "0"
}

function extract_time() {
    local log="$1"
    local label="$2"
    grep "$label" "$log" 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+ seconds' | grep -oE '[0-9]+\.[0-9]+' || echo "0"
}

function extract_p9999() {
    local log="$1"
    local label="$2"
    # Cesium prints "P99.99: 41.0 us" on its own line; rocks prints
    # "Percentiles: P50: .. P99.99: 4683.75" (microseconds, no unit).
    local cesium=$(grep -A1 "$label" "$log" 2>/dev/null | grep -oE 'P99\.99: [0-9]+\.[0-9]+ us' | head -1 | awk '{print $2}')
    if [ -n "$cesium" ]; then
        echo "$cesium"
    else
        grep -oE 'P99\.99: [0-9]+\.[0-9]+' "$log" 2>/dev/null | head -1 | awk '{print $2}' || echo "0"
    fi
}

function extract_found() {
    local log="$1"
    local label="$2"
    grep "$label" "$log" 2>/dev/null | head -1 | grep -oE '\([0-9]+ of [0-9]+ found\)' | grep -oE '[0-9]+' | head -1 || echo "?"
}

# Write amplification: total storage bytes written (WAL + flush + compaction)
# per byte of user data. Both engines report after waitforcompaction, so the
# counters cover the settled run. RocksDB prints its statistics tickers at
# exit; CesiumDB prints a write_amp block from its io_stats snapshot.
function extract_wa() {
    local log="$1"
    grep "^write_amp:" "$log" 2>/dev/null | head -1 | awk '{print $2}' || true
}

function rocks_ticker() {
    local log="$1"
    local ticker="$2"
    grep -oE "$ticker COUNT : [0-9]+" "$log" 2>/dev/null | head -1 | grep -oE '[0-9]+$' || echo "0"
}

function rocks_wa() {
    local log="$1"
    local user_bytes="$2"
    local wal flush compact
    wal=$(rocks_ticker "$log" "rocksdb.wal.bytes")
    flush=$(rocks_ticker "$log" "rocksdb.flush.write.bytes")
    compact=$(rocks_ticker "$log" "rocksdb.compact.write.bytes")
    awk -v w="$wal" -v f="$flush" -v c="$compact" -v u="$user_bytes" \
        'BEGIN { if (u > 0) printf "%.3f", (w + f + c) / u; else print "0" }'
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

check_binaries

echo "========================================"
echo "Benchmark: $BENCH_TYPE   |   WAL tier: $WAL_TIER"
echo "Contract: $TIER_CONTRACT"
echo "Keys: $NUM_KEYS total  |  Key size: $KEY_SIZE  |  Value size: $VALUE_SIZE"
echo "Threads: $THREADS  |  Seed: $SEED"
echo "Memtable: $MEMTABLE_SIZE  |  Max memtables: $MAX_MEMTABLES"
echo "Target segment: $TARGET_SEGMENT_SIZE  |  Multiplier: $TARGET_FILE_SIZE_MULTIPLIER"
echo "L0 trigger: $L0_TRIGGER  |  L0 stop: $L0_STOP"
echo "WAL: cesium=$CESIUM_WAL_MODE  |  rocks=enabled, sync=$ROCKS_SYNC, disable_wal=$ROCKS_DISABLE_WAL"
echo "========================================"
echo ""

if [ "$USE_EXISTING" -eq 1 ]; then
    # Read workload: both engines need a populated DB. Fill when absent;
    # never wipe here — the fill data IS the read workload.
    if [ ! -d "$DB_DIR_CESIUM" ] || [ -z "$(ls -A "$DB_DIR_CESIUM" 2>/dev/null)" ]; then
        fill_both
    else
        echo ">>> Using existing filled DBs in $DB_DIR_CESIUM and $DB_DIR_ROCKS"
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
CE_OPS=$(extract_metric /tmp/cesium_bench_${BENCH_TYPE}.log "$BENCH_TYPE")
CE_MB=$(extract_mbs /tmp/cesium_bench_${BENCH_TYPE}.log "$BENCH_TYPE")
CE_TIME=$(extract_time /tmp/cesium_bench_${BENCH_TYPE}.log "$BENCH_TYPE")
CE_P9999=$(extract_p9999 /tmp/cesium_bench_${BENCH_TYPE}.log "$BENCH_TYPE")
CE_FOUND=$(extract_found /tmp/cesium_bench_${BENCH_TYPE}.log "$BENCH_TYPE")

RK_OPS=$(extract_metric /tmp/rocksdb_bench_${BENCH_TYPE}.log "$BENCH_TYPE")
RK_MB=$(extract_mbs /tmp/rocksdb_bench_${BENCH_TYPE}.log "$BENCH_TYPE")
RK_TIME=$(extract_time /tmp/rocksdb_bench_${BENCH_TYPE}.log "$BENCH_TYPE")
RK_P9999=$(extract_p9999 /tmp/rocksdb_bench_${BENCH_TYPE}.log "$BENCH_TYPE")
RK_FOUND=$(extract_found /tmp/rocksdb_bench_${BENCH_TYPE}.log "$BENCH_TYPE")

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
        USER_BYTES=$((NUM_KEYS * (KEY_SIZE + VALUE_SIZE)))
        CE_WA=$(extract_wa /tmp/cesium_bench_${BENCH_TYPE}.log)
        RK_WA=$(rocks_wa /tmp/rocksdb_bench_${BENCH_TYPE}.log "$USER_BYTES")
        printf "%-20s %15s %15s %10s\n" "write amp (x)" "${CE_WA:-?}" "${RK_WA:-?}" "$( awk -v a="${CE_WA:-0}" -v b="${RK_WA:-0}" 'BEGIN {print (a>0 && (b==0 || a<b)) ? "CesiumDB" : "RocksDB"}' )"
        ;;
esac
echo ""
echo "(Same-window discipline: the two engines ran back-to-back; only"
echo " comparisons within one invocation are valid — machine throughput"
echo " drifts between sessions.)"
