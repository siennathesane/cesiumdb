#!/usr/bin/env bash
# Full same-window sweep: every benchmark × every WAL tier, cesium vs rocks,
# back-to-back per comparison (only same-window numbers are valid — the
# machine drifts between sessions).
#
# Results land in sweep_results.txt + sweep_logs/ inside the repo; benchmark
# databases go to $DB_ROOT (real disk — never a tmpfs-backed /tmp, see
# compare_bench.sh's DB_ROOT note).
set -uo pipefail
cd "$(dirname "$0")"
export DB_ROOT="${DB_ROOT:-$HOME/bench_data}"
SUM=sweep_results.txt
: > "$SUM"
mkdir -p sweep_logs/process sweep_logs/group sweep_logs/perop
run() {
  local tier="$1"; shift
  echo "===== tier=$tier bench=$1 =====" >> "$SUM"
  ./compare_bench.sh "$@" 2>&1 | grep -vE "^DIAG" | sed -n "/RESULTS COMPARISON/,\$p" >> "$SUM"
  cp /tmp/cesium_bench_*.log /tmp/rocksdb_bench_*.log sweep_logs/$tier/ 2>/dev/null
}
run process fillseq
run process fillrandom
run process overwrite
run process readrandom
run process seekrandom
run process readwhilewriting
echo "===== tier=group bench=fillrandom =====" >> "$SUM"
WAL_TIER=group ./compare_bench.sh fillrandom 2>&1 | grep -vE "^DIAG" | sed -n "/RESULTS COMPARISON/,\$p" >> "$SUM"
cp /tmp/cesium_bench_*.log /tmp/rocksdb_bench_*.log sweep_logs/group/ 2>/dev/null
echo "===== tier=perop bench=fillrandom =====" >> "$SUM"
WAL_TIER=perop NUM_KEYS=50000 ./compare_bench.sh fillrandom 2>&1 | grep -vE "^DIAG" | sed -n "/RESULTS COMPARISON/,\$p" >> "$SUM"
cp /tmp/cesium_bench_*.log /tmp/rocksdb_bench_*.log sweep_logs/perop/ 2>/dev/null
echo "SWEEP DONE" >> "$SUM"
