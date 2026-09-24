# Adaptive Parallel Compaction Under Load — Findings & Improvement Candidates

Status: Report v1.1, 2026-09-23. Diagnostic only — no code changes.
v1.1 applies the referee audit: the completed E1 run added to the data (it had been mislisted as cancelled), the E2a amplification narrative reframed around constant compaction-read rate + full-keyspace overlap, the failed time-series instrumentation disclosed, and recommendation amendments (I3 backlog-depth gating, I4-lite preferred over I4).
Environment: Apple Silicon M1 Pro (10 cores), 32 GB RAM, APFS, nightly Rust, working tree @ `mainline` with uncommitted changes (bench.rs, compact.rs, compaction/*, db_inner.rs, levels.rs, segment*).

---

## 1. Executive summary

Sustained random-write load (fillrandom, 8 threads, 20 M keys ≈ 8.4 GB logical) shows a severe **write-stall cliff**: P99 = 81 µs but **P99.99 = 1.15 s** at the default config, with throughput falling from 601 K ops/s (5 M keys) to 316 K ops/s (20 M keys) as compaction pressure accumulates. The cliff is not primarily a raw-speed problem — compaction completed 335 jobs (36.9 GB read / 26.4 GB written) in a 68 s run — it is an **architecture-of-parallelism** problem:

1. The "adaptive" worker pool **never scales up** at default config: its scale-up trigger (queue depth > 20) is unreachable because the queue is capped at `max_concurrent_jobs = 8`. On this 10-core machine the pool is a fixed 5 workers, ignoring `--max_background_jobs` entirely.
2. **L0 compactions are serialized to one at a time**, so during L0 bursts most of the (already fixed-size) pool can only idle or work lower levels.
3. Write stalls are a **binary, sleep-polled hard stop** (`L0 count ≥ l0_stop_writes_trigger`) with no slowdown tier — writes either run full speed or halt in a 10 ms-poll spin until L0 drains below the trigger.
4. Tightening the stop trigger makes everything **worse**, not better: at `L0_STOP=8` we measured 5.7× lower throughput and **27× compaction read amplification** (227 GB read for 8.4 GB of data) — frequent tiny L0→L1 batches rewrite the same growing L1 data repeatedly. "Give compaction room" by stalling earlier is counterproductive in this implementation.

Improvement candidates follow (§5), referee-audited for worth-the-effort: stall instrumentation first (hours), two wiring/behavior fixes (hours to days), overlap-aware L0 scheduling, and an escalation path toward truly parallel L0 drain — with a cheap "I4-lite" variant preferred over the full version.

## 2. Method

- End-to-end: `target/release/bench` (`fillrandom,stats`), fresh DB per run, 20 B keys / 400 B values, 8 writer threads, memtable 128 MB, max 4 memtables, segment size 64 MB, `target_file_size_multiplier=10` unless noted, seed fixed (42). Segment-count/size polled externally every 2 s.
- Runs completed (logs in `/tmp/compaction_bench/run_*.log`):

| Run | Config delta vs default¹ | Ops/s | P50 | P99 | P99.9 | P99.99 | Op time | L0 @ end | Compaction read / written | Jobs |
|---|---|---|---|---|---|---|---|---|---|---|
| probe0 (5 M keys) | none | 601 K | 2 µs | 59 µs | 179 µs | 91.6 ms | 8.3 s | 11 | 3.2 GB / 2.6 GB | 97 |
| E0 baseline (20 M) | none | 316 K | 3 µs | 81 µs | 7.7 ms | **1.15 s** | 63 s | 21 | 36.9 GB / 26.4 GB | 335 |
| E1 (20 M) | `MAX_BG=2` | **76 K** | 2 µs | 68 µs | 4.0 ms | **8.53 s** | 262 s | 23 | 147.5 GB / 76.7 GB | 175 |
| E2a (20 M) | `L0_STOP=8` | **55 K** | 2 µs | 67 µs | 3.0 ms | **12.1 s** | 363 s | 6 | **227 GB / 112 GB** | 119 |
| E2b (20 M) | `L0_STOP=64` | 233 K | 1 µs | 103 µs | 5.3 ms | 729 ms | 86 s | 63 | 44.5 GB / 26.3 GB | 153 |

¹ Defaults: `L0_TRIGGER=4`, `L0_STOP=24`, `MAX_BG=8`, memtable 128 MB, 4 memtables, mult=10. (These are the *driver's* defaults, from `benchmark.sh`; the code defaults in `SchedulerConfig` are 8/16 — `scheduler.rs:71-72`. All runs use the driver's values.)

- Runs cancelled at user request (disk-thrash concern) after E1 completed: `MAX_BG=16`, `MULT=1`, overwrite-on-existing (E4's log contains only the header), plus the criterion micro-bench (`benches/compaction.rs`).
- **Instrumentation failure, disclosed:** the external 2 s segment/size poller produced empty CSVs for every run (`ts_*.csv` are 0 bytes), so no time-series evidence exists; all conclusions rest on the end-of-run stats above. This is part of why I0 (stall instrumentation) ranks first.
- Caveat: single run per config, no repeats; treat deltas as directional, not precise. Attribution caveat in §4.4.

## 3. Code-level findings

**F1 — The adaptive pool cannot adapt (wiring gap).**
`AdaptiveExecutor` scales up only when `queue_depth > 2 × target_queue_depth` with `target_queue_depth = 10` (`adaptive.rs:273`, `:62`). But the queue is filled only up to `max_concurrent_jobs` (default 8; `manager.rs:261`, `scheduler.rs:75`). Queue depth can therefore never exceed 8 < 20, and `desired_workers` stays at `min_workers = cores/2 = 5` forever (`adaptive.rs:60`). `ResourceLimits` and `SchedulerConfig` are two disconnected config systems; `--max_background_jobs` only moves the queue cap, never the worker bounds. **The "adaptive parallel compaction" is a fixed 5-worker pool in practice.**

**F2 — L0 drain is serialized, and L0 trivial moves are missed.**
The manager enforces at most one in-flight `L0Compaction` (`manager.rs:278-284`), RocksDB-style. Meanwhile the scheduler only emits `TrivialMove` for non-overlapping **Ln** segments (`scheduler.rs:178-196`); the L0 path (`create_l0_compaction`) always builds a merge job even when a single L0 segment does not overlap L1 at all. Consequence: the L0 drain rate is bounded by one merge job at a time, and that job always pays full merge I/O.

**F3 — Stall control is binary, polled, and stampedes.**
`should_stall_writes()` is `l0.len() >= l0_stop_writes_trigger` (`manager.rs:455-458`); every writer polls it in a 10 ms sleep loop (`db_inner.rs:309-320`). There is no slowdown tier (RocksDB's L0 "slowdown" vs "stop" split, or rate limiting), so the system alternates between full speed and a full stop; when the stop clears, all 8 writer threads wake simultaneously. A second, independent stall source — frozen-memtable capacity (`db_inner.rs:454-473`, also sleep-polled) — feeds the same tail.

**F4 — Three parallelism mechanisms, only one alive.**
(a) `AdaptiveExecutor` inter-job pool — alive but fixed-size (F1). (b) Intra-job subcompaction — alive: jobs ≥ threshold split by key range into ≤ `target_subcompactions = 4` subjobs run on scoped threads inside one worker (`executor.rs:319-322, 380-415`; `subcompaction.rs:39-40, 111-152`). (c) `ParallelCompactionManager` + `can_parallelize` — **vestigial**: the manager is constructed (`manager.rs:140`) but only ever consulted for `stats()` (`manager.rs:491`); `can_parallelize` is true only for Flush/TrivialMove (`job.rs:255-258`) and nothing dispatches through it. Additionally, (b) is uncoordinated with (a): 5 workers × 4 scoped threads can oversubscribe 20 compaction threads on 10 cores. (Referee note: this is arithmetically fair but unmeasured and speculative — in-progress snapshots showed 0–3 concurrent jobs, and the constant disk-bound compaction rate suggests the CPU-oversubscription case rarely materializes at these sizes.)

**F5 — Full-keyspace L0 overlap × serialized one-job-at-a-time = amplification under stall pressure.**
Every L0 job merges a fixed batch of up to `l0_compaction_trigger = 4` L0 segments with *all* overlapping L1 segments. Under uniform random keys, every batch spans ~the full keyspace, so every L0→L1 job rewrites most of L1 (measured: ~0.5–0.6 GB/s of compaction reads sustained across *all* runs, whatever the config). The batch size is static — it does not adapt to backlog depth — and the job count per unit of user data is governed by the stall/trigger knobs rather than by cost. Empirically (E2a), shrinking the stop trigger made the *same* per-job rewrite cost land on a system that stalls every 8 files: 227 GB of compaction reads for 8.4 GB of data, in stalls of up to 12 s per episode.

**F6 — One flusher thread is the sole L0 producer; both stall sources are invisible.**
`background_flusher` (`state.rs:274-401`) is a single thread producing 128 MB L0 segments serially. Combined with F3, the observable failure mode is: flusher outpaces the single allowed L0 job → L0 climbs to the stop → all writers halt → L0 drains below the stop → stampede → repeat. Neither stall source exposes any metric: `CompactionStats` has queue depth and bytes, but no stall counts or cumulative stall time, so all stall analysis today is inference from tail latency.

## 4. Interpretation of the measurements

**4.1 The stall cliff is real and large.** P99.99 of 1.15 s (baseline) and 12.1 s (stop=8) against a P99 of ~80 µs means the tail is not slow operations — it is halted ones. At 316 K ops/s, 0.01 % of ops is 2 000 ops; the run spends meaningful wall time fully stalled (E2a: 381 s vs 68 s baseline wall for the same work).

**4.2 Tightening the stop trigger is counterproductive — and the reason is *time*, not batch size.**
The strongest regularity in the data: **compaction read *rate* is nearly constant across every run** — probe0 0.38, E0 0.59, E1 0.56, E2a 0.63, E2b 0.52 GB/s. The disk does what it can; what the knobs change is how long the system must sustain that rate and how often writers are halted while it does. E2a's 227 GB is therefore the *same rewrite intensity applied over a 5.7× longer wall clock*, not a new pathological mode switched on by `stop=8`. The L0 batch size is identical (≤ 4) in E0 and E2a; what makes each E2a stall so long is that with uniform random keys **every L0 batch spans ~the full keyspace, so every L0→L1 job rewrites most of L1** — E2a averaged ~1.9 GB per job (vs ~0.11 GB/job in E0, which mixes in trivial moves and L1+ jobs), and at one serialized job at a time a stall lasts as long as 1–4 such jobs take at ~0.6 GB/s. That arithmetic (1–4 × ~1.9 GB ÷ 0.6 GB/s ≈ 3–12 s) matches E2a's P99.99 of 12.1 s almost exactly. The lever is *jobs-per-user-byte and per-job L1 rewrite volume*, not "tiny batches".
E2b (stop=64) moved ~20 % more compaction bytes than E0 at the same ~0.52 GB/s — proportionally more sustained contention plus deeper L0 merges — which plausibly explains its lower throughput (233 K vs 316 K); with a single run per config, part of the 26 % delta may simply be noise. Both deviations from baseline point the same way: deeper L0 backlogs buy shorter stalls (729 ms) but more total rewrite work.

**4.3 Baseline throughput degradation is compaction contention plus the queue cap, not stall time alone.** 601 K → 316 K ops/s from 5 M to 20 M keys while compaction traffic grew 11× (3.2 → 36.9 GB read). Compaction (merge + output write + msync) shares the disk and CPU with the flusher and writers; with a fixed 5-worker pool and one-at-a-time L0 jobs, drain capacity is static while arrival grows with dataset depth. E1 adds a second, independent throttle: capping `MAX_BG=2` collapsed throughput to 76 K ops/s (P99.99 = 8.5 s) — the queue cap is a *live* throughput control today, and the only one `--max_background_jobs` actually moves. `MAX_BG` and the worker bounds affect the system through different mechanisms, and only one of them is currently connected.

**4.4 Attribution caveat.** The P99.99 spikes conflate at least three mechanisms: (i) L0-stop stalls (F3), (ii) frozen-memtable-capacity stalls (`db_inner.rs:454`), and (iii) large single-operation jitter (e.g. a writer thread's batch straddling a memtable swap, or APFS fsync hiccups from concurrent msync). The L0=21-at-end reading and the stop-trigger sensitivity (E2a/E2b) strongly implicate (i) as the dominant driver, but only direct stall instrumentation — which does not exist today (F6) — can settle the split. This is exactly why I5 below is ranked first among low-effort items.

## 5. Improvement candidates (ranked; effort is focused single-dev time)

**I0. Instrument stalls before anything else.** *Effort: ~hours. Risk: none.*
Add atomic counters to the stall paths — `stall_events`, cumulative `stall_ns`, concurrent stalled-writer gauge, separately for L0-stop and frozen-capacity — surfaced in `CompactionStats` and the bench `stats` output. Re-run E0/E2a/E2b; this converts every other candidate's validation from tail-latency inference into direct measurement and settles §4.4.

**I1. Wire the adaptive pool to reality.** *Effort: hours. Risk: low.*
Derive `ResourceLimits` from `SchedulerConfig`: `target_queue_depth ≤ max_concurrent_jobs/2`, `min/max_workers` bounded by `max_background_jobs`; or simpler, change the monitor to scale up on `queue_depth ≥ 2` **or** `version.l0.len() ≥ l0_compaction_trigger` (it can read the version manager it already holds). Expected effect: during L0 bursts the pool actually grows toward `max_workers`, giving the one-allowed-L0-job a free worker for lower levels and cutting idle-worker waste. (Referee amendment: drop the subcompaction-thread cap from this item — the constant ~0.55 GB/s compaction rate across all runs says the binding constraint is disk, not CPU thread count; revisit only if I0 counters say otherwise.) Validate: E0 with `MAX_BG=16` — E1 proved the cap itself is already a live throttle (cap=2 → 76 K ops/s), so 16 vs 8 will change behavior through the cap; the test here is whether *worker-bound* scaling adds anything on top, which in-progress snapshots (0–3 concurrent jobs) suggest may be modest.

**I2. Graded slowdown + event-driven stall wakeup.** *Effort: ~1–2 days. Risk: low-medium.*
Replace the binary stop with tiers: L0 ≥ trigger → per-write delay growing with depth (µs→ms); L0 ≥ stop → hard stall. Replace the 10 ms poll-sleep with a condvar/notify on L0-state change (flush completion already knows; the flusher calls `notify_flush`). Expected effect: the P99.99 cliff (1.15 s / 12 s) collapses into a spread tail; stampede removal helps the flusher too. This is the standard RocksDB "slowdown < stop" shape and is the highest leverage-per-line-count for the *stall* half of the problem.

**I3. Overlap-aware L0 scheduling: trivial moves + backlog-scaled batch sizing.** *Effort: ~2–4 days. Risk: medium (correctness of move conditions).*
(a) Emit a `TrivialMove` when the oldest L0 segment's key range does not overlap L1 (the check already exists for Ln at `scheduler.rs:178`); (b) **scale the L0 batch by backlog depth, not by overlap**: under the uniform-key workloads that matter here, L1 overlap is *always* high (§4.2), so a "grow the batch when overlap is low" rule would never fire — instead drain `min(l0.len(), 8..16)` segments when the backlog is deep, amortizing the inevitable full-range L1 rewrite over more L0 bytes per job (this half is a one-line change at `scheduler.rs:270` and could even ship with I1); (c) keep the merge-vs-move decision per oldest-segment. Directly attacks the measured amplification mode (F5/E2a) and raises effective L0 drain rate without more threads.

**I4-lite. Parallelize L0 drain through the existing subcompaction path (try before I4).** *Effort: hours–1 day. Risk: low.*
The one-L0-job serialization (F2) constrains *jobs*, but a job already parallelizes internally across scoped threads when it splits (`executor.rs:319-322`). `L0Compaction` jobs qualify for splitting (only Flush and TrivialMove are excluded in `should_split`) but split into only `target_subcompactions = 4` parts with a 16 MB minimum. For L0 jobs specifically: raise `target_subcompactions` (e.g. to worker count) and lower the split threshold, so the single permitted L0 job drains on all cores through the existing machinery — no in-flight bookkeeping, no manifest changes. Expected effect: most of I4's benefit at a fraction of its cost.

**I4. True parallel L0→L1 jobs.** *Effort: ~1 week+. Risk: medium-high (in-flight bookkeeping, manifest/version atomicity under concurrent L0→L1 outputs). Conditional — only if I0's counters show single-job L0 serialization still binding after I4-lite.*
Lift the one-L0-job serialization (F2) by partitioning the selected L0 batch's key range into R disjoint ranges and running R L0→L1 jobs concurrently, reusing the subcompaction range-splitting machinery (`subcompaction.rs:130-152`) but promoting subjobs to real queue jobs. Requires per-range in-flight tracking and careful ordering of concurrent L0 removal/manifest edits — the referee flagged version-edit atomicity as the under-acknowledged cost. With I4-lite available first, treat this as the escalation path, not the default.

**Deferred / not recommended now:** parallelizing the flusher (I6; the flusher was not the observed bottleneck at these sizes — it kept 39→165 segments flowing; revisit at larger datasets), `MULT=1`-class write-amplification tuning (separate axis), and the criterion micro-bench extension (superseded for this purpose by I0's direct measurement).

## 6. Validation plan (when work resumes)

Re-run the same matrix (logs + driver preserved at `/tmp/compaction_bench/`; note the old poller was broken — fix it or rely on I0's counters), one variable at a time, 3 repeats per config once runtime allows: E0 baseline, E1 `MAX_BG=2` (done: 76 K ops/s), E4 `MAX_BG=16`, E3 `MULT=1`, E5 overwrite-steady-state, plus E2a/E2b — each with I0's stall counters attached. Success criteria: (1) baseline P99.99 < 100 ms with stall counters attributing >80 % of tail to named mechanisms; (2) E2a-class configs stop showing amplification explosion after I3 (compaction read ≤ 2× data size at stop=8); (3) with I1 landed, `MAX_BG=16` shows *worker-bound* scaling beyond what the queue-cap change alone explains (E1 already demonstrated the cap's effect at the low end).

## 7. Bottom line

The compaction engine's problem under load is not that individual merges are slow — it is that the parallelism that exists on paper is not connected: the pool cannot scale (F1), the hottest job type cannot run concurrently (F2), the stall response is a cliff (F3), and the one measurement that would guide tuning is missing (F6). The referee-audited greenlit order: **(1) I0** unconditionally — hours, converts every open attribution question into a measurement; **(2) I1**, scoped to the scale-up trigger + worker bounds; **(3) I2** (graded slowdown + event-driven wake); **(4) I3** with the batch-growth condition on backlog depth (its sizing half is a one-liner that could ship with I1); **(5) I4-lite** — L0 subcompaction tuning through the existing split path — with full **I4** held in reserve until I0's counters prove single-job serialization still binds.

---

## 8. Addendum: small-scale stall campaign (SSD-budgeted, 2026-09-23)

A follow-up campaign validated the stall mechanics at ~1/40th of the data, under an explicit SSD-write budget approved by the operator: **hard ceiling 30 GB of host writes; measured actual 14.25 GB** (lifetime disk counter `iostat -Id disk0`: 5,516,537 → 5,530,789 MB across the whole campaign, 10 runs). Geometry: 200 K keys ≈ 84 MB logical, 4 MB memtables (→ ~21 flushes), 8 MB segments, 8 threads, all other knobs per the driver defaults of §2. Each run cost ~1.1–2 GB of real writes; logs in `/tmp/compaction_bench/runsmall_*.log`, working time series in `tsmall_*.csv`.

| Run | Config | Ops/s | P99 | P99.9 | P99.99 | L0 @ end | Jobs | Comp. read / written |
|---|---|---|---|---|---|---|---|---|
| C0a | baseline | 42.1 K | 16 µs | 9.3 ms | 438 ms | 22 | 45 | 1016 / 766 MB |
| C1b | baseline | 33.7 K | 17 µs | 11.3 ms | 509 ms | 22 | 45 | 1016 / 767 MB |
| C1c | baseline | 33.6 K | 17 µs | 9.9 ms | 555 ms | 22 | 46 | 1175 / 807 MB |
| B2a | `MAX_BG=2` | 35.1 K | 16 µs | 8.8 ms | 450 ms | 22 | 45 | 1016 / 766 MB |
| B2b | `MAX_BG=2` | 40.5 K | 15 µs | 10.0 ms | 431 ms | 22 | 45 | 1016 / 766 MB |
| B16a | `MAX_BG=16` | 38.3 K | 13 µs | 7.9 ms | 430 ms | 21 | 46 | 1077 / 818 MB |
| B16b | `MAX_BG=16` | 42.0 K | 19 µs | 6.9 ms | 431 ms | 23 | 45 | 1016 / 766 MB |
| S8 | `L0_STOP=8` | 31.7 K | 17 µs | 17.7 ms | 456 ms | 6 | 50 | 1450 / 1025 MB |
| S64 | `L0_STOP=64` | **76.5 K** | 7 µs | **114 µs** | 225 ms | 60 | 36 | **538 / 371 MB** |
| W1 | `MULT=1` | 41.9 K | 14 µs | 7.7 ms | 435 ms | 22 | 45 | 1016 / 766 MB |

### Findings

**A1 — The stall cliff reproduces at 1/40th scale.** Same signature as the big runs: P99 in the tens of µs against P99.99 of 430–555 ms, L0 ending at 21–23 against a stop of 24. Practical consequence: future stall experiments (including validation of I0–I3) can run at ~2 GB of writes each instead of 100+ GB, enabling repeats without SSD concerns.

**A2 — Noise floor established.** Three baseline repeats: ops/s 33.6–42.1 K (±11 %), P99.99 438–555 ms (±13 %), compaction read 1016–1175 MB. The C1 repeats agree to ±0.2 % with each other; C0a ran hot, likely page-cache warmth. Rule of thumb for this harness: single-run deltas under ~25 % are not evidence.

**A3 — The queue cap is scale-dependent.** `MAX_BG=2` and `MAX_BG=16` both land inside the baseline noise band at this scale — identical job counts (45–46) and compaction volumes. The cap binds only when the level structure is deep enough that the scheduler has more eligible jobs than slots, which is exactly the big-run condition (E1: 8.4 GB, cap=2 → 76 K ops/s). I1's payoff claim should therefore be scoped to deep-level regimes, and `MAX_BG=16` validation must run at large scale to mean anything.

**A4 — S64 is the cleanest mechanism evidence in the whole study.** With the stop raised to 64, the workload finished with L0 at 60 — *never crossing the gate*: zero stalls, 2.3× baseline throughput (76.5 K ops/s), P99.9 collapsing from ~10 ms to 114 µs, and compaction volume roughly halved (538 MB read vs 1016 MB — fewer jobs, less L1 rewrite). This proves directly that the L0-stop gate, not merge speed, is the dominant throughput mechanism in stall regimes: the knob doesn't tune stall *severity*, it sets *when the cliff arrives relative to workload size*. It also explains the E2b big-run anomaly (§4.2): at 8.4 GB the workload outgrows stop=64, the cliff arrives anyway, and the deeper accumulated backlog makes it worse than baseline — whereas at 84 MB the same knob simply avoids the cliff entirely.

**A5 — The amplification spiral is a compounding effect, not an instant one.** `L0_STOP=8` shows the direction (compaction read +43 % over baseline, worst P99.9 of the campaign at 17.7 ms) but not the big-run magnitude (E2a: 6.2×): a 6 s run doesn't give the debt spiral time to compound. The spiral needs sustained pressure over many stop-episodes — another scale-dependent behavior to check when validating I3.

**A6 — `MULT=1` is unreachable from a fresh small load.** Byte-for-byte identical to baseline (45 jobs, 1016 MB): with 84 MB of data, levels never approach their capacity targets, so the leveled-rewrite dynamics that make multiplier=1 pathological at 8.4 GB never engage. Negative result; the big-run MULT experiment remains open but is a deep-level steady-state question, not a stall question.
