# Unifying Adaptive Parallel Compaction — Design

Status: Draft v3.1 (design only; no code written). 2026-09-23.
v2 applied round-1 review: partition-hull rule, gated orphan sweep with quarantine,
manifest fsync + append-error abort at commit, single-acquisition critical section,
demand-side arrival sensing, commit-protocol audit findings. v3 applied round-2
review: half-open `[start, end)` cut convention with real-reader cut-key tests,
replay-quality API (`Clean | Truncated | SkippedApplies | Err`) as the sweep gate's
prerequisite, session state machine (`Running → Committing | Aborting`, CAS
single-flight abort), quarantine glob/exclusion + engine-owned grace deletion,
tiered-L1 precondition, demand demoted to telemetry, M0 scope names the flusher's
manifest path explicitly. v3.1 applies round-3 review (verdict: ROCK SOLID):
sweep glob covers `L*/segments/` too, `Ok(None)` gates the sweep off, the
loss-mechanism rationale is corrected with the `KeyRange::overlaps` oracle rule,
and the replay API's blast radius is stated as compile-forced at its single
production caller.
**Final status: expert-reviewed to ROCK SOLID (round 3); residuals R1–R4 applied. Ready to implement per §9.**
Scope: replace the three disconnected compaction-parallelism mechanisms with a single,
self-tuning strategy; delete the dead and vestigial machinery; keep the write path,
memtables, and flusher untouched. Companion to `docs/COMPACTION_REPORT.md` (findings
F1–F6, referee-audited; small-scale harness in §8 of that report).

---

## 1. What exists today (and why it fails)

| Mechanism | Where | Status | Failure mode (report ref) |
|---|---|---|---|
| `AdaptiveExecutor` worker pool + monitor | `adaptive.rs` (507 lines) | Alive but inert | Scale-up needs queue depth > 20; queue capped at 8 ⇒ pool is a fixed `cores/2` workers; `ResourceLimits` disconnected from `SchedulerConfig` (F1) |
| Intra-job subcompaction | `executor.rs:319-322`, `subcompaction.rs` | Alive | Parallelism invisible to the pool: scoped threads fan out inside one worker; byte-level split boundaries ignore L1 segment structure (F4) |
| `ParallelCompactionManager` + `can_parallelize` | `parallel.rs` (395 lines), `job.rs` | **Vestigial** | Constructed, consulted only for `stats()` (`manager.rs:491`); never executes anything; `can_parallelize` is set for TrivialMove/Flush but its only consumer (`parallel.rs`) is itself dead |
| Binary L0-stop gate + 10 ms poll | `manager.rs:455`, `db_inner.rs:309` | Alive | Bistable full-speed/full-halt; dominant throughput mechanism (report §8-A4: 2.3× when never crossed); no graded tier (F3) |
| Fixed-size L0 batches | `scheduler.rs:270` | Alive | Batch depth ignores backlog depth and per-job cost; every L0→L1 merge rewrites ~all of L1 under uniform keys (F5) |
| Dead surfaces | `CompactionJobType::Flush` scheduling arm, `WorkloadStats` classifier, `score_threshold` | Dead | Scheduler never emits Flush jobs; `analyze()` chain is display-only (callgraph-verified); no external callers of the workload recorders (tests only) |

Every failed expectation above is "mechanism disconnected from its name": nothing
adaptive adapts, nothing parallel runs concurrently where it matters, and nothing
measures the one quantity (stall pressure) the system exists to control.

## 2. Design principles

- **P1 — One pool, one queue, one controller.** All compaction work flows through a
  single worker pool and a single priority queue. There is exactly one place that
  decides how many workers exist, how deep L0 batches are, and how hard writes are
  slowed. Subcompaction "slices" become first-class queue units so pool width bounds
  total thread fan-out by construction.
- **P2 — Measure, don't configure.** The controller runs on measured signals.
  Every magic constant in today's three mechanisms is either *measured*, *derived
  from machine constants*, or *deleted*. Users get one safety rail with unchanged
  meaning, not a tuning surface (§6).
- **P3 — Intra-generation parallelism, inter-generation serialization.** The one
  load-bearing invariant — at most one in-flight L0→L1 generation — is preserved.
  Parallelism happens *inside* an L0 generation (disjoint key-range slices that
  commit atomically together) and across disjoint Ln jobs. No new manifest edit
  types; replay grammar unchanged.
- **P4 — No data loss by construction, not by review.** Every parallelism extension
  must preserve INV1–INV7 (§7). Two of this design's own ideas needed hardening
  before they satisfied P4 — the partition hull rule (§3.1) and the orphan sweep's
  clean-replay gate (§3.6) — and both are stated with their proofs, not assumed.

## 3. Target architecture

```
                       ┌──────────────────────────────────────────────┐
   flusher (unchanged) │        CompactionEngine (new, ~400 lines)    │
   notify event ─────▶ │                                              │
                       │  ┌────────────┐   worker_target ┌──────────┐ │
   writers: demand ──▶ │  │ Controller │───────────────▶│ Worker   │ │
   counters (pre-sleep)│  │ (tick 250ms│   batch_depth  │ Pool     │ │
                       │  │ AIMD loop) │   slow_level   │ 2..cores-1│ │
                       │  └─────▲──────┘                └────┬─────┘ │
                       │        │ metrics             ┌──────▼──────┐│
                       │  ┌─────┴───────────────────┐ │ PriorityQueue│
                       │  │ drain B/s, demand B/s,  │◀│ jobs & slices│
                       │  │ backlog B, stall_ns by  │ └──────────────┘
                       │  │ source, workers busy    │
                       │  └─────────────────────────┘
                       └──────────────────────────────────────────────┘
   scheduler (mostly unchanged) picks jobs; L0 jobs become *sessions* of slices
```

### 3.1 The unified work unit and the L0 session partitioner

`CompactionJob` stays the scheduler's output. A large L0 job is expanded at enqueue
time into a **session**:

1. Pick the L0 batch (depth is controller-derived, §4.2).
2. **Compute the session hull** — this rule is the round-1 review's critical fix:
   `hull = bounding_range(L0 batch ranges ∪ ranges of ALL L1 segments intersecting
   that bounding range)`. The hull, not the L0 bounding box, is what gets
   partitioned. Without the union, an L1 segment that extends past the L0 hull
   (64 MB L1 segments routinely do) would have its far keys read by no slice and
   dropped at commit.
3. Slice the hull into contiguous ranges: **interior cut points are chosen only at
   L1 segment boundaries** (no L1 segment straddles an interior cut); the extreme
   slices extend exactly to the hull's ends. Slice count = number of cuts + 1,
   capped so each slice covers at least one L1 segment — if the hull intersects a
   single wide L1 segment, the session degenerates to one slice (correct, just not
   parallel; state this so nobody "fixes" it by cutting inside a segment).
   **Range convention (blocking-spec, round-2):** slice ranges are **half-open
   `[start, end)`**; slice iterators are bounded with `Included(start)` /
   `Excluded(end)` exactly per `executor.rs:469-470`. The visibility property the
   tests enforce is `start_i ≤ key < end_i` per slice: any gap variant (e.g. a
   successor-start derivation at a cut) yields cut-key visibility 0, any overlap
   variant yields 2 — both fail the exactly-one assertion, so the test catches
   every data-loss convention regardless of the partitioner's internal emission
   (an end-inclusive emission read under Excluded-end bounds is lossless: it
   degrades to the same half-open visibility). The remaining wasteful variant —
   assigning a boundary-touching L1 segment to both slices, since
   `KeyRange::overlaps` (`levels.rs:118`) counts endpoint contact — is harmless to
   visibility but is covered by INV2's no-double-assign clause **only if the
   property test calls the partitioner's own `overlaps` predicate, not a
   half-open reimplementation** that would mask the bug behind a divergent oracle.
   The INV2 property test therefore drives a synthetic key sitting at every cut
   through the **real reader path** and asserts exactly-one-slice visibility.
   **Precondition (round-2):** sessions/hull partitioning apply when L1 is Leveled
   (`next_level_input = Some`). With Tiered L1, `create_l0_compaction` sets
   `next_level_input = None` (`scheduler.rs:287-325`) — no L1 inputs, no hull to
   honor — so tiered L0 merges keep whole-job form, optionally sliceable anywhere
   (cuts not interior to any selected L1 segment are always safe when inputs are
   L0-only, since L0 inputs are shared read-only; a pure-perf generalization that
   covers both this and the empty-L1 case).
4. Every slice gets **all L0 batch segments (read-only, immutable)** plus the **L1
   segments intersecting its slice range** — mirrors today's proven subcompaction
   shape (`subcompaction.rs:133-135`: every subjob sees all inputs, bounded by
   range), so every byte of every input is covered by exactly one slice's bounds.
5. All inputs — L0 batch and every L1 segment of every slice — are acquired
   **up front, in one critical section** (§3.5) and tagged with the `session_id`.
   Output segment ids for all slices are allocated once at session creation via
   `version_manager.next_segment_id()` (same as the existing subcompaction path,
   `executor.rs:396-399`), so a partially-enqueued session can never run out of ids
   mid-flight.
6. Slices are enqueued as ordinary queue units. When the last slice completes, the
   session commits once (§3.3).

**In-flight release is session-scoped:** the shared inputs are refcounted by
`session_id` in the in-flight map and released only when the *last* slice drains
(or the session aborts) — never per-slice — so sibling inputs cannot be picked
mid-session.

Trivial moves and small Ln jobs stay whole jobs. `JobType::Flush` is deleted from
the schedulable surface (never emitted; flushing lives in `state.rs`); the Flush
scoring arm dies with it. The `Critical` queue tier is **kept** — trivial moves
score exactly 100.0 (`job.rs:281-283`) which `from_score` maps to Critical
(callgraph-verified chain `from_score ← enqueue`).

### 3.2 The worker pool (replaces AdaptiveExecutor + scoped-thread fan-out)

- Width is AIMD-driven within `[2, cores − 1]`, both bounds derived. Threads above
  the current target **park on a pool condvar** (`wait_timeout`-based); the target
  adjusts by wake/park, never spawn-churn. Resting width ≈ 2–3 vs today's fixed 5 —
  behavior *equivalent at the ceiling*, lighter at idle, and M1 states this honestly.
- Slices are the unit of parallelism, so **total compaction thread count is bounded
  by pool width by construction** — no scoped-thread fan-out remains anywhere after
  M2. (Between M1 and M2 the existing `executor.rs:319-322` fan-out survives,
  unchanged and safe — stated so nobody assumes it was deleted early.)
- Worker loop: pull slice/job → execute (single merge; **all** splitting decisions
  live at session creation) → mark done → if last slice of session, run the commit
  step (§3.3); if the session already aborted, run the abort path instead (§3.6).

### 3.3 The commit step (session granularity, hardened)

Today's ordering (`executor.rs:512-615`) is kept, with two durability fixes the
round-1 audit found mandatory:

1. Append manifest edits — `RemoveL0Segment`/`RemoveSegment` for every input of
   every slice, then `AddSegment` for every output (write-ahead).
2. **Any `append_edit` error ⇒ abort the session before touching the version** —
   today's swallow-and-continue (`executor.rs:520,528,540,552,578`) does not carry
   into the engine.
3. **`manifest.sync()` at the commit point**, after all edits, before the version
   update. Rationale: replay's tolerance means a durably-held *prefix* of the burst
   would amputate the session (inputs removed, outputs never installed). Burst size
   is ~32 inputs + ≤ slice-count outputs, so one fsync per session commit is cheap
   relative to the session's gigabytes of I/O.
4. One `version_manager.update(|v| …)` removing all inputs and installing all
   outputs atomically. (Audit finding, stated for the record: `version.rs:165-188`
   holds the RwLock write guard across clone-mutate-install, so concurrent
   completers each build on the latest version — **no lost-update race exists
   today**, and this design neither fixes nor breaks it.)
5. Registry: inputs `mark_for_deletion`, outputs already registered at slice
   completion, `cleanup()` follows.

Failure of any slice ⇒ **session abort**: no manifest edits, no version update,
output files deleted after the slice threads are joined (§3.6), inputs released.
Strictly safer than today's per-job partial-failure handling: one commit point,
abort leaves zero edits.

**Slice-failure retry policy** (audit "missing"): a failed slice re-enqueues up to
2 times (transient I/O); if the session still cannot complete, the engine stops
picking *that batch* for N controller ticks (backoff), logs an error, surfaces
`failed_sessions` in stats, and the inputs remain live in L0/L1 — the pre-existing
"poisoned segment stays un-compacted" behavior, now bounded and visible instead of
infinite-silent. Sessions never drop inputs silently.

### 3.4 Ln jobs

Unchanged semantics: segment-disjoint exclusion (INV1). **Honest weakening per the
audit:** today's code does not enforce *range* disjointness between a concurrent
TrivialMove and an L1→L2 merge — two L2 outputs can overlap, a level-geometry
violation that is not data loss and predates this design. This design keeps
segment-disjointness as the guarantee, documents the pre-existing overlap wrinkle,
and leaves geometry repair to a later range-aware picker (out of scope here).

### 3.5 Input acquisition (one critical section)

Today's three entry points (`background_compaction_loop` `manager.rs:278-320`,
`notify_flush` `:427-448`, `compact()` `:360-385`) each race check-then-act on
Relaxed atomics plus a read-lock dup check and a write-lock mark — two callers can
both pass and double-enqueue overlapping L0 jobs, which the executor then
deliberately fails to re-check (`executor.rs:242-244`). The engine replaces all
three with **one mutex-held sequence: in-flight check → input acquisition →
L0-generation acquire → enqueue**. The manager's
`queue.is_empty() ⇒ in_flight.clear(); l0_in_progress.store(0)` sledgehammer
(`manager.rs:251-255`) is **deleted** — a spurious clear mid-session would let a
second session acquire live inputs; releases happen only via commit/abort.

### 3.6 Open-time orphan sweep (gated, quarantined, single-process)

**Prerequisite — a replay-quality API (round-2 blocking spec).** Today's reader
cannot report replay quality: `read_all_edits`/`recover_version_set` return data
only and warn-and-continue internally (`manifest_reader.rs:47-104, 110-150`), so
"fully clean replay" is unobservable. The gate therefore specifies an API change:
`recover_version_set` returns `ReplayQuality::Clean | Truncated { offset } |
SkippedApplies { count }` alongside the version set (`Ok(None)` — no MANIFEST —
carries no quality verdict), or `Err` for hard failures. `state.rs:179-182` — the
**sole production caller** (round-3 verified); the change is compile-forced at
that one site — consumes it: `Err` ⇒ `InitializationError` (never "start fresh"
while segment directories exist); `Clean` ⇒ sweep may run; anything else **or
`Ok(None)`** ⇒ **sweep skipped** with a loud warning (`Ok(None)` is the
deleted-manifest-with-segments-on-disk case: data invisible-but-on-disk must never
meet destructive code; the only sweep-permitted fresh DB is one with zero segment
dirs). Without this API the gate silently degrades into today's warnings — the
exact anti-pattern it exists to kill.

New destructive power demands a gate. At open, **after** manifest replay, if and
only if the replay quality is `Clean`, the engine sweeps segment directories
unreferenced by the replayed version into `orphans/` (rename, not delete).
Enumeration globs **`base_path/segments/*/` and `base_path/L*/segments/*/`** — Ln
compaction outputs live under `L{n}/segments/` (`executor.rs:352-356`,
`version.rs:492-496`), and a glob that misses them leaks killed Ln-job orphans
forever and undercounts `orphan_bytes` — **excluding `orphans/` itself**; the
quarantine namespace must never be re-scanned as live candidates by this sweep or
any future directory-walking tooling (state the glob in the sweep's doc comment).
Grace policy, engine-owned: at every subsequent clean open, quarantined dirs older
than the grace window are deleted, and `orphans/` contents are surfaced in
`CompactionStats` (`orphan_dirs`, `orphan_bytes`) so it cannot become a silent
space leak. Gating rules:

- **Replay `Err` ⇒ refuse to open** (hard `InitializationError`). Never
  "warn and start fresh" while segment directories exist (`state.rs:179-182` is the
  pre-existing fail-open this closes — same finding as the WAL design's §7.1/§7.5).
- **Any prefix truncation or skipped apply ⇒ sweep skipped** with a loud warning:
  the on-disk state under-references files, and those files are the operator's
  recovery material. Today those modes leave data invisible-but-on-disk; the sweep
  must never convert that into physically-destroyed.
- **Single-process requirement:** the sweep's safety argument needs exclusive open.
  A minimal `flock`-based LOCK file in the data directory is **added by this
  design** (it does not wait for the WAL design's `wal/LOCK`; if both land, the WAL
  one subsumes it). LOCK is acquired before replay+sweep, released last on drop
  (same ordering discipline as WAL_DESIGN §6.5.5).
- Abort path ordering: join all session slice threads → delete output files →
  release inputs; succeeded siblings' outputs are **removed from the registry**
  (not merely unlinked) so no dangling registry entry outlives the abort. A
  fully-drained session **commits; it never aborts** — with one precise exception:
  a session whose *last* slice exhausts retries is drained-but-failed and **must
  abort** (§3.3 backoff; inputs stay live). The session state machine is therefore
  `Running → Committing | Aborting` with a CAS transition, so two concurrently
  failing slices cannot double-run the abort (double-delete, double input
  release). The registry is in-memory, so after a crash the sweep is the only
  reclamation — which is precisely why the clean-replay gate matters.

## 4. The controller

One thread, 250 ms tick, pure feedback — no model constants.

Inputs (all measured; measurement points specified because "add metrics" is where
attribution goes to die):

- **`demand_Bps`** — bytes submitted by writers per tick, counted **pre-sleep** once
  per `DbInner::batch` call (the single write entry; retry loops inside cannot
  inflate it). **Display/telemetry only — it drives no controller output** (round-2
  demotion): slowdown is derived from backlog + drain, and listing demand as a
  control input would invite a future revision to reintroduce the sensor-after-
  brake feedback path. During full stalls demand reads high (stalled writes are
  still counted) — inert by design, and diagnostic gold: high demand + max
  slowdown = the system is telling you writes want to happen.
- **`drain_Bps`** — compaction output bytes/s from the executor's existing IO
  counters, rolling 5 s window.
- **`backlog_bytes`** — L0 bytes beyond one batch + per-level excess above target
  size.
- **`stall_ns`, split by source** — L0-stop/rail stalls at `DbInner::stall_if_needed`
  and **frozen-memtable-capacity stalls at `db_inner.rs:454-473`** (a second, 1 ms
  sleep-poll hard stall the round-1 audit demanded not be left invisible). Both
  sites get entry/exit timestamps and a shared writer gauge. The frozen-capacity
  path also joins the graded scheme: its wait moves to the same condvar the
  slowdown uses (the flusher's `notify_flush` already provides a natural wake
  source), keeping its semantics but making it observable and interruptible.
- `workers_busy`, `slices_queued`.

Outputs (all clamped):

1. **Worker target** — AIMD: backlog grew and `workers_busy == target` ⇒ +1;
   backlog shrank 4 consecutive ticks and `workers_busy < target` ⇒ −1. Clamp
   `[2, cores − 1]`.
2. **L0 batch depth** — `depth = clamp(ceil(backlog_bytes / memtable_size), 4, 32)`;
   launch condition stays "L0 segments ≥ 4" so idle databases never schedule. The
   engine receives `memtable_size` **explicitly at construction** from
   `DbStorageBuilder` — an injected dependency, the exact wiring pattern whose
   absence is report-F1; no `SchedulerConfig`↔`DbStorageBuilder` archaeology again.
3. **Slowdown level** `0..=K` — derived from backlog + drain (not from arrival):
   the level publishes atomically; `DbInner::batch` applies `level² × 250 µs` of
   pre-insert delay; waiters use the shared condvar with `wait_timeout` so wake-up
   granularity (≤10 ms) is no worse than today's poll and typically the level
   change itself. `l0_stop_writes_trigger` is retained, unchanged, as the absolute
   rail behind the graded tiers.

Watchdog: `drain_Bps == 0 && backlog_bytes > 0` for 30 s ⇒ **error log + slowdown
to max (rail-equivalent)** — writes stop via the existing rail semantics; the
engine never silently spins, and the condition is distinguishable in stats
(`watchdog_tripped`).

Liveness note (audit): Critical-tier TrivialMoves can jump ahead of slices
indefinitely under a flood; a starved session holds inputs — bounded by the stop
rail, and the controller's `slices_queued` vs `queue_len` divergence makes the
cause visible in stats rather than mysterious.

### 4.4 Configuration: before → after

| Today | After |
|---|---|
| `l0_compaction_trigger` (tuned 4/8) | Derived: launch floor 4 + backlog-scaled depth |
| `l0_stop_writes_trigger` | **Kept, unchanged semantics** — last-resort rail |
| `max_concurrent_jobs` (tuned 2/8/16) | Deleted — pool width is the bound |
| `ResourceLimits` | Deleted — derived from `available_parallelism` |
| `target_subcompactions`, `min_subcompaction_size` | Deleted — hull partitioner derives slice count from L1 boundaries |
| `target_segment_size`(+multiplier) | Kept — level geometry, orthogonal |
| `target_queue_depth`, `score_threshold` | Deleted |
| New: `memtable_size` explicitly injected into the engine | Fixes the F1 wiring pattern at its root |

## 5. What gets deleted (evidence-backed; corrected)

| Target | Action | ~Lines | Evidence |
|---|---|---|---|
| `parallel.rs` (`ParallelCompactionManager`, `ParallelTask`, tests) | **Delete file** | 395 | Sole external reference is `manager.rs:491 stats()` (grep); no `ParallelCompactionManager` nodes in the callgraph's `open_db → …` chain; `compaction/workload.rs` does not reference it |
| `adaptive.rs`: `ResourceLimits`, `spawn_monitor`, scale logic, `jobs_throughput`, `usage` | Delete | ~300 of 507 | Scale-up unreachable (queue cap 8 < threshold 20); monitor replaced by controller |
| `manager.rs`: `parallel_manager` plumbing, three duplicated pick/acquire blocks, `queue.is_empty()` sledgehammer | Delete/simplify | ~140 | §3.5 replaces all three entry points |
| `executor.rs`: scoped-thread `execute_subcompactions` fan-out | Delete (M2) | ~90 | Slices are queue units; fan-out structurally impossible afterward |
| `subcompaction.rs`: byte-level `split_key_range`, `calculate_num_subcompactions`, planner size config | Delete; replaced by hull partitioner | ~150 of 446 | Byte splits ignore L1 structure (round-1 critical finding) |
| `job.rs`: `can_parallelize`, `Flush` score arm | Delete | ~30 | `can_parallelize` is set for TrivialMove/Flush but its only consumer (`parallel.rs`) is dead — flag dead *because consumer dead* (audit-corrected justification), not because TrivialMove is never emitted |
| `workload.rs`: pattern classifier (`analyze`) | Delete arm, keep counters | ~100 | Callgraph: sole chain `analyze ← stats ← … ← run_stats/main` (display-only); recorders have no production callers (tests only) — repurposed per §4 |
| `SchedulerConfig`: `max_concurrent_jobs`, `score_threshold`, `l0_compaction_trigger` | Delete (derived/retired) | ~30 | E1 proved cap throttles blindly; threshold unused at defaults; trigger derived |
| **Total** | | **~1235 deleted** vs **~400–450 added** (engine, controller, partitioner, LOCK, sweep gate, replay-quality API) | Net ≈ −800 lines |

Evidence tooling: `cargo-callgraph` (866 nodes / 3317 edges) confirmed
`from_score ← enqueue`, `analyze ← stats`, `pick_compactions ← background loop`,
`mark_completed ← spawn_worker`, and the `stall_if_needed`/`should_stall_writes`
chains; grep is primary for the zero-caller rows (the tool's discovery set is
partial). Both attach to the implementation PR.

## 6. Correctness invariants (the no-data-loss core)

- **INV1 — Input exclusion, atomic acquisition.** A segment is input to at most one
  in-flight slice/job; acquisition happens in the single §3.5 critical section
  (check → acquire → generation acquire). The three historical check-then-act
  races are closed by construction, and the `in_flight.clear()` sledgehammer is
  gone. *Test: loom on concurrent acquire/complete/abort; the engine has exactly
  one acquisition path to test.*
- **INV2 — Hull-partition cover.** Slices form a contiguous cover of the **hull**
  (§3.1 step 2) — L0 ranges *and* all intersecting L1 ranges — with interior cuts
  only at L1 boundaries; every byte of every input is read by exactly one slice's
  bounded iterators; L0 inputs are shared read-only. Outputs are mutually
  non-overlapping ⇒ install order within a commit is irrelevant. *Test: property
  test over random L0/L1 segment layouts — exact cover of the hull, no
  double-assign, no straddle — plus the cut-key test: a synthetic key exactly at
  every cut point, driven through the real `Included/Excluded`-bounded reader path,
  visible in exactly one slice (round-2 blocking test). Adversarial case: L1
  segment extending far past the L0 hull on both sides.*
- **INV3 — All-or-nothing, durable commit.** Manifest edits appended → any append
  error aborts pre-version → **fsync** → one `version_manager.update`. No
  intermediate state is ever observable, and the durable manifest prefix can never
  amputate a session because the whole burst is fsynced before the version moves.
  *Test: fault injection after partial burst durability and between fsync and
  version update → recovery equals pre-session state.*
- **INV4 — Ordering.** Manifest write-ahead before version update (today's
  pattern); L0 generations serialize (one uncommitted session max); Ln jobs
  segment-disjoint (with §3.4's honest note on range overlap). Replay grammar
  unchanged; reader tolerance is the pre-existing prefix-truncation behavior at
  `manifest_reader.rs:84-100`, which INV3's fsync renders inert for session bursts
  and §3.6's gate prevents from meeting the sweep.
- **INV5 — Crash equivalence + gated reclamation.** Crash mid-session ⇒ manifest
  without the session's edits, version unchanged, orphaned output dirs — recovery
  state identical to today's crash-mid-compaction (and, with M0's fsync, strictly
  *cleaner*: no partially-durable bursts exist in either path). The sweep
  reclaims orphans only after `ReplayQuality::Clean`, into quarantine (`orphans/`),
  never during degraded recovery; replay `Err` ⇒ refuse to open. *Test: kill-storm
  with manifest tail corruption mid-burst asserting the sweep did NOT run and
  orphans survived; clean open then asserts quarantine moved them.*
- **INV6 — Read-path semantics.** Newest-wins by (ns, key, ts) untouched: a
  session moves data L0→L1 as one atomic generation; trivial moves preserve
  relative order (non-overlapping, oldest-first); no read path changes.
- **INV7 — Shutdown/abort ordering.** Controller stops (no new sessions) → pool
  drains in-flight slices → fully-drained sessions **commit**; incomplete sessions
  **abort** = join slice threads → delete outputs → release inputs → LOCK released
  last. `Db::compact()` becomes schedule-until-quiescent through the same engine
  (replacing today's bounded 10-iteration loop), still honoring the one-generation
  rule. *Test: shutdown during an in-flight session storm; assert no half state on
  reopen.*

## 7. Crash matrix (delta vs today)

| Crash at | Today | After |
|---|---|---|
| Mid-merge (any compaction) | Orphan dirs; manifest/version clean | Same recovery state; orphan sweep quarantines them at next *clean* open |
| Between manifest appends & version update | Burst partially durable ⇒ replay may amputate (inputs removed, outputs absent) — **real exposure today** (swallowed errors, sync-every-10 luck) | fsync-before-version ⇒ burst all-or-durable; version update atomic ⇒ no amputation window |
| During slice execution, siblings running | n/a | Nothing committed; memory-only in-flight state dies with process ⇒ clean pre-session state |
| Manifest tail corrupt | Prefix replay, silent (`Ok`) — data invisible but on disk | Open **refused**; sweep never runs; operator recovers |
| Segment dir missing at replay | Skipped apply, silent | Skips ⇒ sweep skipped + loud warning; hard `Err` ⇒ refuse to open |
| Second process opens same dir | Undefined corruption | `flock` refuses second open before any sweep can run |
| Kill during writer slowdown sleep | Same | Same (level read is atomic; delay is pre-insert) |

## 8. Validation plan

Reuse the SSD-budgeted harness (report §8: ~2 GB/run, 30 GB ceiling, 3 repeats):

1. Cliff must not regress: baseline P99.99 within the 430–555 ms small-scale noise
   band; throughput ≥ baseline; S64-style zero-stall runs stay fast (controller
   must not add latency when backlog ≈ 0).
2. Controller evidence via new stats: worker target rises with backlog; slowdown
   level engages *before* the rail in a forced-debt run; no oscillation
   (demand_Bps vs flushed_Bps divergence bounded).
3. No-data-loss: 50× kill -9 storm mid-session (small geometry) with the
   at-least-once acked-ledger harness; manifest-corruption + sweep-gating tests
   (INV5); property tests for INV2's hull cover; loom for INV1/INV7.
4. Big-scale confirmation (opt-in, operator-approved): E0-class within ±10 % of
   316 K ops/s with lower P99.99; E1-class confirming `max_concurrent_jobs`
   deletion loses nothing (pool width replaces it).

## 9. Milestones

- **M0**: stall/arrival/drain metrics, split by source (L0-stop, frozen-capacity),
  demand-side writer counters, fsync-at-commit for the *existing executor* commit
  path (independent hardening; the design should not ship a bigger burst on top of
  a swallow-errors commit), and the replay-quality API (§3.6 prerequisite —
  **single production caller `state.rs:170`; the change is compile-forced at that
  site** (round-3 verified) — no behavior change for callers that ignore the
  verdict beyond destructuring it). **Explicitly in
  scope for M0, named:** the flusher's own manifest appends
  (`state.rs:324-346`, `:574-593`) get append-**error logging** (today silent) but
  their swallow-and-continue *semantics* and `% 10` sync cadence are **deferred to
  the WAL design**, which replaces this durability story entirely — fsyncing the
  flush path here would duplicate work the WAL supersedes. Throughput note
  (round-2): fsync per commit point is noise (≈5 jobs/min at E0 scale; flushes
  ≥0.1 s apart), and `drain_Bps` counts output bytes, not fsyncs — no controller
  misread.
- **M1**: engine skeleton — unified pool + single acquisition path + LOCK file;
  delete `parallel.rs`, AdaptiveExecutor monitor, `in_flight.clear()`
  sledgehammer. *Near*-behavior-neutral: rest width 2–3 vs today's fixed 5; the
  scoped-thread fan-out survives until M2 (stated).
- **M2**: L0 sessions with the hull partitioner; delete byte-split subcompaction
  and the scoped-thread fan-out; **land the gated orphan sweep here** (it exists
  to serve sessions and gets its dedicated corruption tests at the same time).
- **M3**: controller (AIMD, derived depth, graded slowdown + condvar, frozen-
  capacity path integration); delete `max_concurrent_jobs`, `score_threshold`,
  `ResourceLimits` remnants; `memtable_size` injection.
- **M4**: big-scale validation sweep (operator-approved), `Db::compact()`
  semantics, docs for the one remaining rail knob.

Explicitly deferred (stated, not forgotten): L0 trivial moves (report F2) — a
follow-up to the session partitioner; range-aware Ln picker for the pre-existing
L2-overlap wrinkle; WAL design's `wal/LOCK` subsumption.
