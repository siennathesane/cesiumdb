// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! A2 termination tests (COMPACTION_DATAFLOW §13): the reaper tiers, the
//! Committing-phase install outcomes (R3-1), the late-Err twin (R5-3c),
//! and the Orphaned mark path (D1).

use std::sync::Arc;

use crate::{
    compaction::{
        CompactionExecutor,
        CompactionJob,
        CompactionJobType,
        engine::{
            SliceOutcome,
            SessionPhase,
        },
        job::{
            CompactionInput,
            CompactionOutput,
        },
    },
    version::VersionManager,
};

use super::engine::CompactionEngine;

fn test_engine(dir: &std::path::Path) -> (CompactionEngine, Arc<crate::compaction::registry::SegmentRegistry>) {
    let vm = Arc::new(VersionManager::new(7));
    let registry =
        Arc::new(crate::compaction::registry::SegmentRegistry::new(dir.to_path_buf()));
    let executor = Arc::new(CompactionExecutor::new(
        Arc::clone(&vm),
        dir.to_path_buf(),
        None,
        Arc::clone(&registry),
    ));
    let engine = CompactionEngine::new(executor, vm, Arc::clone(&registry), dir.to_path_buf());
    (engine, registry)
}

fn dummy_job() -> CompactionJob {
    let input = CompactionInput {
        level: 0,
        segments: vec![],
        key_range: crate::levels::KeyRange::new(vec![], vec![], 0),
        total_size: 0,
    };
    CompactionJob::new(
        1,
        CompactionJobType::L0Compaction,
        input,
        None,
        CompactionOutput::new(1, 1024 * 1024),
        vec![],
    )
}

fn dummy_segment(dir: &std::path::Path, id: u64) -> Arc<crate::segment::Segment> {
    let mem = Arc::new(crate::memtable::Memtable::new(id, u64::MAX));
    let key = crate::keypair::KeyBytes::new(
        crate::keypair::DEFAULT_NS,
        bytes::Bytes::copy_from_slice(b"k"),
        1,
    );
    let val = crate::keypair::ValueBytes::new(
        crate::keypair::DEFAULT_NS,
        bytes::Bytes::copy_from_slice(b"v"),
    );
    let _ = mem.put(key, val);
    let (seg, _lo, _hi) =
        crate::compact::flush_memtable(mem, dir.join(format!("t-{id}")), id).expect("flush");
    seg
}

/// Tier-1 reaper: a slice that vanishes after pop (simulated at the exact
/// accounting level: popped, executing dropped by unwind-equivalent guard
/// drop, never completed) leaves `pending=0, executing=0, remaining>0` —
/// the reaper aborts it, marks every recorded id, releases inputs.
#[test]
fn tier1_reaper_aborts_lost_slice_session() {
    let dir = tempfile::TempDir::new().unwrap();
    let (engine, registry) = test_engine(dir.path());
    let handles = engine.open_session(2, vec![70, 71], dummy_job());
    let sid = handles.session_id;
    handles.recorders[0].record_alloc(800);
    handles.recorders[1].record_alloc(801);

    // both slices popped; their guards dropped WITHOUT completion (the
    // panic/unwind shape — the guard decrements `executing`)
    let g0 = engine.slice_popped(sid).expect("pop 1");
    let g1 = engine.slice_popped(sid).expect("pop 2");
    drop(g0);
    drop(g1);

    assert!(engine.has_live_sessions());
    engine.reap_tick();

    // session gone, inputs released, recorded ids marked, tripwire counted
    assert!(!engine.has_live_sessions(), "Tier-1 must reap the lost shape");
    assert!(engine.try_acquire(&[70, 71], true).unwrap_or(false));
    assert_eq!(engine.sessions_reaped(), 1);
    assert!(
        registry.is_marked(800) && registry.is_marked(801),
        "recorded ids must be marked for deletion"
    );
}

/// Tier-2: a session whose slices are genuinely mid-write (`executing > 0`,
/// stale progress) is DIAGged, never aborted — the device writers cannot be
/// cancelled (§13).
#[test]
fn tier2_slow_session_is_never_aborted() {
    let dir = tempfile::TempDir::new().unwrap();
    let (engine, _registry) = test_engine(dir.path());
    let handles = engine.open_session(1, vec![80], dummy_job());
    let sid = handles.session_id;

    let _guard = engine.slice_popped(sid).expect("pop");
    // age the progress past SLOW_REPORT (60 s)
    {
        let mut sessions = engine.sessions_table();
        let st = sessions.get_mut(&sid).expect("session present");
        st.last_progress = std::time::Instant::now() - std::time::Duration::from_secs(120);
    }
    engine.reap_tick();
    assert!(
        engine.has_live_sessions(),
        "slow session must NOT be aborted"
    );
    assert_eq!(engine.sessions_reaped(), 0);
}

/// R3-1: install Err at Committing — the session is findable, every
/// allocated id is marked, inputs release, generation opens.
#[test]
fn install_err_at_committing_marks_and_releases() {
    let dir = tempfile::TempDir::new().unwrap();
    let (engine, registry) = test_engine(dir.path());
    let handles = engine.open_session(1, vec![90, 91], dummy_job());
    let sid = handles.session_id;
    handles.recorders[0].record_alloc(950);
    handles.recorders[0].patch_bytes(950, 4096);

    let seg = dummy_segment(dir.path(), 960);
    let range = crate::levels::KeyRange::new(b"a".to_vec(), b"z".to_vec(), 960);
    match engine.complete_slice(sid, vec![(seg, range)], 10, 10, 0, 20) {
        | SliceOutcome::Commit(outs, _job, br, _, _, bw, csid) => {
            assert_eq!(csid, sid, "commit carries the session id");
            assert_eq!(outs.len(), 1);
            assert_eq!((br, bw), (10, 20));
        },
        | other => panic!("expected Commit, got {other:?}"),
    }
    // session still findable at Committing
    assert!(engine.has_live_sessions());
    assert_eq!(engine.session_phase(sid), Some(SessionPhase::Committing));

    assert!(engine.finish_install(sid, Err(())));
    assert!(!engine.has_live_sessions(), "session removed after abort");
    let reg = &registry;
    assert!(reg.is_marked(950), "recorder id marked");
    assert!(reg.is_marked(960), "output id marked");
    assert!(engine.try_acquire(&[90, 91], true).unwrap_or(false),
        "inputs + generation released after install-Err abort");
}

/// Install Ok at Committing: session removed, inputs released, nothing
/// marked.
#[test]
fn install_ok_at_committing_releases_clean() {
    let dir = tempfile::TempDir::new().unwrap();
    let (engine, registry) = test_engine(dir.path());
    let handles = engine.open_session(1, vec![95], dummy_job());
    let sid = handles.session_id;
    let seg = dummy_segment(dir.path(), 970);
    let range = crate::levels::KeyRange::new(b"a".to_vec(), b"z".to_vec(), 970);
    assert!(matches!(
        engine.complete_slice(sid, vec![(seg, range)], 1, 1, 0, 2),
        SliceOutcome::Commit(..)
    ));
    assert!(engine.finish_install(sid, Ok(())));
    assert!(!engine.has_live_sessions());
    let reg = &registry;
    assert!(!reg.is_marked(970), "committing outputs are not marked");
    assert!(engine.try_acquire(&[95], true).unwrap_or(false));
}

/// R5-3c late-Err twin: a sibling aborts first; the failing slice returns
/// afterwards — its OWN rolls are still marked from its recorder, and the
/// release is idempotent.
#[test]
fn late_err_after_sibling_abort_still_marks() {
    let dir = tempfile::TempDir::new().unwrap();
    let (engine, registry) = test_engine(dir.path());
    let handles = engine.open_session(2, vec![100, 101], dummy_job());
    let sid = handles.session_id;
    handles.recorders[0].record_alloc(500);
    handles.recorders[1].record_alloc(501);

    // sibling aborts the whole session
    let marked_a = engine.fail_slice(sid, &handles.recorders[0], 1);
    assert_eq!(marked_a, vec![500]);
    assert!(!engine.has_live_sessions(), "session aborted by first Err");

    // the late slice's Err: session gone, its rolls STILL marked
    let marked_b = engine.fail_slice(sid, &handles.recorders[1], 1);
    assert_eq!(marked_b, vec![501]);
    let reg = &registry;
    assert!(reg.is_marked(500) && reg.is_marked(501));
    assert!(engine.try_acquire(&[100, 101], true).unwrap_or(false));
}

/// D1: a slice completing against an aborted session returns Orphaned; the
/// caller marks the slice's own outputs + rolls.
#[test]
fn orphaned_slice_reports_for_marking() {
    let dir = tempfile::TempDir::new().unwrap();
    let (engine, _registry) = test_engine(dir.path());
    let handles = engine.open_session(2, vec![110], dummy_job());
    let sid = handles.session_id;
    engine.abort_session(sid);

    let seg = dummy_segment(dir.path(), 120);
    let range = crate::levels::KeyRange::new(b"a".to_vec(), b"z".to_vec(), 120);
    assert!(matches!(
        engine.complete_slice(sid, vec![(seg, range)], 0, 0, 0, 0),
        SliceOutcome::Orphaned
    ));
}

/// The live accounting invariant: pop/complete keep `pending + executing ==
/// remaining` throughout a session's Running phase.
#[test]
fn accounting_invariant_holds_through_pop_and_complete() {
    let dir = tempfile::TempDir::new().unwrap();
    let (engine, _registry) = test_engine(dir.path());
    let handles = engine.open_session(3, vec![130], dummy_job());
    let sid = handles.session_id;

    let check = |engine: &CompactionEngine, sid: u64| {
        let sessions = engine.sessions_table();
        let st = sessions.get(&sid).expect("present");
        assert_eq!(st.pending + st.executing, st.remaining);
    };

    check(&engine, sid);
    let g = engine.slice_popped(sid).expect("pop");
    check(&engine, sid);
    let seg = dummy_segment(dir.path(), 140);
    let range = crate::levels::KeyRange::new(b"a".to_vec(), b"z".to_vec(), 140);
    assert!(matches!(
        engine.complete_slice(sid, vec![(seg, range)], 0, 0, 0, 0),
        SliceOutcome::Pending
    ));
    check(&engine, sid);
    drop(g);
    check(&engine, sid);
}

/// The M9 defensive rollback: a push bounce inside an open session aborts
/// the session and counts one rollback (unreachable under the mutex; the
/// counter is the alarm if the invariant ever breaks).
#[test]
fn defensive_push_bounce_rolls_back() {
    // exercised at the admission layer (see admission::tests) — here we
    // assert the abort path it triggers is complete.
    let dir = tempfile::TempDir::new().unwrap();
    let (engine, _registry) = test_engine(dir.path());
    let handles = engine.open_session(1, vec![150], dummy_job());
    let sid = handles.session_id;
    let marked = engine.abort_session(sid).expect("session present");
    assert_eq!(marked.len(), 0, "no outputs or recorded ids yet");
    assert!(engine.try_acquire(&[150], true).unwrap_or(false));
}
