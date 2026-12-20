// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only

//! Shared helpers for the unit tests.
//!
//! Lives inside the crate under `cfg(test)` because the manifest census
//! reads crate-internal state: it replays the manifest through
//! `ManifestReader` and shapes the result for the durability gates
//! (`shutdown_census`).

use std::{
    collections::BTreeSet,
    path::Path,
};

use crate::{
    db::state::DEFAULT_NUM_LEVELS,
    infra::errs::ManifestError,
    metadata::reader::ManifestReader,
};

/// `(l0_ids, l0_ranges, level_ids)` triple returned by [`manifest_census`].
pub(crate) type ManifestCensus = (BTreeSet<u64>, Vec<(Vec<u8>, Vec<u8>)>, Vec<(u8, Vec<u64>)>);

/// Test/diagnostic census of the on-disk manifest: `(l0_ids, l0_ranges,
/// level_ids)`.
pub(crate) fn manifest_census(path: &Path) -> Result<ManifestCensus, ManifestError> {
    let recovered = ManifestReader::recover_with_quality(path, DEFAULT_NUM_LEVELS)?;
    let mut l0_ids = BTreeSet::new();
    let mut l0_ranges = Vec::new();
    // third slot kept: per-level id lists — always empty in the flat model
    let level_ids: Vec<(u8, Vec<u64>)> = Vec::new();
    if let Some(vs) = recovered.version_set {
        // Flat version set: every segment reports as "L0"; level_ids stays
        // empty while compaction is being redesigned.
        for r in &vs.key_ranges {
            l0_ids.insert(r.segment_id);
            l0_ranges.push((r.start.clone(), r.end.clone()));
        }
    }
    Ok((l0_ids, l0_ranges, level_ids))
}
