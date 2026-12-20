// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only

//! Key range tracking for segments.
//!
//! Relocated from the removed `levels` module: a key range is a property of
//! a segment, not of a level. Used for fast lookups to determine which
//! segments might contain a key.

use std::cmp::Ordering;

/// A key range covered by one segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KeyRange {
    /// Smallest key in the range (inclusive)
    pub(crate) start: Vec<u8>,
    /// Largest key in the range (inclusive)
    pub(crate) end: Vec<u8>,
    /// Segment ID this range belongs to
    pub(crate) segment_id: u64,
}

impl KeyRange {
    /// Creates a new key range
    pub(crate) fn new(start: Vec<u8>, end: Vec<u8>, segment_id: u64) -> Self {
        debug_assert!(start <= end, "start must be <= end");
        Self {
            start,
            end,
            segment_id,
        }
    }
}

impl PartialOrd for KeyRange {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for KeyRange {
    fn cmp(&self, other: &Self) -> Ordering {
        // Order by start key, then by end key
        self.start
            .cmp(&other.start)
            .then_with(|| self.end.cmp(&other.end))
    }
}
