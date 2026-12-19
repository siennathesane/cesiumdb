// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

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

    /// Checks if this range contains the given key
    #[allow(dead_code)] // reserved for the compaction redesign
    pub(crate) fn contains(&self, key: &[u8]) -> bool {
        key >= self.start.as_slice() && key <= self.end.as_slice()
    }

    /// Checks if this range overlaps with another range
    #[allow(dead_code)]
    pub(crate) fn overlaps(&self, other: &KeyRange) -> bool {
        self.start.as_slice() <= other.end.as_slice() &&
            other.start.as_slice() <= self.end.as_slice()
    }

    /// Checks if this range is strictly before another range
    #[allow(dead_code)]
    pub(crate) fn is_before(&self, other: &KeyRange) -> bool {
        self.end.as_slice() < other.start.as_slice()
    }

    /// Checks if this range is strictly after another range
    #[allow(dead_code)]
    pub(crate) fn is_after(&self, other: &KeyRange) -> bool {
        self.start.as_slice() > other.end.as_slice()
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
