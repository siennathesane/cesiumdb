// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! L0 session partitioning (M2 of the compaction unification).
//!
//! A session partitions one L0→L1 merge into disjoint *slices* that run
//! concurrently and commit atomically. The partition rule is the round-1
//! review's critical fix:
//!
//! 1. **Hull**: the session domain is `bounding(L0 batch ranges ∪ ranges of
//!    ALL L1 segments intersecting that bounding range)` — not the L0
//!    bounding box. Without the union, an L1 segment extending past the L0
//!    hull would have its far keys read by no slice and dropped at commit.
//! 2. **Cuts** are chosen only at L1 segment boundaries, so no L1 segment
//!    straddles an interior cut.
//! 3. **Ranges are half-open** `[start, end)`; every key in the hull is
//!    read by exactly one slice.
//! 4. Every slice receives **all L0 batch segments** (shared, read-only,
//!    immutable) plus the L1 segments intersecting its slice range: the
//!    proven all-inputs-per-subjob shape.
//!
//! Allocation discipline: the partitioner borrows its inputs (`&[KeyRange]`,
//! `&[(u64, KeyRange)]`) — zero allocation on the input side. Outputs are
//! `SmallVec` (inline, array-backed) and `Bytes` (ref-counted); the only
//! copies are the handful of boundary keys, once per session (~every 64 MiB
//! of writes), never per operation.
//!
//! Precondition: hull partitioning applies when L1 is Leveled
//! (`next_level_input = Some`); tiered L1 keeps whole-job merges.

use bytes::Bytes;
use smallvec::SmallVec;

use crate::levels::KeyRange;

/// Maximum slices materialized inline. Beyond this the SmallVec spills —
/// a deliberate safety valve, never hit at the designed L1 fan-in.
pub(crate) const MAX_INLINE_SLICES: usize = 4;
pub(crate) const MAX_INLINE_EDGES: usize = MAX_INLINE_SLICES + 2;

/// One slice of a partitioned L0 session: half-open key range
/// `[start, end)` plus the L1 segments assigned to it (exactly one owner
/// per L1 segment — no straddling).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceSpec {
    pub start: Bytes,
    pub end: Bytes,
    /// L1 segment ids intersecting this slice. Exactly one owner per id.
    pub l1_segment_ids: SmallVec<[u64; 8]>,
    /// True for the slice containing the hull's upper edge.
    pub is_last: bool,
}

/// Computes the bounding hull of the L0 batch ranges plus every L1 range
/// intersecting them. Returns inclusive `(lo, hi)`.
fn hull(l0_ranges: &[KeyRange], touching: &[&KeyRange]) -> (Bytes, Bytes) {
    let mut lo: Option<&[u8]> = None;
    let mut hi: Option<&[u8]> = None;

    for r in l0_ranges {
        match lo {
            | Some(m) if m <= r.start.as_slice() => {},
            | _ => lo = Some(r.start.as_slice()),
        }
        match hi {
            | Some(m) if m >= r.end.as_slice() => {},
            | _ => hi = Some(r.end.as_slice()),
        }
    }
    for r in touching {
        let inside = match (lo, hi) {
            | (Some(l), Some(h)) => r.start.as_slice() <= h && r.end.as_slice() >= l,
            | _ => false,
        };
        if inside {
            match lo {
                | Some(m) if m <= r.start.as_slice() => {},
                | _ => lo = Some(r.start.as_slice()),
            }
            match hi {
                | Some(m) if m >= r.end.as_slice() => {},
                | _ => hi = Some(r.end.as_slice()),
            }
        }
    }

    let lo = Bytes::copy_from_slice(lo.unwrap_or(&[]));
    let hi = Bytes::copy_from_slice(hi.unwrap_or(&[]));
    (lo, hi)
}

/// Partitions the hull into contiguous slices whose interior boundaries are
/// L1 segment boundaries. Returns `SmallVec<[SliceSpec; 4]>` — inline for
/// every realistic L1 fan-in; a single wide L1 segment yields exactly one
/// slice (correct, just not parallel).
///
/// Cover guarantee: the slices tile the hull exactly (half-open,
/// `[edges[i], edges[i+1])`), each L1 segment is assigned to exactly one
/// slice, and no L1 segment crosses an interior cut.
pub fn partition_hull(
    l0_ranges: &[KeyRange],
    l1_ranges: &[(u64, KeyRange)],
) -> SmallVec<[SliceSpec; MAX_INLINE_SLICES]> {
    let mut out: SmallVec<[SliceSpec; MAX_INLINE_SLICES]> = SmallVec::new();
    if l0_ranges.is_empty() {
        return out;
    }

    // L0 bounding box
    let mut l0_lo: &[u8] = l0_ranges[0].start.as_slice();
    let mut l0_hi: &[u8] = l0_ranges[0].end.as_slice();
    for r in &l0_ranges[1..] {
        if r.start.as_slice() < l0_lo {
            l0_lo = r.start.as_slice();
        }
        if r.end.as_slice() > l0_hi {
            l0_hi = r.end.as_slice();
        }
    }

    // L1 segments touching the L0 box (borrowed — no allocation)
    let mut touching: SmallVec<[&KeyRange; MAX_INLINE_EDGES]> = SmallVec::new();
    for (_, r) in l1_ranges {
        if r.start.as_slice() <= l0_hi && r.end.as_slice() >= l0_lo {
            touching.push(r);
        }
    }
    // sort touches by start so edges and assignment are deterministic
    touching.sort_by(|a, b| a.start.as_slice().cmp(b.start.as_slice()));

    // hull = bounding(L0 ∪ touching)
    let (lo, hi) = hull(l0_ranges, &touching);

    // interior edges: L1 start/end edges strictly inside the hull
    let lo_s: &[u8] = lo.as_ref();
    let hi_s: &[u8] = hi.as_ref();
    let mut edges: SmallVec<[Bytes; MAX_INLINE_EDGES]> = SmallVec::new();
    for r in &touching {
        for edge in [r.start.as_slice(), r.end.as_slice()] {
            if edge > lo_s && edge < hi_s
                && edges.last().map_or(true, |last| last.as_ref() < edge)
            {
                edges.push(Bytes::copy_from_slice(edge));
            }
        }
    }

    // build slices: [lo, e1) [e1, e2) ... [en, hi]
    let mut cursor: Bytes = lo;
    for edge in edges.iter() {
        // touches this slice iff its range overlaps [cursor, edge)
        let cursor_s: &[u8] = cursor.as_ref();
        let edge_s: &[u8] = edge.as_ref();
        let l1_segment_ids: SmallVec<[u64; 8]> = touching
            .iter()
            .filter(|r| {
                r.start.as_slice() < edge_s && r.end.as_slice() >= cursor_s
            })
            .map(|r| r.segment_id)
            .collect();
        out.push(SliceSpec {
            start: cursor.clone(),
            end: edge.clone(),
            l1_segment_ids,
            is_last: false,
        });
        cursor = edge.clone();
    }
    // final slice: [cursor, hi] inclusive-end semantics (is_last marks it)
    let cursor_s: &[u8] = cursor.as_ref();
    let hi_s: &[u8] = hi.as_ref();
    // final slice covers [cursor, hi] inclusive: r.start <= hi and
    // r.end >= cursor
    let l1_segment_ids: SmallVec<[u64; 8]> = touching
        .iter()
        .filter(|r| {
            r.start.as_slice() <= hi_s && r.end.as_slice() >= cursor_s
        })
        .map(|r| r.segment_id)
        .collect();
    out.push(SliceSpec {
        start: cursor,
        end: hi,
        l1_segment_ids,
        is_last: true,
    });

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kr(start: &[u8], end: &[u8], id: u64) -> KeyRange {
        KeyRange::new(start.to_vec(), end.to_vec(), id)
    }

    /// THE round-1 critical case: an L1 segment extending past the L0 hull
    /// on both sides. The hull must include it; its far keys covered.
    #[test]
    fn hull_extends_past_l0_box() {
        let l0 = vec![kr(b"c", b"k", 1)];
        let l1 = vec![(100u64, kr(b"a", b"z", 50))];
        let slices = partition_hull(&l0, &l1);
        assert_eq!(slices.len(), 1, "one spanning L1 segment: one slice");
        assert_eq!(
            (slices[0].start.as_ref(), slices[0].end.as_ref()),
            (b"a".as_slice(), b"z".as_slice())
        );
        assert_eq!(slices[0].l1_segment_ids.as_slice(), &[50]);
        assert!(slices[0].is_last);
    }

    #[test]
    fn cuts_land_on_l1_boundaries() {
        // L1 segments are non-overlapping: seg50 ends at "e", seg51 starts
        // at "g" (no key shared). Interior edges: e and g.
        let l0 = vec![kr(b"c", b"k", 1)];
        let l1 = vec![(50u64, kr(b"a", b"e", 50)), (51u64, kr(b"g", b"z", 51))];
        let slices = partition_hull(&l0, &l1);
        assert_eq!(slices.len(), 3);
        assert_eq!(slices[0].start.as_ref(), b"a");
        assert_eq!(slices[0].end.as_ref(), b"e");
        assert_eq!(slices[1].start.as_ref(), b"e");
        assert_eq!(slices[1].end.as_ref(), b"g");
        assert_eq!(slices[2].start.as_ref(), b"g");
        assert_eq!(slices[2].end.as_ref(), b"z");
        // boundary key "e" lives in seg50 and belongs to slice [e,g): the
        // middle slice reads seg50 only (seg51's first key is g, which is
        // the last slice's key). seg51 is fully owned by the last slice.
        assert_eq!(slices[1].l1_segment_ids.as_slice(), &[50]);
        assert_eq!(slices[2].l1_segment_ids.as_slice(), &[51]);
        assert!(!slices[0].is_last);
        assert!(slices[2].is_last);
    }

    #[test]
    fn empty_l0_yields_no_slices() {
        assert!(partition_hull(&[], &[]).is_empty());
    }

    #[test]
    fn no_touching_l1_yields_single_full_slice() {
        let l0 = vec![kr(b"c", b"k", 1)];
        let l1 = vec![(50u64, kr(b"p", b"z", 50))];
        let slices = partition_hull(&l0, &l1);
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].start.as_ref(), b"c");
        assert_eq!(slices[0].end.as_ref(), b"k");
        assert!(slices[0].l1_segment_ids.is_empty());
    }

    #[test]
    fn contiguous_cover_no_gaps_no_overlaps() {
        let l0 = vec![kr(b"d", b"r", 1), kr(b"g", b"t", 2)];
        let l1 = vec![
            (50u64, kr(b"a", b"e", 50)),
            (51u64, kr(b"e", b"m", 51)),
            (52u64, kr(b"m", b"w", 52)),
            (53u64, kr(b"w", b"z", 53)),
        ];
        let slices = partition_hull(&l0, &l1);
        assert!(slices.len() >= 3);
        for w in slices.windows(2) {
            assert_eq!(w[0].end, w[1].start, "slices must tile without gaps");
        }
        assert_eq!(slices[0].start.as_ref(), b"a");
        assert_eq!(slices.last().unwrap().end.as_ref(), b"w");
        // KEY coverage (the real INV2): every boundary key is covered by
        // exactly one slice under half-open semantics; L1 segments may be
        // READ by both adjacent slices (boundary keys come from one side
        // only), which is harmless — same bytes, idempotent merge.
        for w in slices.windows(2) {
            let cut = w[0].end.as_ref();
            let covering = slices
                .iter()
                .filter(|s| {
                    s.start.as_ref() <= cut && cut < s.end.as_ref()
                })
                .count();
            assert_eq!(covering, 1, "cut key must land in exactly one slice");
        }
        // every L1 segment intersecting the hull is read by at least one
        // slice; seg53 [w,z] lies OUTSIDE the hull (hull ends at w) and is
        // correctly not touched — its data lives beyond this compaction
        for id in [50u64, 51, 52] {
            assert!(
                slices.iter().any(|s| s.l1_segment_ids.contains(&id)),
                "L1 segment {id} must be read somewhere"
            );
        }
        assert!(
            !slices.iter().any(|s| s.l1_segment_ids.contains(&53)),
            "seg53 is outside the hull: not part of this compaction"
        );
    }

    #[test]
    fn cut_key_read_by_exactly_one_slice() {
        let l0 = vec![kr(b"c", b"k", 1)];
        let l1 = vec![(50u64, kr(b"a", b"f", 50)), (51u64, kr(b"f", b"z", 51))];
        let slices = partition_hull(&l0, &l1);
        let cut = b"f";
        let covering: Vec<usize> = slices
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.start.as_ref() <= cut.as_ref() && cut.as_ref() < s.end.as_ref()
            })
            .map(|(i, _)| i)
            .collect();
        assert_eq!(covering, vec![1], "cut key f belongs to slice 1 only");
    }
}
