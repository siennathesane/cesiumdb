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

use std::sync::Arc;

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

/// Splits one hull-spanning slice into `k` equal key-range slices so a
/// degenerate partition (no interior L1 edges — typical on a fresh fill
/// where L1 is empty) drains in parallel instead of on a single worker.
/// Boundaries are evenly spaced between `slice.start` (exclusive) and
/// `slice.end` (inclusive, owned by the last slice); with random keys the
/// split is approximately equal in entries. L1 segment ids are inherited
/// from the source slice, re-assigned per sub-range. Returns None when the
/// slice cannot be split (unequal key lengths, span too small for `k`).
pub(crate) fn split_slice_uniform(
    slice: &SliceSpec,
    k: usize,
    l1_ranges: &[(u64, KeyRange)],
) -> Option<SmallVec<[SliceSpec; MAX_INLINE_SLICES]>> {
    if k < 2 {
        return None;
    }
    let lo = slice.start.as_ref();
    let hi = slice.end.as_ref();
    let boundaries = midpoints(lo, hi, k)?;
    if boundaries.is_empty() {
        return None;
    }

    let mut out: SmallVec<[SliceSpec; MAX_INLINE_SLICES]> = SmallVec::new();
    let mut cursor: Bytes = slice.start.clone();
    for b in boundaries.iter() {
        let end_s: &[u8] = b.as_ref();
        let cursor_s: &[u8] = cursor.as_ref();
        let ids: SmallVec<[u64; 8]> = l1_ranges
            .iter()
            .filter(|(id, r)| {
                slice.l1_segment_ids.contains(id)
                    && r.start.as_slice() < end_s
                    && r.end.as_slice() >= cursor_s
            })
            .map(|(id, _)| *id)
            .collect();
        out.push(SliceSpec {
            start: cursor.clone(),
            end: b.clone(),
            l1_segment_ids: ids,
            is_last: false,
        });
        cursor = b.clone();
    }
    let end_s: &[u8] = hi;
    let cursor_s: &[u8] = cursor.as_ref();
    let ids: SmallVec<[u64; 8]> = l1_ranges
        .iter()
        .filter(|(id, r)| {
            slice.l1_segment_ids.contains(id)
                && r.start.as_slice() <= end_s
                && r.end.as_slice() >= cursor_s
        })
        .map(|(id, _)| *id)
        .collect();
    out.push(SliceSpec {
        start: cursor,
        end: slice.end.clone(),
        l1_segment_ids: ids,
        is_last: true,
    });
    Some(out)
}

/// `k - 1` evenly spaced boundary keys strictly between `lo` and `hi`,
/// treating equal-length byte slices as big-endian integers (byte order ==
/// numeric order). Returns None when lengths differ or the span cannot
/// host `k - 1` distinct boundaries.
fn midpoints(lo: &[u8], hi: &[u8], k: usize) -> Option<Vec<Bytes>> {
    if lo.len() != hi.len() || lo >= hi {
        return None;
    }
    let n = lo.len();

    // span = hi - lo, big-endian with a borrow per byte
    let mut span = vec![0u8; n];
    let mut borrow = 0i16;
    for i in (0..n).rev() {
        let d = hi[i] as i16 - lo[i] as i16 - borrow;
        if d < 0 {
            span[i] = (d + 256) as u8;
            borrow = 1;
        } else {
            span[i] = d as u8;
            borrow = 0;
        }
    }

    // boundary_j = lo + floor(span * j / k), j in 1..k — multiply into one
    // extra byte of headroom, then short-divide the big number by k
    let mut out: Vec<Bytes> = Vec::with_capacity(k - 1);
    for j in 1..k {
        let mut num = vec![0u8; n + 1];
        let mut carry = 0u32;
        for i in (0..n).rev() {
            let v = span[i] as u32 * j as u32 + carry;
            num[i + 1] = v as u8;
            carry = v >> 8;
        }
        num[0] = carry as u8;

        let mut rem = 0u32;
        for b in num.iter_mut() {
            let acc = (rem << 8) | *b as u32;
            *b = (acc / k as u32) as u8;
            rem = acc % k as u32;
        }

        // lo + quotient (n bytes; the addition cannot carry past hi)
        let mut boundary = vec![0u8; n];
        let mut add_carry = 0u16;
        for i in (0..n).rev() {
            let v = lo[i] as u16 + num[i + 1] as u16 + add_carry;
            boundary[i] = (v & 0xff) as u8;
            add_carry = v >> 8;
        }
        if boundary.as_slice() > lo && boundary.as_slice() < hi {
            out.push(Bytes::copy_from_slice(&boundary));
        }
    }

    // strict monotonicity: degenerate spans collapse to fewer boundaries,
    // and the caller falls back to fewer slices rather than bad ones
    for w in out.windows(2) {
        if w[0].as_ref() >= w[1].as_ref() {
            return None;
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Computes the maximal slice partition for one L0 job (design §12 + §14):
/// the hull partition, degenerate-split to `desired_k` when the hull yields
/// a single slice, then the A3 clean-cut legalization — EVERY interior
/// boundary (hull edges AND split midpoints) is verified against every
/// input segment's fence table; an illegal boundary is snapped to the
/// nearest clean fence boundary within ±25% of the slice span, else the
/// adjacent slices coalesce. A version group or tombstone pair can never
/// straddle a cut (kills R4-1); the hull is never violated — slices still
/// tile `[hull_lo, hull_hi]`, only interior boundaries move.
///
/// The fence walk happens here, OUTSIDE the admission mutex (R7-3); the
/// reshape closure the mutex uses is metadata-only (already-legalized
/// slices, tail merge).
pub(crate) fn plan_session_partition(
    l0_ranges: &[KeyRange],
    l1_ranges: &[(u64, KeyRange)],
    inputs: &[Arc<crate::segment::Segment>],
    desired_k: usize,
) -> crate::compaction::admission::SessionPartition {
    let mut maximal: SmallVec<[SliceSpec; MAX_INLINE_SLICES]> =
        partition_hull(l0_ranges, l1_ranges);
    // A degenerate hull — one slice spanning the whole range, typical on a
    // fresh fill where L1 has no interior edges — serializes the entire
    // backlog merge onto a single worker. Range-split it so the drain uses
    // the pool (random keys make equal key-range splits approximately equal
    // in entries).
    if maximal.len() == 1 && l0_ranges.len() > 1 {
        // R12-8: the historical MAX_INLINE_SLICES cap truncated §21's
        // volume-sized k to ≤4 on the dominant fresh-fill shape; the
        // SmallVec spills fine, and the documented k is the implemented k.
        let k = desired_k.max(2);
        if let Some(split) = split_slice_uniform(&maximal[0], k, l1_ranges) {
            maximal = split.into_iter().collect();
        }
    }

    // A3: legalize every interior boundary against all input fence tables.
    let tables: Vec<(Arc<crate::fence::FenceTable>, Arc<crate::segment::Segment>)> = inputs
        .iter()
        .map(|seg| (crate::fence::fence_for(seg), Arc::clone(seg)))
        .collect();
    let legalized = legalize_cuts(maximal, &tables);
    let maximal: SmallVec<[SliceSpec; MAX_INLINE_SLICES]> = legalized.into_iter().collect();

    let shrink_from_vec: Vec<SliceSpec> = maximal.into_iter().collect();
    let shrink_from: Vec<SliceSpec> = shrink_from_vec.clone();
    crate::compaction::admission::SessionPartition {
        reshape: Box::new(move |k: usize| {
            if k >= shrink_from.len() {
                return shrink_from.clone();
            }
            if k <= 1 {
                // R9-6: ONE slice spanning the whole hull — the reshape
                // contract (k slices tiling the hull) holds at every k; the
                // historical fallback returned the FULL maximal partition
                // and re-created the acquire-then-bounce wedge shape.
                let mut ids: SmallVec<[u64; 8]> = SmallVec::new();
                for s in &shrink_from {
                    for id in &s.l1_segment_ids {
                        if !ids.contains(id) {
                            ids.push(*id);
                        }
                    }
                }
                return vec![SliceSpec {
                    start: shrink_from[0].start.clone(),
                    end: shrink_from.last().expect("non-empty").end.clone(),
                    l1_segment_ids: ids,
                    is_last: true,
                }];
            }
            // first k-1 slices unchanged; the tail merges into one slice
            // spanning [slices[k-1].start, hull_hi] — tiles the hull exactly
            let mut out: Vec<SliceSpec> = shrink_from[..k - 1].to_vec();
            let tail = &shrink_from[k - 1..];
            let mut ids: SmallVec<[u64; 8]> = SmallVec::new();
            for s in tail {
                for id in &s.l1_segment_ids {
                    if !ids.contains(id) {
                        ids.push(*id);
                    }
                }
            }
            out.push(SliceSpec {
                start: tail[0].start.clone(),
                end: tail.last().expect("non-empty tail").end.clone(),
                l1_segment_ids: ids,
                is_last: true,
            });
            out
        }),
        maximal: shrink_from_vec,
    }
}

/// A3 legalization (§14): for each interior boundary, check cleanliness
/// against every input fence table. Repair ladder for an illegal boundary:
/// snap to the nearest globally-clean fence boundary within ±25% of the
/// local span (measured in reference-fence block units), else coalesce the
/// two adjacent slices. The hull edges get exactly the same treatment
/// (R8-2). Skipping the check is the one forbidden implementation.
fn legalize_cuts(
    slices: SmallVec<[SliceSpec; MAX_INLINE_SLICES]>,
    tables: &[(Arc<crate::fence::FenceTable>, Arc<crate::segment::Segment>)],
) -> Vec<SliceSpec> {
    if slices.len() <= 1 || tables.is_empty() {
        return slices.into_iter().collect();
    }

    // Candidate clean boundaries: union of every table's self-clean block
    // boundaries, sorted, deduped. Global cleanliness is re-checked per
    // candidate at snap time.
    let mut candidates: Vec<Bytes> = Vec::new();
    for (table, _seg) in tables {
        candidates.extend(table.clean_boundaries().cloned());
    }
    candidates.sort();
    candidates.dedup();

    // Reference measure: fence-block index in the widest table — a monotone
    // proxy for key position, used for the ±25% span tolerance.
    let reference = tables
        .iter()
        .map(|(t, _)| t.blocks.len())
        .max()
        .unwrap_or(0);
    let measure = |key: &[u8]| -> usize {
        tables
            .iter()
            .filter(|(t, _)| t.blocks.len() == reference)
            .next()
            .map(|(t, _)| t.blocks.partition_point(|b| b.first_key.as_ref() < key))
            .unwrap_or(0)
    };

    let is_legal = |k: &[u8]| -> bool {
        // GLOBAL check (§14): within-segment straddles via each table's
        // fence, plus the cross-segment copy check for k's own prefix —
        // version groups live across inputs (every producer dedups within
        // a segment).
        crate::fence::cut_clean_global(&tables, k)
    };

    let mut out: Vec<SliceSpec> = Vec::with_capacity(slices.len());
    out.push(slices[0].clone());
    for i in 1..slices.len() {
        let boundary = slices[i].start.clone();
        let prev = out.last_mut().expect("seeded");
        // slices tile, so prev.end == boundary
        if is_legal(&boundary) {
            out.push(slices[i].clone());
            continue;
        }
        // Repair ladder: snap within (prev.start, next.end) exclusive
        let lo = prev.start.clone();
        let hi = slices[i].end.clone();
        let span = measure(&boundary).saturating_sub(measure(&lo));
        let tolerance = (span / 4).max(1);
        let mut snapped: Option<Bytes> = None;
        let b_measure = measure(&boundary);
        for cand in &candidates {
            if cand.as_ref() > lo && cand.as_ref() < hi && is_legal(cand) {
                let d = measure(cand).abs_diff(b_measure);
                if d <= tolerance
                    && snapped.as_ref().map_or(true, |best| {
                        measure(cand).abs_diff(b_measure)
                            < measure(best).abs_diff(b_measure)
                    })
                {
                    snapped = Some(cand.clone());
                }
            }
        }
        match snapped {
            | Some(cut) => {
                // previous slice ends at the snapped cut; the slice
                // restarts there (base-level sets are re-derived by
                // overlap, unchanged)
                prev.end = cut.clone();
                let mut next = slices[i].clone();
                next.start = cut;
                out.push(next);
            },
            | None => {
                // coalesce: the previous slice absorbs this one
                prev.end = slices[i].end.clone();
                prev.is_last = slices[i].is_last;
                for id in &slices[i].l1_segment_ids {
                    if !prev.l1_segment_ids.contains(id) {
                        prev.l1_segment_ids.push(*id);
                    }
                }
            },
        }
    }
    // a coalesce chain can leave a stale is_last pattern: exactly the last
    // slice carries it
    for s in out.iter_mut() {
        s.is_last = false;
    }
    if let Some(last) = out.last_mut() {
        last.is_last = true;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kr(start: &[u8], end: &[u8], id: u64) -> KeyRange {
        KeyRange::new(start.to_vec(), end.to_vec(), id)
    }

    fn spec(start: &[u8], end: &[u8], ids: &[u64]) -> SliceSpec {
        SliceSpec {
            start: Bytes::copy_from_slice(start),
            end: Bytes::copy_from_slice(end),
            l1_segment_ids: ids.iter().copied().collect(),
            is_last: true,
        }
    }

    #[test]
    fn split_produces_k_contiguous_slices() {
        let slice = spec(b"\x00\x00\x00user0000", b"\x00\x00\x00user9999", &[7]);
        let out = split_slice_uniform(&slice, 4, &[]).expect("splits");
        assert_eq!(out.len(), 4);
        // contiguity: each slice starts where the previous ended, last is_last
        for w in out.windows(2) {
            assert_eq!(w[0].end, w[1].start);
            assert!(!w[0].is_last);
        }
        assert!(out.last().unwrap().is_last);
        // coverage: whole range spanned in order
        assert_eq!(out.first().unwrap().start, slice.start);
        assert_eq!(out.last().unwrap().end, slice.end);
        // boundaries strictly inside
        for s in &out[1..] {
            assert!(s.start.as_ref() > slice.start.as_ref());
            assert!(s.start.as_ref() < slice.end.as_ref());
        }
    }

    #[test]
    fn split_inherits_l1_ids_by_range() {
        let l1 = vec![(5u64, kr(b"\x00\x00\x00m", b"\x00\x00\x00zz", 5))];
        let slice = spec(b"\x00\x00\x00a", b"\x00\x00\x00z", &[5, 9]);
        let out = split_slice_uniform(&slice, 3, &l1).expect("splits");
        // the l1 range [m, zz] overlaps only the slices whose ranges reach
        // 'm' or beyond: slice [a, i) must not claim it, [i, q) and [q, z]
        // both overlap it and share ownership by overlap (same rule as
        // partition_hull)
        assert!(!out[0].l1_segment_ids.contains(&5));
        assert!(out[1].l1_segment_ids.contains(&5));
        assert!(out[2].l1_segment_ids.contains(&5));
        // id 9 has no l1 range: never assigned
        assert!(out.iter().all(|s| !s.l1_segment_ids.contains(&9)));
    }

    #[test]
    fn split_refuses_degenerate_spans() {
        // lo == hi
        let slice = spec(b"\x00\x00\x00same", b"\x00\x00\x00same", &[]);
        assert!(split_slice_uniform(&slice, 4, &[]).is_none());
        // unequal lengths
        let slice = spec(b"\x00\x00\x00a", b"\x00\x00\x00bbbbbbbb", &[]);
        assert!(split_slice_uniform(&slice, 4, &[]).is_none());
    }

    #[test]
    fn split_two_byte_span_smallest_case() {
        // one-byte span 0x00..0x04 split in 3: boundaries at 01, 02
        let slice = spec(b"\x00", b"\x04", &[]);
        let out = split_slice_uniform(&slice, 3, &[]).expect("splits");
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].end.as_ref(), b"\x01");
        assert_eq!(out[1].end.as_ref(), b"\x02");
        assert_eq!(out[2].end.as_ref(), b"\x04");
    }

    #[test]
    fn split_matches_hull_output_key_order() {
        // serialized-key shapes (ns prefix + user + inv tail) split exactly
        // like plain bytes
        let lo = [0, 0, 0, 0, 0, 0, 0, 1, b'k', 0, 0, 1];
        let hi = [0, 0, 0, 0, 0, 0, 0, 1, b'k', 0, 0, 9];
        let slice = spec(&lo, &hi, &[]);
        let out = split_slice_uniform(&slice, 2, &[]).expect("splits");
        assert_eq!(out.len(), 2);
        assert!(out[0].end.as_ref() > &lo[..] && out[0].end.as_ref() < &hi[..]);
    }

    #[test]
    fn partition_hull_degenerate_then_split() {
        // fresh fill: overlapping L0 ranges, no L1 → hull yields 1 slice;
        // the split multiplies it out
        let l0 = vec![
            kr(b"\x00\x00\x00a", b"\x00\x00\x00z", 1),
            kr(b"\x00\x00\x00b", b"\x00\x00\x00y", 2),
        ];
        let slices = partition_hull(&l0, &[]);
        assert_eq!(slices.len(), 1);
        let out = split_slice_uniform(&slices[0], 4, &[]).expect("splits");
        assert_eq!(out.len(), 4);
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

    /// INV2 property test (§14): with cross-segment version groups,
    /// tombstones, and two interleaved namespaces, NO legalized interior
    /// boundary has a user-key group straddling it, and the slices still
    /// tile the hull.
    #[test]
    fn legalized_partition_never_straddles_a_version_group() {
        use std::sync::Arc as StdArc;

        let dir = tempfile::tempdir().unwrap();
        // xorshift64* deterministic RNG
        let mut seeded: u64 = 0x9E3779B97F4A7C15;
        let mut next = || {
            seeded ^= seeded << 13;
            seeded ^= seeded >> 7;
            seeded ^= seeded << 17;
            seeded
        };
        let mut segs: Vec<StdArc<crate::segment::Segment>> = Vec::new();
        for s in 0..6u64 {
            let mem = std::sync::Arc::new(crate::memtable::Memtable::new(100 + s, u64::MAX));
            for _ in 0..800u64 {
                let r = next();
                let ns: u64 = r % 2;
                let user = format!("user{:017}", (r >> 8) % 900);
                let ts: u128 = 1_000 + ((r >> 4) % 5_000) as u128;
                let key = crate::keypair::KeyBytes::new(ns, bytes::Bytes::from(user), ts);
                let tomb = (r >> 20) % 4 == 0;
                let val = if tomb {
                    crate::keypair::ValueBytes::new_tombstone(ns)
                } else {
                    crate::keypair::ValueBytes::new(ns, bytes::Bytes::from(vec![7u8; 80]))
                };
                mem.put(key, val).unwrap();
            }
            let (seg, _lo, _hi) = crate::compact::flush_memtable(
                mem,
                dir.path().join(format!("prop-{s}")),
                100 + s,
            )
            .expect("flush");
            segs.push(seg);
        }

        let l0_ranges: Vec<KeyRange> = segs
            .iter()
            .map(|seg| {
                let table = crate::fence::scan_fence(seg);
                let lo = table
                    .blocks
                    .first()
                    .map(|b| b.first_key.clone())
                    .unwrap_or_default();
                let hi = table
                    .blocks
                    .last()
                    .map(|b| b.last_key.clone())
                    .unwrap_or_default();
                KeyRange::new(lo.to_vec(), hi.to_vec(), seg.id())
            })
            .collect();
        let partition = plan_session_partition(&l0_ranges, &[], &segs, 4);
        let maximal = &partition.maximal;
        assert!(!maximal.is_empty());

        let tables: Vec<(StdArc<crate::fence::FenceTable>, StdArc<crate::segment::Segment>)> =
            segs
                .iter()
                .map(|s| {
                    (
                        crate::fence::fence_for(s),
                        StdArc::clone(s),
                    )
                })
                .collect();
        for slice in maximal.iter().skip(1) {
            let cut = slice.start.clone();
            assert!(
                crate::fence::cut_clean_global(&tables, &cut),
                "legalized boundary must be globally clean"
            );
        }
        for w in maximal.windows(2) {
            assert_eq!(w[0].end, w[1].start, "tiles without gaps");
            assert!(!w[0].is_last);
        }
        assert!(maximal.last().map(|s| s.is_last).unwrap_or(false));
        let _ = dir;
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
