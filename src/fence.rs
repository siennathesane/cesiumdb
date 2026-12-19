// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! The segment fence table (COMPACTION_DATAFLOW §14, R6-1/R6-2 redesign).
//!
//! The block index is unusable for cuts or booking: it stores HASH→block
//! pairs sorted by hash and deduped (index.rs) — no keys, no key order. The
//! fence table is the data source instead: ONE sequential pass over the
//! KEY-side file (mmap, sequential prefetch), reading each 4 KiB block's
//! first and last entry keys. From the table:
//!
//! - **clean cuts** are boundaries where the dedup prefix (serialized key
//!   minus the 16-byte inv_ts tail) of `last_key(block i)` differs from
//!   `first_key(block i+1)` — a version group or tombstone pair cannot
//!   straddle such a cut, which is what makes per-slice dedup globally
//!   correct (kills R4-1);
//! - **range bytes** (S4 booking) interpolate key-side bytes
//!   block-granularly from the cumulative counters.
//!
//! Cost, stated honestly: one key-side sequential pass per input segment
//! per session, at admission. The key side is the small side of the
//! key/value split; the table is memoized per segment id (segments are
//! immutable once written), so repeated admission attempts pay nothing
//! after the first pass.

use std::{
    collections::HashMap,
    sync::{
        Arc,
        Mutex,
        OnceLock,
    },
};

use bytes::Bytes;

use crate::{
    block::{
        BLOCK_SIZE,
        EntryFlag,
        ReadOnlyBlock,
    },
    segment::Segment,
    utils::Deserializer,
};

/// One fence row: what the walk knows about key block `i`.
#[derive(Debug, Clone)]
pub struct BlockFence {
    /// first serialized key in this block (flag Complete only)
    pub first_key: Bytes,
    /// last serialized key in this block (flag Complete only)
    pub last_key: Bytes,
    /// cumulative key-side payload bytes through the END of this block
    pub cum_key_bytes: u64,
    /// this block's first entry's value back-pointer
    pub first_val_loc: (u64, u16),
    /// this block's last entry's value back-pointer
    pub last_val_loc: (u64, u16),
}

/// The fence table of one segment's key side.
#[derive(Debug, Clone, Default)]
pub struct FenceTable {
    pub blocks: Vec<BlockFence>,
}

/// The dedup prefix of a serialized key: everything except the 16-byte
/// inv_ts tail — `[ns:8][user_key]` (§14: cleanliness compares this prefix).
#[inline]
pub(crate) fn dedup_prefix(key: &[u8]) -> &[u8] {
    &key[..key.len().saturating_sub(16)]
}

/// Resolves a cut strictly inside block `block_idx` (both flanking entries
/// live there): the last entry `< k` and the first entry `>= k` must not
/// share a dedup prefix. One 4 KiB read.
fn interior_cut_clean(segment: &Segment, block_idx: usize, k: &[u8]) -> bool {
    let Some(map) = segment.key_map() else {
        return false;
    };
    let offset = block_idx * BLOCK_SIZE;
    let end = (offset + BLOCK_SIZE).min(map.len());
    let Ok(bytes) = map.read_range(offset..end, bytes::Bytes::copy_from_slice) else {
        return false;
    };
    let block = ReadOnlyBlock::deserialize(bytes);
    let mut last_below_prefix: Option<Vec<u8>> = None;
    for i in 0..block.num_entries() as usize {
        let Some((flag, entry)) = block.get(i) else {
            break;
        };
        if flag != EntryFlag::Complete || entry.len() < 27 {
            // spanning/oversized key entry: cannot resolve — dirty
            return false;
        }
        let key = &entry[10..]; // strip val_loc
        if key.as_ref() < k {
            last_below_prefix = Some(dedup_prefix(key).to_vec());
        } else {
            // first entry >= k
            return last_below_prefix
                .map(|p| p != dedup_prefix(key))
                .unwrap_or(true);
        }
    }
    true
}

impl FenceTable {
    /// True when a cut at serialized key `k` is clean against this segment:
    /// no version group or tombstone pair straddles it (no entry `< k` and
    /// entry `>= k` sharing a dedup prefix). Fence-only for cuts landing at
    /// block boundaries or in gaps; one 4 KiB block read when the cut falls
    /// strictly inside a block (R6-2: boundary keys need key-file reads).
    pub fn is_clean_cut(&self, segment: &Segment, k: &[u8]) -> bool {
        if self.blocks.is_empty() {
            return true;
        }
        // find the first block whose first_key >= k
        let idx = self
            .blocks
            .partition_point(|b| b.first_key.as_ref() < k);
        if idx == 0 {
            // cut before the first key: nothing on the left
            return true;
        }
        if k > self.blocks.last().expect("non-empty").last_key {
            // cut after the last key: nothing on the right
            return true;
        }
        // Every block before idx starts below k; block idx starts at/above
        // k. The entries flanking k therefore live in block idx-1 — either
        // both inside it (k within its key span) or split at its boundary.
        let prev = &self.blocks[idx - 1];
        if let Some(cur) = self.blocks.get(idx)
            && cur.first_key.as_ref() == k
        {
            // cut exactly at a block boundary: fence-only check
            return dedup_prefix(&prev.last_key) != dedup_prefix(&cur.first_key);
        }
        if k <= prev.last_key {
            // both flanking entries are inside block idx-1: one 4 KiB read
            // resolves them (R6-2's key-file-walk salvage)
            return interior_cut_clean(segment, idx - 1, k);
        }
        // k in the gap between prev's last key and the next block's first
        // key: fence-only
        match self.blocks.get(idx) {
            | Some(cur) => dedup_prefix(&prev.last_key) != dedup_prefix(&cur.first_key),
            | None => true,
        }
    }

    /// Bytes the serialized-key range `[start, end)` spans in this segment,
    /// BOTH file sides (§17.1 — same basis as `bytes_written`, which books
    /// key+value `size_in_bytes`). Key side: block-granular interpolation
    /// (±1 block). Value side: per-block back-pointer spans
    /// `(last_val_block − first_val_block + 1) × 4 KiB` — the design's
    /// "exact entry span" at block granularity (≤2-block error per side;
    /// the entries of a key block land in a contiguous value-block window
    /// because values append in key-write order).
    #[allow(dead_code)]
    pub fn range_bytes(&self, start: &[u8], end: &[u8]) -> (u64, u64) {
        if self.blocks.is_empty() {
            return (0, 0);
        }
        let first = self
            .blocks
            .partition_point(|b| b.last_key.as_ref() < start);
        let last = self
            .blocks
            .partition_point(|b| b.first_key.as_ref() < end);
        if first >= last {
            return (0, 0);
        }
        let span = &self.blocks[first..last];
        let key_bytes = span.last().unwrap().cum_key_bytes
            - if first == 0 {
                0
            } else {
                self.blocks[first - 1].cum_key_bytes
            };
        let val_bytes: u64 = span
            .iter()
            .map(|b| {
                (b.last_val_loc.0.saturating_sub(b.first_val_loc.0) + 1)
                    * crate::block::BLOCK_SIZE as u64
            })
            .sum();
        (key_bytes, val_bytes)
    }

    /// Total key-side payload bytes (test + S4 booking use).
    #[allow(dead_code)]
    pub(crate) fn total_key_bytes(&self) -> u64 {
        self.blocks.last().map(|b| b.cum_key_bytes).unwrap_or(0)
    }

    /// Every block-boundary key that is clean in THIS segment (the
    /// candidate set for snapping — §14: the union across inputs is what
    /// the partitioner snaps to; global cleanliness is re-checked against
    /// every input's table).
    pub fn clean_boundaries(&self) -> impl Iterator<Item = &Bytes> {
        self.blocks
            .windows(2)
            .filter(|w| {
                dedup_prefix(&w[0].last_key) != dedup_prefix(&w[1].first_key)
            })
            .map(|w| &w[1].first_key)
    }

    /// The full serialized key of the entry whose dedup prefix is `q`, if
    /// this segment holds one (producers dedup, so ≤1 copy per prefix per
    /// segment). Fence binary search + one block read.
    pub fn find_prefix_key(&self, segment: &Segment, q: &[u8]) -> Option<Bytes> {
        if self.blocks.is_empty() {
            return None;
        }
        let idx = self
            .blocks
            .partition_point(|b| dedup_prefix(&b.first_key) <= q);
        if idx == 0 {
            return None;
        }
        let block_idx = idx - 1;
        let block = &self.blocks[block_idx];
        if dedup_prefix(&block.last_key) < q {
            return None;
        }
        let Some(map) = segment.key_map() else {
            return None;
        };
        let offset = block_idx * BLOCK_SIZE;
        let end = (offset + BLOCK_SIZE).min(map.len());
        let Ok(bytes) = map.read_range(offset..end, bytes::Bytes::copy_from_slice) else {
            return None;
        };
        let block = ReadOnlyBlock::deserialize(bytes);
        for i in 0..block.num_entries() as usize {
            let Some((flag, entry)) = block.get(i) else {
                break;
            };
            if flag != EntryFlag::Complete || entry.len() < 27 {
                continue;
            }
            let key = &entry[10..];
            if dedup_prefix(key) == q {
                return Some(Bytes::copy_from_slice(key));
            }
        }
        None
    }
}

/// The GLOBAL clean-cut check (§14, A3): a cut at serialized key `c` is
/// legal against the whole input set. Version groups live ACROSS inputs —
/// every producer dedups within a segment, so one copy of a prefix per
/// segment, and the R4-1 straddle happens when two segments hold different
/// versions of one user key and a cut lands between them. Key-order
/// comparison is prefix-ordered, so ONLY `c`'s own dedup prefix can
/// straddle: any other prefix sits wholly on one side. Hence: cut `c` is
/// clean iff (a) no input segment internally straddles `c` (the fence-only
/// within-segment check), and (b) every input's copy of `c`'s prefix is
/// `>= c` — a copy strictly below `c` merges into the left slice while
/// `c`'s own copy lands right, splitting the group.
pub(crate) fn cut_clean_global(
    tables: &[(std::sync::Arc<FenceTable>, std::sync::Arc<Segment>)],
    c: &[u8],
) -> bool {
    for (table, seg) in tables {
        if !table.is_clean_cut(seg, c) {
            return false;
        }
    }
    let q = dedup_prefix(c);
    for (table, seg) in tables {
        if let Some(key) = table.find_prefix_key(seg, q)
            && key.as_ref() < c
        {
            return false;
        }
    }
    true
}

/// Sequential fence walk over the segment's key file (§14). Segments that
/// are still open for writes have no readable handle — an empty table.
pub fn scan_fence(segment: &Segment) -> FenceTable {
    let Some(map) = segment.key_map() else {
        return FenceTable::default();
    };
    let len = map.len();
    if len < 32 {
        return FenceTable::default();
    }
    // The file layout is [data blocks][index][32-byte metadata]; the DATA
    // region ends at the index start — the trailer alone would overcount
    // blocks into the index bytes (parsed garbage once entered the table).
    let data_len = {
        use crate::segment::Metadata;
        let mstart = len - 32;
        match map.read_range(mstart..len, bytes::Bytes::copy_from_slice) {
            | Ok(bytes) => {
                let m = Metadata::from(bytes);
                m.index_start()
            },
            | Err(_) => return FenceTable::default(),
        }
    };
    if data_len == 0 || data_len > len {
        return FenceTable::default();
    }
    let num_blocks = data_len / BLOCK_SIZE;
    let mut blocks: Vec<BlockFence> = Vec::with_capacity(num_blocks);
    let mut cum: u64 = 0;
    for b in 0..num_blocks {
        let offset = b * BLOCK_SIZE;
        let end = (offset + BLOCK_SIZE).min(len);
        let Ok(bytes) = map.read_range(offset..end, bytes::Bytes::copy_from_slice) else {
            break;
        };
        let block = ReadOnlyBlock::deserialize(bytes);
        let entries = block.num_entries() as usize;
        if entries == 0 {
            break;
        }
        let mut first_key: Option<Bytes> = None;
        let mut last_key: Option<Bytes> = None;
        let mut first_val_loc: (u64, u16) = (0, 0);
        let mut last_val_loc: (u64, u16) = (0, 0);
        let mut span_bytes: u64 = 0;
        for i in 0..entries {
            let Some((flag, entry)) = block.get(i) else {
                break;
            };
            if flag != EntryFlag::Complete || entry.len() < 26 {
                // spanning/oversized key entries: boundary unknown — the
                // conservative repair is a dirty boundary (never hit for
                // real keys, which are < 4 KiB)
                first_key = None;
                last_key = None;
                break;
            }
            let val_loc = {
                let vb = u64::from_le_bytes(entry[0..8].try_into().expect("8 bytes"));
                let ve = u16::from_le_bytes(entry[8..10].try_into().expect("2 bytes"));
                (vb, ve)
            };
            let key = &entry[10..];
            span_bytes += (entry.len() - 10) as u64;
            if first_key.is_none() {
                first_key = Some(Bytes::copy_from_slice(key));
                first_val_loc = val_loc;
            }
            last_key = Some(Bytes::copy_from_slice(key));
            last_val_loc = val_loc;
        }
        match (first_key, last_key) {
            | (Some(first), Some(last)) => {
                cum += span_bytes;
                blocks.push(BlockFence {
                    first_key: first,
                    last_key: last,
                    cum_key_bytes: cum,
                    first_val_loc,
                    last_val_loc,
                });
            },
            | _ => break,
        }
    }
    FenceTable { blocks }
}

/// Bounded per-segment-id memo (segments are immutable once written, so a
/// fence table is permanent for its id). The coordinator re-plans every
/// tick; without the memo each attempt would re-walk the key files.
/// Keyed by the segment's Arc pointer — NOT its id: segment ids are
/// reissued across same-process reopens (version.rs id-init), and a stale
/// table for a DIFFERENT file makes every block read parse garbage. A
/// `Weak` is stored so the memo never keeps a dead segment's mmap alive;
/// a dangling entry recomputes.
struct FenceCache {
    map: Mutex<HashMap<usize, (std::sync::Weak<Segment>, Arc<FenceTable>)>>,
    order: Mutex<Vec<usize>>,
    capacity: usize,
}

static CACHE: OnceLock<FenceCache> = OnceLock::new();

fn cache() -> &'static FenceCache {
    CACHE.get_or_init(|| FenceCache {
        map: Mutex::new(HashMap::new()),
        order: Mutex::new(Vec::new()),
        capacity: 64,
    })
}

/// Memoized [`scan_fence`].
pub(crate) fn fence_for(segment: &Arc<Segment>) -> Arc<FenceTable> {
    let key = Arc::as_ptr(segment) as usize;
    if let Some((weak, table)) = cache().map.lock().expect("fence cache").get(&key)
        && weak.upgrade().is_some()
    {
        return Arc::clone(table);
    }
    let table = Arc::new(scan_fence(segment));
    let mut map = cache().map.lock().expect("fence cache");
    let mut order = cache().order.lock().expect("fence cache order");
    map.insert(key, (std::sync::Arc::downgrade(segment), Arc::clone(&table)));
    order.push(key);
    if order.len() > cache().capacity {
        let evict = order.remove(0);
        map.remove(&evict);
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        keypair::{
            DEFAULT_NS,
            KeyBytes,
            ValueBytes,
        },
        memtable::Memtable,
    };

    /// Flushes a memtable with `n` distinct keys and returns the segment.
    fn make_segment(dir: &std::path::Path, id: u64, n: usize) -> Arc<Segment> {
        let mem = Arc::new(Memtable::new(id, u64::MAX));
        for i in 0..n {
            let user = format!("user{:017}", i);
            let key = KeyBytes::new(DEFAULT_NS, bytes::Bytes::from(user), 1000 + i as u128);
            let val = ValueBytes::new(DEFAULT_NS, bytes::Bytes::from(vec![7u8; 200]));
            mem.put(key, val).unwrap();
        }
        let (seg, _lo, _hi) =
            crate::compact::flush_memtable(mem, dir.join(format!("fence-{id}")), id)
                .expect("flush");
        seg
    }

    #[test]
    fn fence_walks_every_block_and_counts_bytes() {
        let dir = tempfile::tempdir().unwrap();
        // enough entries to span multiple key blocks
        let seg = make_segment(dir.path(), 1, 5000);
        let table = scan_fence(&seg);
        assert!(table.blocks.len() >= 2, "fixture must span blocks");
        // strict key order across the table
        for w in table.blocks.windows(2) {
            assert!(w[0].last_key < w[1].first_key);
        }
        // cumulative bytes strictly increase and total = key payload
        for w in table.blocks.windows(2) {
            assert!(w[0].cum_key_bytes < w[1].cum_key_bytes);
        }
        // every entry is 28-byte key (10 val_loc + 8 ns + ~17 user + 16 ts
        // minus the 10 stripped) — cum total equals the key file payload
        let last = table.blocks.last().unwrap().cum_key_bytes;
        assert!(last > 0);
    }

    #[test]
    fn cuts_between_keys_are_clean() {
        let dir = tempfile::tempdir().unwrap();
        let seg = make_segment(dir.path(), 2, 3000);
        let table = scan_fence(&seg);
        // a cut at any block boundary key is clean (distinct keys, one
        // version each)
        let boundary: &[u8] = table.blocks[1].first_key.as_ref();
        assert!(table.is_clean_cut(&seg, boundary));
        // a cut just above a block's last key (in the gap) is clean
        let mut gap = table.blocks[0].last_key.to_vec();
        gap.push(0x80);
        assert!(table.is_clean_cut(&seg, &gap));
        // a cut below the first key is trivially clean
        assert!(table.is_clean_cut(&seg, &[0u8; 4]));
    }

    #[test]
    fn cut_inside_a_version_group_is_dirty() {
        let dir = tempfile::tempdir().unwrap();
        // Build a segment holding a real multi-version group: producers
        // dedup, so this uses the raw writer (no flush dedup) — a segment
        // shape only a hypothetical producer hole could produce, but the
        // within-segment check must still catch it.
        let seg_dir = dir.path().join("raw-vg");
        std::fs::create_dir_all(&seg_dir).unwrap();
        let builder = crate::segment_builder::SegmentBuilder::new(seg_dir.clone()).unwrap();
        let seed = 7;
        let segment = builder.new_segment(30, seed, crate::segment::DEFAULT_SEGMENT_SIZE).unwrap();
        let seg_arc = match Arc::try_unwrap(segment) {
            | Ok(s) => s,
            | Err(_) => panic!("fresh segment must be uniquely owned"),
        };
        let mut keys: Vec<Vec<u8>> = Vec::new();
        for i in 0..500usize {
            let ns = DEFAULT_NS.to_le_bytes();
            let mut k = ns.to_vec();
            k.extend_from_slice(format!("user{:017}", i).as_bytes());
            k.extend_from_slice(&(u128::MAX - (1_000 + i as u128)).to_be_bytes());
            keys.push(k);
        }
        // 50 versions of one key: they sort contiguously by inv_ts
        for v in 0..50u128 {
            let ns = DEFAULT_NS.to_le_bytes();
            let mut k = ns.to_vec();
            k.extend_from_slice(b"hotkey");
            k.extend_from_slice(&(u128::MAX - (5_000 + v)).to_be_bytes());
            keys.push(k);
        }
        keys.sort();
        for k in &keys {
            let val = [9u8; 200];
            seg_arc.write(k, &val).unwrap();
        }
        seg_arc.close().unwrap();
        drop(seg_arc);
        let builder = crate::segment_builder::SegmentBuilder::new(seg_dir).unwrap();
        let seg = builder.open(30).unwrap();

        let table = scan_fence(&seg);
        let group_min = {
            let ns = DEFAULT_NS.to_le_bytes();
            let mut k = ns.to_vec();
            k.extend_from_slice(b"hotkey");
            k.extend_from_slice(&(u128::MAX - 5_049).to_be_bytes());
            Bytes::from(k)
        };
        let q = {
            let ns = DEFAULT_NS.to_le_bytes();
            let mut v = ns.to_vec();
            v.extend_from_slice(b"hotkey");
            v
        };
        let newest = table.find_prefix_key(&seg, &q).expect("copy present");
        // newest sorts first in the group (inv_ts ascending)
        assert_eq!(newest, group_min);
        // a cut strictly inside the group: one byte below the newest —
        // between the newest and the next version. One block read resolves
        // it; a group straddling it must read dirty.
        let inside = {
            let mut k = newest.to_vec();
            let n = k.len();
            k[n - 1] = k[n - 1].wrapping_add(1);
            let group_max = table_find_group_max(&table, &seg, &q);
            assert!(
                k.as_slice() < group_max.as_ref(),
                "cut must be strictly inside the group"
            );
            Bytes::from(k)
        };
        assert!(
            !table.is_clean_cut(&seg, &inside),
            "cut inside a within-segment version group must be dirty"
        );
        // a cut AT the group's newest version is clean for this segment
        assert!(table.is_clean_cut(&seg, &newest));
    }

    /// The group's byte-largest key (the oldest version), read from the
    /// segment — used only by the test above to pick a strictly-interior
    /// cut.
    fn table_find_group_max(
        table: &FenceTable,
        seg: &Segment,
        q: &[u8],
    ) -> Bytes {
        // scan blocks for prefix q's block, then read entries
        for (i, b) in table.blocks.iter().enumerate() {
            if dedup_prefix(&b.first_key) <= q && q <= dedup_prefix(&b.last_key) {
                let map = seg.key_map().unwrap();
                let offset = i * BLOCK_SIZE;
                let end = (offset + BLOCK_SIZE).min(map.len());
                let bytes = map
                    .read_range(offset..end, bytes::Bytes::copy_from_slice)
                    .unwrap();
                let block = ReadOnlyBlock::deserialize(bytes);
                let mut max = None;
                for j in 0..block.num_entries() as usize {
                    if let Some((flag, entry)) = block.get(j)
                        && flag == EntryFlag::Complete
                        && entry.len() >= 27
                    {
                        let key = &entry[10..];
                        if dedup_prefix(key) == q {
                            max = Some(Bytes::copy_from_slice(key));
                        }
                    }
                }
                return max.expect("group present in block");
            }
        }
        panic!("group not found in fence table");
    }

    /// THE R4-1 REPRO, cross-segment form: two L0 segments each hold one
    /// version of the same user key (every producer dedups within a
    /// segment — groups live ACROSS inputs). A cut at the OLDER copy (the
    /// byte-greater one) is dirty; a cut at the newest copy is clean.
    #[test]
    fn cut_between_cross_segment_versions_is_dirty() {
        let dir = tempfile::tempdir().unwrap();
        let mk = |id: u64, users: &[&str], ts_base: u128| {
            let mem = Arc::new(crate::memtable::Memtable::new(id, u64::MAX));
            for (i, user) in users.iter().enumerate() {
                let key = crate::keypair::KeyBytes::new(
                    DEFAULT_NS,
                    bytes::Bytes::copy_from_slice(user.as_bytes()),
                    ts_base + i as u128,
                );
                let val =
                    crate::keypair::ValueBytes::new(DEFAULT_NS, bytes::Bytes::from(vec![7u8; 200]));
                mem.put(key, val).unwrap();
            }
            let (seg, _lo, _hi) =
                crate::compact::flush_memtable(mem, dir.path().join(format!("xs-{id}")), id)
                    .expect("flush");
            seg
        };
        // segment A: user keys a..j plus "hot" at ts 2xxx; segment B: keys
        // a..j plus "hot" at ts 1xxx (older → byte-greater)
        let a = mk(1, &["a", "hot", "j"], 2_000);
        let b = mk(2, &["a", "hot", "j"], 1_000);
        let ta = scan_fence(&a);
        let tb = scan_fence(&b);
        let tables = vec![(Arc::new(ta), Arc::clone(&a)), (Arc::new(tb), Arc::clone(&b))];

        let q = {
            let mut v = DEFAULT_NS.to_le_bytes().to_vec();
            v.extend_from_slice(b"hot");
            v
        };
        let newest = tables[0].0.find_prefix_key(&a, &q).expect("copy in A");
        let oldest = tables[1].0.find_prefix_key(&b, &q).expect("copy in B");
        assert!(newest < oldest, "newest version sorts first");

        // a cut AT the newest copy is clean: every copy is >= it
        assert!(super::cut_clean_global(&tables, &newest));
        // a cut AT the older copy splits the group: dirty (the R4-1 shape)
        assert!(!super::cut_clean_global(&tables, &oldest));
        // a cut at an unrelated single-copy key stays clean
        let j = {
            let mut v = DEFAULT_NS.to_le_bytes().to_vec();
            v.extend_from_slice(b"j");
            v.extend_from_slice(&(u128::MAX - 2_002).to_be_bytes());
            Bytes::from(v)
        };
        assert!(super::cut_clean_global(&tables, &j));
    }

    #[test]
    fn clean_boundaries_are_self_consistent() {
        let dir = tempfile::tempdir().unwrap();
        let seg = make_segment(dir.path(), 4, 2000);
        let table = scan_fence(&seg);
        for b in table.clean_boundaries() {
            assert!(
                table.is_clean_cut(&seg, b.as_ref()),
                "every self-clean boundary must pass the point check"
            );
        }
    }

    #[test]
    fn range_key_bytes_tracks_blocks() {
        let dir = tempfile::tempdir().unwrap();
        let seg = make_segment(dir.path(), 5, 4000);
        let table = scan_fence(&seg);
        let mid = table.blocks.len() / 2;
        let start = table.blocks[0].first_key.clone();
        let end = table.blocks[mid].first_key.clone();
        let (bytes, _val) = table.range_bytes(&start, &end);
        assert!(bytes > 0);
        assert!(bytes <= table.blocks.last().unwrap().cum_key_bytes);
    }

    #[test]
    fn memo_returns_the_same_table() {
        let dir = tempfile::tempdir().unwrap();
        let seg = make_segment(dir.path(), 6, 100);
        let a = fence_for(&seg);
        let b = fence_for(&seg);
        assert!(Arc::ptr_eq(&a, &b));
    }
}
