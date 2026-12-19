// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Arena-backed concurrent insert-only skiplist for the memtable
//! (design: docs/ARENA_SKIPLIST_DESIGN.md).
//!
//! A put writes its serialized key and value into a bump arena — zero heap
//! allocations in steady state: chunks are preallocated, and reserved space
//! is owned exclusively by the reserving writer until the node is
//! published. After the node is fully written (header, tower, key, value)
//! it is spliced into a fixed-height tower with CAS; entries are never
//! removed (dedup happens at flush; the whole memtable is dropped after),
//! so the insert-only splice converges without a deletion protocol
//! (Pugh-style insert-only skiplist).
//!
//! Node layout inside the arena:
//!
//! ```text
//! [header: key_len u32 | val_len u32 | height u32]   12 B
//! [tower: next u32 × height]                          4 B per level
//! [key: u8 × key_len]                                 [ns:8][user][inv_ts:16 BE]
//! [value: u8 × val_len]                               [ns:8][tomb:1][value]
//! ```
//!
//! Tower links are u32 node indices — `(chunk:12) << 20 | (offset:20)`,
//! NIL = u32::MAX. Level 0 is the sorted entry list; higher levels are
//! express lanes.

use std::{
    alloc::{
        Layout,
        alloc,
        dealloc,
    },
    array::from_fn,
    cell::Cell,
    collections::Bound,
    hash::{
        BuildHasher,
        Hasher,
        RandomState,
    },
    ptr::{
        self,
        NonNull,
        null_mut,
    },
    slice::{
        from_raw_parts,
        from_raw_parts_mut,
    },
    sync::{
        Arc,
        atomic::{
            AtomicPtr,
            AtomicU32,
            AtomicU64,
            Ordering,
        },
    },
};

use bytes::Bytes;
use tracing::error;

use crate::{
    encoding::keypair::{
        KeyBytes,
        ValueBytes,
    },
    infra::utils::Deserializer,
};

/// Skiplist tower height cap.
pub(crate) const MAX_HEIGHT: usize = 16;
/// One MiB per arena chunk; node offsets pack into 20 bits.
const CHUNK_SIZE: usize = 1 << 20;
const OFFSET_BITS: u32 = 20;
const OFFSET_MASK: u32 = (1 << OFFSET_BITS) - 1;
const NIL: u32 = u32::MAX;
/// key_len u32 + val_len u32 + height u32.
const HEADER_SIZE: usize = 12;

/// A raw arena chunk. Never moved while any reference to it exists; node
/// bytes inside it are immutable once published.
struct Chunk {
    mem: ptr::NonNull<u8>,
    size: usize,
}

// SAFETY: `Chunk` exclusively owns its raw allocation (`mem`/`size`); the
// pointer is never dereferenced to mutate the struct, so moving a `Chunk` to
// another thread cannot outlive or dangle the allocation it owns.
unsafe impl Send for Chunk {}
// SAFETY: `&Chunk` exposes no interior mutability — `mem`/`size` are fixed at
// construction — so sharing it only shares the allocation, whose bytes the
// arena touches solely under its atomics / immutable-after-publish discipline
// (see the note above `ArenaMap::atomic_at`).
unsafe impl Sync for Chunk {}

impl Chunk {
    fn new(size: usize) -> Self {
        let layout = match Layout::from_size_align(size, 64) {
            | Ok(l) => l,
            | Err(_) => panic!("arena chunk layout invalid: size={size}"),
        };
        // SAFETY: size is nonzero.
        let ptr = unsafe { alloc(layout) };
        let mem = match NonNull::new(ptr) {
            | Some(p) => p,
            | None => panic!("arena chunk allocation failed"),
        };
        Chunk { mem, size }
    }

    fn as_ptr(&self) -> *mut u8 {
        self.mem.as_ptr()
    }
}

impl Drop for Chunk {
    fn drop(&mut self) {
        // SAFETY: allocated with this exact layout in `Chunk::new`.
        unsafe {
            dealloc(
                self.mem.as_ptr(),
                Layout::from_size_align_unchecked(self.size, 64),
            );
        }
    }
}
/// Owner handle so arena bytes can back a zero-copy [`bytes::Bytes`] value
/// (memtable reads slice straight out of the chunk, and an outstanding
/// `Bytes` pins its chunk even if the memtable is swapped out and dropped).
#[derive(Clone)]
struct ChunkOwner(Arc<Chunk>);

impl AsRef<[u8]> for ChunkOwner {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: the chunk buffer is `self.0.size` allocated bytes, alive
        // as long as this owner's Arc holds the chunk. (Chunk::as_ptr
        // resolves here and returns the buffer pointer, not a struct ptr.)
        unsafe { from_raw_parts(self.0.as_ptr(), self.0.size) }
    }
}

/// One published skiplist node.
pub(crate) struct ArenaMap {
    head: [AtomicU32; MAX_HEIGHT],
    chunks: Box<[AtomicPtr<Chunk>]>,
    bump: AtomicU64,
    len: AtomicU64,
    chunk_size: usize,
}

// SAFETY: every field is either an atomic or fixed at construction; the raw
// chunk pointers are only dereferenced under the arena's discipline — node
// bytes are written exclusively before the publishing CAS and never mutated
// after publication — and chunk memory outlives every pointer because the
// map's master Arc reference is only released in `Drop`, while outstanding
// `ChunkOwner`s pin their chunks beyond that. Moving the map between threads
// therefore cannot race or dangle.
unsafe impl Send for ArenaMap {}
// SAFETY: shared use across threads goes through atomics (tower slots, bump
// counter, chunk slots) and reads only immutable-after-publish node bytes, so
// `&ArenaMap` never races on non-atomic memory.
unsafe impl Sync for ArenaMap {}

fn node_idx(chunk: usize, off: usize) -> u32 {
    ((chunk << OFFSET_BITS) | off) as u32
}

impl ArenaMap {
    /// `chunk_size` and `max_chunks` bound the arena; exceeding them fails
    /// the insert (treat as memtable-full). Tests pass tiny chunk sizes to
    /// torture chunk boundaries.
    pub fn new(chunk_size: usize, max_chunks: usize) -> Self {
        assert!(
            chunk_size <= 1 << OFFSET_BITS,
            "chunk_size must fit the 20-bit node offset"
        );
        assert!(
            max_chunks <= 1 << (32 - OFFSET_BITS),
            "chunk count must fit the 12-bit node index"
        );
        let slots: Box<[AtomicPtr<Chunk>]> = (0..max_chunks)
            .map(|_| AtomicPtr::new(null_mut()))
            .collect();
        ArenaMap {
            head: from_fn(|_| AtomicU32::new(NIL)),
            chunks: slots,
            bump: AtomicU64::new(0),
            len: AtomicU64::new(0),
            chunk_size,
        }
    }

    pub fn len(&self) -> u64 {
        self.len.load(Ordering::Relaxed)
    }

    // -- chunk management --

    fn install_chunk_if_absent(&self, chunk_idx: usize) {
        // SAFETY: `chunk_idx < self.chunks.len()` — callers never hand out
        // an index beyond the installed slot count.
        if !self.chunks[chunk_idx].load(Ordering::Acquire).is_null() {
            return;
        }
        // Chunks are Arc-pinned (see `node_bytes`): the map holds the master
        // reference, and outstanding arena-backed `Bytes` hold clones that
        // keep a chunk alive even past this map's drop.
        let fresh = Arc::into_raw(Arc::new(Chunk::new(self.chunk_size))) as *mut Chunk;
        // Two racing installers: the CAS loser drops its chunk and uses the
        // winner's (chunks are interchangeable zeroed buffers; the bump
        // pointer decides who owns which byte range).
        if self.chunks[chunk_idx]
            .compare_exchange(null_mut(), fresh, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            // SAFETY: we created `fresh` and it was never published.
            drop(unsafe { Arc::from_raw(fresh) });
        }
    }

    // SAFETY: `chunk_idx < self.chunks.len()` must hold.
    unsafe fn chunk_ptr(&self, chunk_idx: usize) -> *mut Chunk {
        self.chunks[chunk_idx].load(Ordering::Acquire)
    }

    // SAFETY: `idx` refers to a published node.
    unsafe fn node_base(&self, idx: u32) -> *mut u8 {
        let chunk = (idx >> OFFSET_BITS) as usize;
        let off = (idx & OFFSET_MASK) as usize;
        // SAFETY: within the installed chunk buffer.
        unsafe { (*self.chunk_ptr(chunk)).as_ptr().add(off) }
    }

    // -- node field access --
    //
    // Header and tower fields go through atomics: tower slots are concurrent
    // CAS targets during splice, and header fields are read by racing readers
    // the moment a node becomes reachable. Key/value bytes are read plainly —
    // they are written once before the publishing CAS, and readers only reach
    // a node through an Acquire load of that CAS.

    // SAFETY: `off` must land on a 4-byte-aligned header/tower field.
    unsafe fn atomic_at(&self, idx: u32, off: usize) -> &AtomicU32 {
        // SAFETY: node base is 8-byte aligned, so aligned offsets stay valid.
        unsafe { &*(self.node_base(idx).add(off) as *const AtomicU32) }
    }

    fn key_len_of(&self, idx: u32) -> usize {
        // SAFETY: header field 0.
        unsafe { self.atomic_at(idx, 0).load(Ordering::Relaxed) as usize }
    }

    fn val_len_of(&self, idx: u32) -> usize {
        // SAFETY: header field 1.
        unsafe { self.atomic_at(idx, 4).load(Ordering::Relaxed) as usize }
    }

    fn height_of(&self, idx: u32) -> usize {
        // SAFETY: header field 2.
        unsafe { self.atomic_at(idx, 8).load(Ordering::Relaxed) as usize }
    }

    /// Byte offset of the node's value region (key region starts right
    /// after the tower).
    fn val_off(&self, idx: u32) -> usize {
        HEADER_SIZE + 4 * self.height_of(idx) + self.key_len_of(idx)
    }

    fn key_slice(&self, idx: u32) -> &[u8] {
        let key_len = self.key_len_of(idx);
        let height = self.height_of(idx);
        // SAFETY: within the published node's key region.
        unsafe { from_raw_parts(self.node_base(idx).add(HEADER_SIZE + 4 * height), key_len) }
    }

    fn next_of(&self, idx: u32, level: usize) -> u32 {
        // SAFETY: tower slot; Acquire so a freshly spliced node's bytes are
        // visible to whoever walks onto it.
        unsafe {
            self.atomic_at(idx, HEADER_SIZE + 4 * level)
                .load(Ordering::Acquire)
        }
    }

    fn set_next(&self, idx: u32, level: usize, next: u32) {
        // SAFETY: tower slot.
        unsafe {
            self.atomic_at(idx, HEADER_SIZE + 4 * level)
                .store(next, Ordering::Release)
        }
    }

    fn cas_next(&self, idx: u32, level: usize, from: u32, to: u32) -> bool {
        // SAFETY: tower slot.
        unsafe {
            self.atomic_at(idx, HEADER_SIZE + 4 * level)
                .compare_exchange(from, to, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        }
    }
}

/// Raised when a put cannot fit in the arena's chunk budget; the memtable
/// maps this onto memtable-full.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ArenaFull;

/// Node reservations are 8-byte aligned so tower `AtomicU32`s stay aligned.
const NODE_ALIGN: usize = 8;

impl ArenaMap {
    /// Arena sized for a memtable budget: 1 MiB chunks, one slot per chunk
    /// plus slack for per-node header/tower overhead. The slot count is
    /// capped so absurd budgets (`u64::MAX`) keep the table small — the
    /// memtable's own size cap triggers a swap long before the arena fills.
    pub fn with_budget(max_bytes: u64) -> Self {
        let chunks = ((max_bytes / CHUNK_SIZE as u64) as usize).clamp(1, (1 << 12) - 2) + 2;
        Self::new(CHUNK_SIZE, chunks)
    }

    #[cfg(test)]
    fn installed_chunks(&self) -> usize {
        self.chunks
            .iter()
            .filter(|c| !c.load(Ordering::Relaxed).is_null())
            .count()
    }

    // -- reservation --

    /// Reserves `total` (8-aligned) bytes inside a single chunk — nodes never
    /// span chunks — and returns the packed node index. The bump counter
    /// packs `(chunk: u32) << 32 | offset: u32`; an exhausted chunk is
    /// skipped by CASing the counter to the next chunk base, so both fields
    /// only ever advance.
    fn reserve(&self, total: usize) -> Result<u32, ArenaFull> {
        debug_assert!(total.is_multiple_of(NODE_ALIGN));
        if total > self.chunk_size {
            error!(
                total,
                chunk_size = self.chunk_size,
                "arena reservation exceeds a single chunk; put fails as arena-full"
            );
            return Err(ArenaFull);
        }
        loop {
            let bump = self.bump.load(Ordering::Relaxed);
            let chunk = (bump >> 32) as usize;
            let off = (bump & u32::MAX as u64) as usize;
            if chunk >= self.chunks.len() {
                error!(
                    chunk,
                    chunks = self.chunks.len(),
                    "arena chunk budget exhausted; put fails as arena-full"
                );
                return Err(ArenaFull);
            }
            let (target, skipped) = if off + total > self.chunk_size {
                // chunk exhausted: move the base to the next chunk
                ((chunk as u64 + 1) << 32, true)
            } else {
                (bump + total as u64, false)
            };
            if self
                .bump
                .compare_exchange(bump, target, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                if skipped {
                    continue;
                }
                self.install_chunk_if_absent(chunk);
                return Ok(node_idx(chunk, off));
            }
        }
    }

    // -- seek --

    /// Successor read from `pred`'s tower, or the level's head when `pred`
    /// is the NIL sentinel.
    fn next_from(&self, pred: u32, level: usize) -> u32 {
        if pred == NIL {
            self.head[level].load(Ordering::Acquire)
        } else {
            self.next_of(pred, level)
        }
    }

    /// Per-level predecessors and successors of `key`: the last published
    /// node whose key sorts before `key` and the first node whose key sorts
    /// after-or-equal at each level (NIL = head sentinel). Descent reuses
    /// each level's landing position — O(log n) expected.
    ///
    /// The splice must CAS the SUCC FROM THIS SEEK: it is the seek that
    /// proves `pred < key <= succ`, and the CAS on `pred` proves nothing
    /// was inserted between them since. Re-reading `pred`'s slot fresh
    /// here would observe concurrent inserts the seek never validated.
    fn seek_preds(&self, key: &[u8]) -> ([u32; MAX_HEIGHT], [u32; MAX_HEIGHT]) {
        let mut preds = [NIL; MAX_HEIGHT];
        let mut succs = [NIL; MAX_HEIGHT];
        let mut pred = NIL;
        for level in (0..MAX_HEIGHT).rev() {
            let mut cur = self.next_from(pred, level);
            while cur != NIL && self.key_slice(cur) < key {
                pred = cur;
                cur = self.next_of(cur, level);
            }
            preds[level] = pred;
            succs[level] = cur;
        }
        (preds, succs)
    }

    /// First published node whose key is >= `key`, at level 0.
    fn seek(&self, key: &[u8]) -> u32 {
        let (_, succs) = self.seek_preds(key);
        succs[0]
    }

    fn first(&self) -> u32 {
        self.head[0].load(Ordering::Acquire)
    }

    // -- write --

    /// Serializes `key`/`val` straight into a fresh arena node (no
    /// intermediate buffers) and splices it into the tower bottom-up,
    /// retrying each level against a refreshed predecessor on CAS loss.
    /// Insert-only: entries are never unlinked, so retries always converge
    /// (Pugh-style). Duplicate serialized keys are tolerated as adjacent
    /// nodes — HLC timestamps make them a non-event, and prefix-seek reads
    /// and flush dedup observe one version either way. Returns the exact
    /// arena bytes consumed.
    pub fn put(&self, key: &KeyBytes, val: &ValueBytes) -> Result<u64, ArenaFull> {
        let kl = key.serialized_len();
        let vl = val.serialized_len();
        let height = random_height();
        let node_len = HEADER_SIZE + 4 * height + kl + vl;
        let total = node_len.next_multiple_of(NODE_ALIGN);
        let idx = match self.reserve(total) {
            | Ok(v) => v,
            | Err(e) => return Err(e),
        };

        // SAFETY: the reserved range is exclusively ours until the first
        // tower CAS publishes the node.
        let (header, key_region, val_region) = unsafe {
            let base = self.node_base(idx);
            let koff = HEADER_SIZE + 4 * height;
            (
                base as *const AtomicU32,
                from_raw_parts_mut(base.add(koff), kl),
                from_raw_parts_mut(base.add(koff + kl), vl),
            )
        };
        // SAFETY: exclusive header access before publish.
        unsafe {
            (*header.add(0)).store(kl as u32, Ordering::Relaxed);
            (*header.add(1)).store(vl as u32, Ordering::Relaxed);
            (*header.add(2)).store(height as u32, Ordering::Relaxed);
        }
        for level in 0..height {
            self.set_next(idx, level, NIL);
        }
        key.write_serialized(key_region);
        val.write_serialized(val_region);

        let node_key = self.key_slice(idx);
        let (mut preds, mut succs) = self.seek_preds(node_key);
        for level in 0..height {
            loop {
                let (pred, succ) = (preds[level], succs[level]);
                // pre-link before publishing at this level: a reader can
                // only reach the node through levels already CAS-linked,
                // never above them, so higher levels may lag safely
                self.set_next(idx, level, succ);
                let linked = if pred == NIL {
                    self.head[level]
                        .compare_exchange(succ, idx, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                } else {
                    self.cas_next(pred, level, succ, idx)
                };
                if linked {
                    break;
                }
                // lost the race at this predecessor (something was inserted
                // between pred and succ since the seek): re-seek and retry
                // the level with a freshly validated window
                let (p, s) = self.seek_preds(node_key);
                preds = p;
                succs = s;
            }
        }
        self.len.fetch_add(1, Ordering::Relaxed);
        Ok(total as u64)
    }

    // -- reads --

    /// Latest-version lookup by prefix (`[ns:8][user]`): seeks to the first
    /// entry >= the prefix, then walks the prefix run for an EXACT user-key
    /// match. The seek alone is not enough: a longer user key that merely
    /// starts with the prefix (user `[40]` vs `[40,221]`) can sort before
    /// the true entry, because the inverted timestamp sits at a different
    /// offset in each. Returns the arena-backed serialized value
    /// (`[ns:8][tomb:1][payload]`), which stays valid for as long as the
    /// caller holds it — even if this memtable is swapped out and dropped
    /// (the `Bytes` pins the chunk).
    pub fn latest(&self, prefix: &[u8]) -> Option<Bytes> {
        let mut cur = self.seek(prefix);
        while cur != NIL {
            let key = self.key_slice(cur);
            if !key.starts_with(prefix) {
                return None;
            }
            // inv_ts is a fixed 16 bytes, so an exact user-key match is
            // exactly a full-key length match
            if key.len() == prefix.len() + 16 {
                return Some(self.node_bytes(cur, self.val_off(cur), self.val_len_of(cur)));
            }
            cur = self.next_from(cur, 0);
        }
        None
    }

    /// Arena-backed `Bytes` over `node[start..start+len]`: one owner
    /// allocation pins the whole chunk; the view is a cheap slice. `start`
    /// is node-relative, so the node's offset within its chunk is added.
    fn node_bytes(&self, idx: u32, start: usize, len: usize) -> Bytes {
        let chunk_idx = (idx >> OFFSET_BITS) as usize;
        let off = (idx & OFFSET_MASK) as usize;
        // SAFETY: a reachable node's chunk is installed and alive — the map
        // holds the master Arc. We add a count of our own for the owner and
        // adopt exactly that count; the map's master reference is never
        // touched, so an owner dropping before the map cannot free the chunk.
        let ptr = unsafe { self.chunk_ptr(chunk_idx) };
        // SAFETY: `ptr` came from `Arc::into_raw` (see
        // `install_chunk_if_absent`) and still belongs to the map's master
        // reference; incrementing the strong count first takes exactly one new
        // reference for our owner.
        unsafe { Arc::increment_strong_count(ptr) };
        // SAFETY: `ptr` was produced by `Arc::into_raw` for this exact
        // `Arc<Chunk>` type, and the increment above granted us the count that
        // this handle now owns and releases on drop.
        let owner = ChunkOwner(unsafe { Arc::from_raw(ptr) });
        let abs = off + start;
        Bytes::from_owner(owner).slice(abs..abs + len)
    }
}

impl Drop for ArenaMap {
    fn drop(&mut self) {
        for slot in self.chunks.iter() {
            let ptr = slot.load(Ordering::Relaxed);
            if !ptr.is_null() {
                // SAFETY: installed via Arc::into_raw; this releases the
                // map's master reference. ChunkOwner Arcs pinning chunks for
                // outstanding arena-backed Bytes keep them alive past here.
                unsafe { Arc::decrement_strong_count(ptr) };
            }
        }
    }
}

/// Level-0 walk over the published entry list, bounded by serialized-key
/// bounds (the memtable passes [`crate::encoding::keypair::map_key_bound`]
/// output). Each yielded pair is arena-backed: one owner allocation pins the
/// node's chunk, key and value are cheap slices of it.
pub(crate) struct ArenaMapIterator {
    map: Arc<ArenaMap>,
    cur: u32,
    /// Skip this exact key once (the excluded lower edge).
    skip_once: Option<Bytes>,
    upper: Bound<Bytes>,
}

impl ArenaMapIterator {
    pub(crate) fn new(map: Arc<ArenaMap>, lower: Bound<Bytes>, upper: Bound<Bytes>) -> Self {
        let (cur, skip_once) = match &lower {
            | Bound::Unbounded => (map.first(), None),
            | Bound::Included(k) => (map.seek(k), None),
            | Bound::Excluded(k) => (map.seek(k), Some(k.clone())),
        };
        ArenaMapIterator {
            map,
            cur,
            skip_once,
            upper,
        }
    }

    /// Upper bound on items still to yield (the map's total entry count).
    pub(crate) fn remaining_capacity(&self) -> usize {
        self.map.len() as usize
    }
}

impl Iterator for ArenaMapIterator {
    type Item = (KeyBytes, ValueBytes);

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let cur = self.cur;
            if cur == NIL {
                return None;
            }
            self.cur = self.map.next_of(cur, 0);

            if let Some(skip) = &self.skip_once &&
                self.map.key_slice(cur) == skip.as_ref()
            {
                continue;
            }

            let key = self.map.key_slice(cur);
            match &self.upper {
                | Bound::Unbounded => {},
                | Bound::Included(u) => {
                    if key > u.as_ref() {
                        self.cur = NIL;
                        return None;
                    }
                },
                | Bound::Excluded(u) => {
                    if key >= u.as_ref() {
                        self.cur = NIL;
                        return None;
                    }
                },
            }

            // key and value regions are contiguous; one pinned chunk backs both
            let kl = self.map.key_len_of(cur);
            let vl = self.map.val_len_of(cur);
            let start = HEADER_SIZE + 4 * self.map.height_of(cur);
            let node = self.map.node_bytes(cur, start, kl + vl);
            let kbytes = node.slice(0..kl);
            let vbytes = node.slice(kl..);
            return Some((
                KeyBytes::deserialize(kbytes),
                ValueBytes::deserialize(vbytes),
            ));
        }
    }
}

/// Per-thread xorshift64 tower-height RNG: geometric, p = 1/4 per extra
/// level (RocksDB's branching factor; expected tower ≈ 1.33 slots).
fn random_height() -> usize {
    thread_local! {
        static RNG: Cell<u64> = const { Cell::new(0) };
    }
    RNG.with(|rng| {
        let mut s = rng.get();
        if s == 0 {
            // seed once per thread from the hasher's random keys
            s = RandomState::new().build_hasher().finish();
            if s == 0 {
                s = 0x9e37_79b9_7f4a_7c15;
            }
        }
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        rng.set(s);
        let mut height = 1;
        let mut bits = s;
        while height < MAX_HEIGHT && bits & 0b11 == 0 {
            height += 1;
            bits >>= 2;
        }
        height
    })
}

#[cfg(test)]
mod tests {
    use std::{
        collections::BTreeMap,
        sync::Arc,
        thread,
    };

    use bytes::Bytes;
    use rand::Rng;

    use super::*;
    use crate::infra::utils::Serializer;

    fn kv(ns: u64, user: &[u8], ts: u128) -> (KeyBytes, ValueBytes) {
        (
            KeyBytes::new(ns, Bytes::copy_from_slice(user), ts),
            ValueBytes::new(ns, Bytes::copy_from_slice(format!("v-{ts}").as_bytes())),
        )
    }

    fn prefix_of(key: &KeyBytes) -> Vec<u8> {
        let mut p = Vec::with_capacity(8 + key.key_len());
        p.extend_from_slice(&key.ns().to_le_bytes());
        p.extend_from_slice(key.as_bytes().as_ref());
        p
    }

    #[test]
    fn put_latest_roundtrip() {
        let m = map();
        assert_eq!(m.len(), 0);

        let (k, v) = kv(1, b"alpha", 42);
        let bytes = m.put(&k, &v).unwrap();
        // node minimum: header + one tower slot + key + value, 8-aligned
        assert!(bytes >= (HEADER_SIZE + 4 + 29 + 13) as u64);
        assert_eq!(bytes % NODE_ALIGN as u64, 0);
        assert_eq!(m.len(), 1);

        assert_eq!(m.latest(&prefix_of(&k)).unwrap(), v.serialize());
        assert!(m.latest(b"no-such-prefix").is_none());
        // a prefix across namespaces must not match either
        let mut p = Vec::new();
        p.extend(2u64.to_le_bytes());
        p.extend_from_slice(b"alpha");
        assert!(m.latest(&p).is_none());
    }

    #[test]
    fn prefix_ambiguous_users_isolate() {
        // user [40] is a byte-prefix of user [40,221]; the longer key's
        // entry can sort BEFORE the true one (its inv_ts high byte is
        // smaller). latest([40]) must return [40]'s value, never the
        // longer key's, and latest([40,221]) vice versa.
        let m = map();
        let (short, vshort) = kv(6, &[40], 100);
        let (long, vlong) = kv(6, &[40, 221, 106, 148], 200);
        m.put(&long, &vlong).unwrap();
        m.put(&short, &vshort).unwrap();

        assert_eq!(
            m.latest(&prefix_of(&short)).unwrap(),
            vshort.serialize(),
            "short key must not see the longer key's value"
        );
        assert_eq!(
            m.latest(&prefix_of(&long)).unwrap(),
            vlong.serialize(),
            "long key must not see the short key's value"
        );

        // absent exact match with a present prefix-superset: None
        let (absent, _) = kv(6, &[41], 300);
        assert!(m.latest(&prefix_of(&absent)).is_none());
    }

    #[test]
    fn ordering_matches_btree_oracle() {
        let m = Arc::new(map());
        let mut oracle = BTreeMap::new();
        let mut rng = rand::rng();
        let mut ts = 0u128;

        for _ in 0..2000 {
            let user = format!("key-{:04}", rng.random_range(0..400usize));
            ts += 1;
            let (k, v) = kv(rng.random_range(0..3u64), user.as_bytes(), ts);
            m.put(&k, &v).unwrap();
            oracle.insert(k.serialize(), v.serialize());
        }
        assert_eq!(m.len() as usize, oracle.len());

        let got: Vec<_> = ArenaMapIterator::new(m.clone(), Bound::Unbounded, Bound::Unbounded)
            .map(|(k, v)| (k.serialize(), v.serialize()))
            .collect();
        let want: Vec<_> = oracle.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        assert_eq!(got, want, "iteration must match the oracle byte-for-byte");

        // latest(prefix) is the first oracle entry >= prefix when its key
        // carries the prefix (the newest version sorts first)
        for user in ["key-0000", "key-0101", "key-0399", "absent"] {
            let mut p = Vec::new();
            p.extend(0u64.to_le_bytes());
            p.extend_from_slice(user.as_bytes());
            let got_latest = m.latest(&p).map(|b| b.to_vec());
            let want_latest = oracle
                .range(Bytes::from(p.clone())..)
                .next()
                .filter(|(k, _)| k.starts_with(&p))
                .map(|(_, v)| v.to_vec());
            assert_eq!(got_latest, want_latest, "latest(prefix) for {user}");
        }
    }

    #[test]
    fn chunk_boundary_torture() {
        // 512-byte chunks force constant chunk skips; values sized so every
        // node still fits one chunk (header + tower + key + value < 512)
        let m = Arc::new(ArenaMap::new(512, 4096));
        let mut oracle = BTreeMap::new();
        let mut expected = std::collections::HashMap::new();
        let mut rng = rand::rng();

        for i in 0..600u32 {
            let vlen = rng.random_range(0..400usize);
            let (k, _) = kv(0, format!("k-{i:04}").as_bytes(), i as u128 + 1);
            let v = ValueBytes::new(0, Bytes::from(vec![b'x'; vlen]));
            m.put(&k, &v).unwrap();
            oracle.insert(k.serialize(), v.serialize());
            expected.insert(i, v.serialize());
        }
        assert!(
            m.installed_chunks() > 1,
            "torture test must actually span chunks"
        );
        assert_eq!(m.len() as usize, oracle.len());

        let got: Vec<_> = ArenaMapIterator::new(m.clone(), Bound::Unbounded, Bound::Unbounded)
            .map(|(k, v)| (k.serialize(), v.serialize()))
            .collect();
        let want: Vec<_> = oracle.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        assert_eq!(got, want);

        for i in (0..600u32).step_by(50) {
            let (k, _) = kv(0, format!("k-{i:04}").as_bytes(), i as u128 + 1);
            let want = expected.get(&i).unwrap();
            assert_eq!(
                m.latest(&prefix_of(&k)).unwrap(),
                *want,
                "latest across chunk boundary for k-{i:04}"
            );
        }
    }

    #[test]
    fn node_larger_than_chunk_is_arena_full() {
        let m = ArenaMap::new(128, 4);
        let k = KeyBytes::new(0, Bytes::from("big"), 1);
        let v = ValueBytes::new(0, Bytes::from(vec![b'v'; 1024]));
        assert_eq!(m.put(&k, &v), Err(ArenaFull));
        assert_eq!(m.len(), 0, "failed reservation must not publish a node");
    }

    #[test]
    fn budget_exhaustion_is_arena_full() {
        let m = ArenaMap::new(256, 2);
        let mut ok = 0;
        for i in 0..10_000u32 {
            let (k, v) = kv(0, format!("key-{i:06}").as_bytes(), i as u128 + 1);
            match m.put(&k, &v) {
                | Ok(_) => ok += 1,
                | Err(ArenaFull) => break,
            }
        }
        assert!(ok > 0, "small arena must hold some entries");
        // the budget stays exhausted: no further put ever succeeds
        for i in ok..ok + 50 {
            let (k, v) = kv(0, format!("key-{i:06}").as_bytes(), i as u128 + 1);
            assert_eq!(m.put(&k, &v), Err(ArenaFull));
        }
    }

    #[test]
    fn iterator_bounds() {
        let m = Arc::new(map());
        for i in 0..10u32 {
            let (k, v) = kv(0, format!("k-{i:02}").as_bytes(), i as u128 + 1);
            m.put(&k, &v).unwrap();
        }
        let all: Vec<String> = (0..10).map(|i| format!("k-{i:02}")).collect();
        let ser =
            |i: u32| KeyBytes::new(0, Bytes::from(format!("k-{i:02}")), i as u128 + 1).serialize();
        let users = |it: ArenaMapIterator| {
            it.map(|(k, _)| String::from_utf8(k.as_bytes().to_vec()).unwrap())
                .collect::<Vec<_>>()
        };

        assert_eq!(
            users(ArenaMapIterator::new(
                m.clone(),
                Bound::Unbounded,
                Bound::Unbounded
            )),
            all
        );
        assert_eq!(
            users(ArenaMapIterator::new(
                m.clone(),
                Bound::Included(ser(3)),
                Bound::Unbounded
            )),
            all[3..]
        );
        assert_eq!(
            users(ArenaMapIterator::new(
                m.clone(),
                Bound::Excluded(ser(3)),
                Bound::Unbounded
            )),
            all[4..]
        );
        assert_eq!(
            users(ArenaMapIterator::new(
                m.clone(),
                Bound::Unbounded,
                Bound::Excluded(ser(7))
            )),
            all[..7]
        );
        assert_eq!(
            users(ArenaMapIterator::new(
                m.clone(),
                Bound::Unbounded,
                Bound::Included(ser(7))
            )),
            all[..8]
        );
        assert_eq!(
            users(ArenaMapIterator::new(
                m.clone(),
                Bound::Included(ser(2)),
                Bound::Excluded(ser(8))
            )),
            all[2..8]
        );
        // a lower bound past every key yields nothing
        assert!(
            users(ArenaMapIterator::new(
                m,
                Bound::Included(KeyBytes::new(0, Bytes::from("zzz"), 1).serialize()),
                Bound::Unbounded
            ))
            .is_empty()
        );
    }

    #[test]
    fn duplicates_are_tolerated() {
        let m = Arc::new(map());
        let (k, v) = kv(0, b"dup", 7);
        m.put(&k, &v).unwrap();
        m.put(&k, &v).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m.latest(&prefix_of(&k)).unwrap(), v.serialize());
        assert_eq!(
            ArenaMapIterator::new(m, Bound::Unbounded, Bound::Unbounded).count(),
            2
        );
    }

    #[test]
    fn value_outlives_map() {
        let (k, v) = kv(0, b"outlives", 9);
        let got = {
            let m = map();
            m.put(&k, &v).unwrap();
            m.latest(&prefix_of(&k)).unwrap()
        };
        // the arena chunk must be pinned by the Bytes owner alone
        assert_eq!(got, v.serialize());
    }

    #[test]
    fn heights_in_range() {
        let mut saw_tall = false;
        for _ in 0..10_000 {
            let h = random_height();
            assert!((1..=MAX_HEIGHT).contains(&h));
            saw_tall |= h > 1;
        }
        assert!(saw_tall, "random heights must sometimes exceed 1");
    }

    #[test]
    fn concurrent_puts_are_all_present_and_ordered() {
        const THREADS: usize = 8;
        const PER: usize = 250;

        let m = Arc::new(map());
        let handles: Vec<_> = (0..THREADS)
            .map(|t| {
                let m = m.clone();
                thread::spawn(move || {
                    for i in 0..PER {
                        let (k, v) = kv(
                            0,
                            format!("t{t}-k{i:05}").as_bytes(),
                            ((t * PER + i) as u128) + 1,
                        );
                        m.put(&k, &v).unwrap();
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(m.len(), (THREADS * PER) as u64);

        let mut oracle = BTreeMap::new();
        for t in 0..THREADS {
            for i in 0..PER {
                let (k, v) = kv(
                    0,
                    format!("t{t}-k{i:05}").as_bytes(),
                    ((t * PER + i) as u128) + 1,
                );
                oracle.insert(k.serialize(), v.serialize());
            }
        }
        let got: Vec<_> = ArenaMapIterator::new(m, Bound::Unbounded, Bound::Unbounded)
            .map(|(k, v)| (k.serialize(), v.serialize()))
            .collect();
        let want: Vec<_> = oracle.into_iter().collect();
        assert_eq!(got, want);
    }

    fn map() -> ArenaMap {
        ArenaMap::new(1 << 20, 64)
    }
}
