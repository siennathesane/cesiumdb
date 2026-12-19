//! Lock-free version management for the LSM-tree
//!
//! This module implements atomic version set management, allowing:
//! - Lock-free reads of the current version
//! - Atomic version swaps when flushes complete
//! - Safe garbage collection of old versions via reference counting
//!
//! ## Design
//!
//! Versions are immutable snapshots of the LSM-tree state. When a flush
//! seals a memtable, a new version is created and atomically installed.
//! Readers obtain an Arc reference to the current version, which keeps it
//! alive even if a new version is installed.
//!
//! The version set is FLAT: an ordered list of `(segment, key_range)`
//! pairs, oldest first (ascending segment id). Compaction is being
//! redesigned — until it lands, segments are never rewritten, so reads
//! walk the list newest-first and scans merge every segment iterator.
//!
//! ## Manifest compatibility
//!
//! `VersionEdit` keeps its historical variants and byte encoding. Replay
//! folds every variant into the flat set: `AddL0Segment` and the leveled
//! `AddSegment { level, .. }` both append, `RemoveL0Segment` and
//! `RemoveSegment { level, .. }` both remove by id. Old databases
//! therefore reopen without migration; the `level` field is recorded
//! on disk but no longer selects a structure.

use std::{
    fmt::{
        Formatter,
        Result as FmtResult,
    },
    path::{
        Path,
        PathBuf,
    },
    sync::{
        Arc,
        atomic::{
            AtomicU64,
            Ordering,
        },
    },
};

use bytes::{
    Buf,
    BufMut,
    Bytes,
    BytesMut,
};
use parking_lot::RwLock;
use tracing::error;

use crate::{
    infra::errs::{
        ManifestError,
        SegmentError,
    },
    metadata::{
        key_range::KeyRange,
        manifest::{
            put_varint,
            read_varint,
        },
    },
    segment::{
        Segment,
        builder::SegmentBuilder,
    },
};

/// An immutable snapshot of the LSM-tree state
///
/// A flat, oldest-first list of segments with their key ranges. Segment
/// ids are allocated monotonically by the version manager, so ascending
/// id order is oldest-first; readers that need newest-first semantics
/// iterate in reverse.
#[derive(Clone)]
pub struct VersionSet {
    /// Monotonically increasing sequence number
    ///
    /// Used for ordering versions and implementing snapshot isolation.
    pub sequence: u64,

    /// Live segments, ascending id order (oldest first)
    pub segments: Vec<Arc<crate::segment::Segment>>,

    /// Key ranges for the segments (parallel to `segments`)
    ///
    /// Each entry corresponds to the segment at the same index. Ranges may
    /// overlap: every flush appends a new segment regardless of what older
    /// segments cover.
    pub(crate) key_ranges: Vec<KeyRange>,

    /// Total number of segments
    pub total_segments: usize,

    /// Total size of all segments (bytes)
    pub total_size: u64,
}

impl VersionSet {
    /// Creates a new empty version set
    ///
    /// `num_levels` is accepted for signature compatibility and ignored:
    /// the version set is flat.
    pub fn new(sequence: u64, _num_levels: usize) -> Self {
        Self {
            sequence,
            segments: Vec::new(),
            key_ranges: Vec::new(),
            total_segments: 0,
            total_size: 0,
        }
    }

    /// Returns the highest segment ID in the version
    ///
    /// Used to initialize next_segment_id on recovery to avoid overwriting
    /// existing segments.
    pub fn max_segment_id(&self) -> u64 {
        let mut max_id = 0u64;
        for segment in &self.segments {
            max_id = max_id.max(segment.id());
        }
        max_id
    }

    /// Appends a segment (flush order = id order = oldest-last)
    pub(crate) fn add_segment(&mut self, segment: Arc<Segment>, key_range: KeyRange) {
        self.total_size += segment.size_in_bytes();
        self.total_segments += 1;
        self.segments.push(segment);
        self.key_ranges.push(key_range);
    }

    /// Removes a segment by ID
    ///
    /// Returns the removed segment if found, keeping the parallel
    /// `key_ranges` array in sync.
    pub fn remove_segment(&mut self, segment_id: u64) -> Option<Arc<Segment>> {
        if let Some(idx) = self.segments.iter().position(|s| s.id() == segment_id) {
            let segment = self.segments.remove(idx);
            self.key_ranges.remove(idx);
            self.total_size -= segment.size_in_bytes();
            self.total_segments -= 1;
            Some(segment)
        } else {
            None
        }
    }

    /// Compatibility alias for the old L0-append site (flush path).
    pub(crate) fn add_to_l0(&mut self, segment: Arc<Segment>, key_range: KeyRange) {
        self.add_segment(segment, key_range);
    }

    /// Compatibility alias for the old L0-remove site.
    #[allow(dead_code)] // reserved for the compaction redesign
    pub(crate) fn remove_from_l0(&mut self, segment_id: u64) -> Option<Arc<Segment>> {
        self.remove_segment(segment_id)
    }

    /// Creates a new version set with an incremented sequence number
    pub fn next_version(&self) -> Self {
        Self {
            sequence: self.sequence + 1,
            ..self.clone()
        }
    }

    /// The version set is flat — there are no levels.
    pub fn num_levels(&self) -> usize {
        0
    }
}

/// Version manager providing atomic version set updates
///
/// The version manager coordinates access to the current LSM-tree state.
/// It ensures that:
/// - Readers always see a consistent snapshot
/// - Writers can atomically update the state
/// - Old versions are cleaned up when no longer referenced
pub struct VersionManager {
    /// Current version (protected by RwLock for atomic swaps)
    ///
    /// Readers take a read lock and clone the Arc (cheap).
    /// Writers take a write lock and replace the Arc (rare).
    current: RwLock<Arc<VersionSet>>,

    /// Monotonic sequence number for version ordering
    ///
    /// Incremented atomically for each new version.
    sequence: AtomicU64,

    /// Global segment ID counter
    ///
    /// Used by the flush pathway to allocate unique segment IDs.
    next_segment_id: AtomicU64,
}

impl VersionManager {
    /// Creates a new version manager with an initial empty version set
    ///
    /// # Arguments
    /// * `num_levels` - Accepted for signature compatibility; ignored (the
    ///   version set is flat).
    pub fn new(num_levels: usize) -> Self {
        let initial_version = VersionSet::new(0, num_levels);
        Self {
            current: RwLock::new(Arc::new(initial_version)),
            sequence: AtomicU64::new(0),
            next_segment_id: AtomicU64::new(0),
        }
    }

    /// Creates a version manager with a specific initial version
    pub fn with_version(version: VersionSet) -> Self {
        let seq = version.sequence;
        let max_seg_id = version.max_segment_id();
        Self {
            current: RwLock::new(Arc::new(version)),
            sequence: AtomicU64::new(seq),
            next_segment_id: AtomicU64::new(max_seg_id + 1),
        }
    }

    /// Gets a snapshot of the current version
    ///
    /// This is lock-free for readers after the initial lock acquisition.
    /// The returned Arc keeps the version alive even if a new version is
    /// installed.
    ///
    /// # Performance
    ///
    /// - Acquires read lock (uncontended fast path)
    /// - Clones Arc (atomic increment)
    /// - Releases read lock
    ///
    /// Total cost: ~2-3 atomic operations
    #[inline]
    pub fn current(&self) -> Arc<VersionSet> {
        self.current.read().clone()
    }

    /// Atomically installs a new version
    ///
    /// This replaces the current version with a new one. The old version
    /// will be dropped when all readers release their references.
    ///
    /// # Arguments
    /// * `new_version` - The new version to install
    ///
    /// # Returns
    /// The old version (for testing/verification)
    ///
    /// # Note
    /// The caller is responsible for ensuring the sequence number is correct.
    /// Use `update()` for automatic sequence management.
    pub fn install(&self, new_version: VersionSet) -> Arc<VersionSet> {
        let mut current = self.current.write();
        let old = current.clone();
        *current = Arc::new(new_version);
        old
    }

    /// Creates a new version based on the current one
    ///
    /// This is a helper for the common pattern of:
    /// 1. Get current version
    /// 2. Clone it
    /// 3. Modify the clone
    /// 4. Install it
    ///
    /// The callback receives a mutable copy of the current version and
    /// the next sequence number.
    ///
    /// # Arguments
    /// * `f` - Callback that modifies the version
    ///
    /// # Example
    /// ```ignore
    /// version_manager.update(|version| {
    ///     version.add_segment(new_segment, key_range);
    /// });
    /// ```
    pub fn update<F>(&self, f: F) -> Arc<VersionSet>
    where
        F: FnOnce(&mut VersionSet), {
        // Take write lock for the entire operation so that concurrent
        // updates build on the latest version rather than a stale snapshot.
        // This prevents lost updates when multiple flushes finish
        // concurrently.
        let mut current = self.current.write();

        // Create a new version with incremented sequence
        let next_seq = self.sequence.fetch_add(1, Ordering::AcqRel) + 1;
        let mut new_version = VersionSet::clone(&*current);
        new_version.sequence = next_seq;

        // Apply modifications
        f(&mut new_version);

        // Install atomically
        *current = Arc::new(new_version);

        // Return new current
        current.clone()
    }

    /// Gets the current sequence number
    ///
    /// Useful for debugging and logging.
    #[inline]
    pub fn sequence(&self) -> u64 {
        self.sequence.load(Ordering::Acquire)
    }

    /// Checks if a given sequence number is current
    ///
    /// Used to detect if the version changed during a long operation.
    #[inline]
    pub fn is_current(&self, seq: u64) -> bool {
        self.sequence() == seq
    }

    /// Allocates a new globally unique segment ID
    ///
    /// This method is used by the flush pathway to ensure that segment IDs
    /// are unique across the entire database lifecycle.
    ///
    /// # Returns
    /// A unique segment ID that is guaranteed not to conflict with any
    /// existing or future segments.
    #[inline]
    pub fn next_segment_id(&self) -> u64 {
        self.next_segment_id.fetch_add(1, Ordering::SeqCst)
    }

    /// Re-baselines the id counter at open (A9/R3-8): the sweep ran first,
    /// so no surviving dir or quarantined name can collide — the caller
    /// passes max(replayed ids, surviving dir names, parsed orphan names).
    pub fn reset_next_segment_id(&self, next: u64) {
        self.next_segment_id.store(next, Ordering::SeqCst);
    }

    /// The current id counter watermark (id-init takes max against it).
    pub fn peek_next_segment_id(&self) -> u64 {
        self.next_segment_id.load(Ordering::SeqCst)
    }

    /// The version set is flat — there are no levels. Kept for signature
    /// compatibility.
    pub fn num_levels(&self) -> usize {
        self.current().num_levels()
    }

    /// Gets statistics about the current version
    pub fn stats(&self) -> VersionStats {
        let current = self.current();
        VersionStats {
            sequence: current.sequence,
            total_segments: current.total_segments,
            total_size: current.total_size,
            l0_segments: current.total_segments,
            num_levels: 0,
        }
    }
}

/// Statistics about a version
#[derive(Debug, Clone, Copy)]
pub struct VersionStats {
    /// Version sequence number
    pub sequence: u64,
    /// Total number of segments
    pub total_segments: usize,
    /// Total size in bytes
    pub total_size: u64,
    /// Number of flushed (level-0) segments — the whole set while
    /// compaction is being redesigned
    pub l0_segments: usize,
    /// Number of levels — always 0 in the flat model
    pub num_levels: usize,
}

impl std::fmt::Display for VersionStats {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(
            f,
            "Version {} | {} segments | {} MB | L0: {}",
            self.sequence,
            self.total_segments,
            self.total_size / (1024 * 1024),
            self.l0_segments
        )
    }
}

/// A versioned edit representing a change to the LSM-tree state
///
/// Version edits are used by the manifest to record state changes durably.
/// They can be replayed on startup to reconstruct the latest version.
///
/// The variant set and byte encoding are UNCHANGED from the leveled era:
/// existing manifests replay byte-for-byte. Replay folds every variant
/// into the flat set (see [`VersionEdit::apply`]).
#[derive(Debug, Clone)]
pub enum VersionEdit {
    /// A new segment was added to L0 (the flush path's edit)
    AddL0Segment {
        segment_id: u64,
        key_range: (Vec<u8>, Vec<u8>),
        size: u64,
    },

    /// A segment was added to a specific level (historical, compaction-era).
    /// Replay appends to the flat set; `level` selects only the fallback
    /// directory search order.
    AddSegment {
        level: u8,
        segment_id: u64,
        key_range: (Vec<u8>, Vec<u8>),
        size: u64,
    },

    /// A segment was removed from a specific level (historical). Replay
    /// removes by id.
    RemoveSegment { level: u8, segment_id: u64 },

    /// A segment was removed from L0 (historical). Replay removes by id.
    RemoveL0Segment { segment_id: u64 },

    /// The sequence number was updated
    UpdateSequence { sequence: u64 },
}

// Type discriminants for VersionEdit serialization
const EDIT_ADD_L0_SEGMENT: u8 = 0x01;
const EDIT_ADD_SEGMENT: u8 = 0x02;
const EDIT_REMOVE_SEGMENT: u8 = 0x03;
const EDIT_REMOVE_L0_SEGMENT: u8 = 0x04;
const EDIT_UPDATE_SEQUENCE: u8 = 0x05;

impl VersionEdit {
    /// Encodes this edit to bytes
    pub fn encode(&self) -> Bytes {
        let mut buf = BytesMut::new();

        match self {
            | VersionEdit::AddL0Segment {
                segment_id,
                key_range,
                size,
            } => {
                buf.put_u8(EDIT_ADD_L0_SEGMENT);
                buf.put_u64_le(*segment_id);
                buf.put_u64_le(*size);
                put_varint(&mut buf, key_range.0.len() as u64);
                buf.put_slice(&key_range.0);
                put_varint(&mut buf, key_range.1.len() as u64);
                buf.put_slice(&key_range.1);
            },
            | VersionEdit::AddSegment {
                level,
                segment_id,
                key_range,
                size,
            } => {
                buf.put_u8(EDIT_ADD_SEGMENT);
                buf.put_u8(*level);
                buf.put_u64_le(*segment_id);
                buf.put_u64_le(*size);
                put_varint(&mut buf, key_range.0.len() as u64);
                buf.put_slice(&key_range.0);
                put_varint(&mut buf, key_range.1.len() as u64);
                buf.put_slice(&key_range.1);
            },
            | VersionEdit::RemoveSegment { level, segment_id } => {
                buf.put_u8(EDIT_REMOVE_SEGMENT);
                buf.put_u8(*level);
                buf.put_u64_le(*segment_id);
            },
            | VersionEdit::RemoveL0Segment { segment_id } => {
                buf.put_u8(EDIT_REMOVE_L0_SEGMENT);
                buf.put_u64_le(*segment_id);
            },
            | VersionEdit::UpdateSequence { sequence } => {
                buf.put_u8(EDIT_UPDATE_SEQUENCE);
                buf.put_u64_le(*sequence);
            },
        }

        buf.freeze()
    }

    /// Decodes a VersionEdit from bytes
    pub fn decode(mut data: Bytes) -> Result<Self, ManifestError> {
        if data.is_empty() {
            error!("version edit decode failed: empty payload");
            return Err(ManifestError::CorruptedHeader);
        }

        let edit_type = data.get_u8();

        match edit_type {
            | EDIT_ADD_L0_SEGMENT => {
                if data.len() < 16 {
                    error!("AddL0Segment edit truncated: fewer than 16 payload bytes");
                    return Err(ManifestError::CorruptedHeader);
                }
                let segment_id = data.get_u64_le();
                let size = data.get_u64_le();

                let (min_len, _) = match read_varint(&mut data) {
                    | Ok(v) => v,
                    | Err(e) => return Err(e),
                };
                if data.len() < min_len as usize {
                    error!(
                        "AddL0Segment edit truncated: declared min-key length exceeds the remaining bytes"
                    );
                    return Err(ManifestError::CorruptedHeader);
                }
                let min_key = data.split_to(min_len as usize).to_vec();

                let (max_len, _) = match read_varint(&mut data) {
                    | Ok(v) => v,
                    | Err(e) => return Err(e),
                };
                if data.len() < max_len as usize {
                    error!(
                        "AddL0Segment edit truncated: declared max-key length exceeds the remaining bytes"
                    );
                    return Err(ManifestError::CorruptedHeader);
                }
                let max_key = data.split_to(max_len as usize).to_vec();

                Ok(VersionEdit::AddL0Segment {
                    segment_id,
                    key_range: (min_key, max_key),
                    size,
                })
            },
            | EDIT_ADD_SEGMENT => {
                if data.len() < 17 {
                    error!("AddSegment edit truncated: fewer than 17 payload bytes");
                    return Err(ManifestError::CorruptedHeader);
                }
                let level = data.get_u8();
                let segment_id = data.get_u64_le();
                let size = data.get_u64_le();

                let (min_len, _) = match read_varint(&mut data) {
                    | Ok(v) => v,
                    | Err(e) => return Err(e),
                };
                if data.len() < min_len as usize {
                    error!(
                        "AddSegment edit truncated: declared min-key length exceeds the remaining bytes"
                    );
                    return Err(ManifestError::CorruptedHeader);
                }
                let min_key = data.split_to(min_len as usize).to_vec();

                let (max_len, _) = match read_varint(&mut data) {
                    | Ok(v) => v,
                    | Err(e) => return Err(e),
                };
                if data.len() < max_len as usize {
                    error!(
                        "AddSegment edit truncated: declared max-key length exceeds the remaining bytes"
                    );
                    return Err(ManifestError::CorruptedHeader);
                }
                let max_key = data.split_to(max_len as usize).to_vec();

                Ok(VersionEdit::AddSegment {
                    level,
                    segment_id,
                    key_range: (min_key, max_key),
                    size,
                })
            },
            | EDIT_REMOVE_SEGMENT => {
                if data.len() < 9 {
                    error!("RemoveSegment edit truncated: fewer than 9 payload bytes");
                    return Err(ManifestError::CorruptedHeader);
                }
                let level = data.get_u8();
                let segment_id = data.get_u64_le();

                Ok(VersionEdit::RemoveSegment { level, segment_id })
            },
            | EDIT_REMOVE_L0_SEGMENT => {
                if data.len() < 8 {
                    error!("RemoveL0Segment edit truncated: fewer than 8 payload bytes");
                    return Err(ManifestError::CorruptedHeader);
                }
                let segment_id = data.get_u64_le();

                Ok(VersionEdit::RemoveL0Segment { segment_id })
            },
            | EDIT_UPDATE_SEQUENCE => {
                if data.len() < 8 {
                    error!("UpdateSequence edit truncated: fewer than 8 payload bytes");
                    return Err(ManifestError::CorruptedHeader);
                }
                let sequence = data.get_u64_le();

                Ok(VersionEdit::UpdateSequence { sequence })
            },
            | _ => Err({
                error!(
                    edit_type,
                    "unknown version edit discriminant in the manifest"
                );
                ManifestError::InvalidEditType(edit_type)
            }),
        }
    }

    /// Applies this edit to a version set
    ///
    /// This is used during manifest replay to reconstruct state.
    /// `base_path` is needed to reopen segment files from disk for Add
    /// operations.
    ///
    /// Flat replay: every Add appends, every Remove removes by id. The
    /// historical `level` fields are kept on the wire for compatibility
    /// but do not select a structure.
    pub fn apply(&self, version: &mut VersionSet, base_path: &Path) -> Result<(), SegmentError> {
        match self {
            | VersionEdit::AddL0Segment {
                segment_id,
                key_range,
                ..
            } => {
                let segment = match open_segment_at(
                    base_path.join("segments").join(segment_id.to_string()),
                    *segment_id,
                ) {
                    | Ok(s) => s,
                    | Err(e) => {
                        // Fallback: manifests from the leveled era reference
                        // the source level while trivial moves physically
                        // relocated directories. Segment ids are globally
                        // unique, so locating by id is sound.
                        match open_segment_anywhere(base_path, *segment_id, 0) {
                            | Ok(s) => s,
                            | Err(_) => return Err(e),
                        }
                    },
                };
                let range = KeyRange::new(key_range.0.clone(), key_range.1.clone(), *segment_id);
                version.add_segment(segment, range);
                Ok(())
            },
            | VersionEdit::AddSegment {
                level,
                segment_id,
                key_range,
                ..
            } => {
                let segment = match open_segment_at(
                    base_path
                        .join(format!("L{}", level))
                        .join("segments")
                        .join(segment_id.to_string()),
                    *segment_id,
                ) {
                    | Ok(s) => s,
                    | Err(e) => match open_segment_anywhere(base_path, *segment_id, *level) {
                        | Ok(s) => s,
                        | Err(_) => return Err(e),
                    },
                };
                let range = KeyRange::new(key_range.0.clone(), key_range.1.clone(), *segment_id);
                version.add_segment(segment, range);
                Ok(())
            },
            | VersionEdit::RemoveSegment { segment_id, .. } => {
                version.remove_segment(*segment_id);
                Ok(())
            },
            | VersionEdit::RemoveL0Segment { segment_id } => {
                version.remove_segment(*segment_id);
                Ok(())
            },
            | VersionEdit::UpdateSequence { sequence } => {
                version.sequence = *sequence;
                Ok(())
            },
        }
    }
}

/// Opens a segment at an exact directory path.
fn open_segment_at(segment_path: PathBuf, segment_id: u64) -> Result<Arc<Segment>, SegmentError> {
    let builder = match SegmentBuilder::new(segment_path) {
        | Ok(v) => v,
        | Err(e) => return Err(e),
    };
    let segment = match builder.open(segment_id) {
        | Ok(v) => v,
        | Err(e) => return Err(e),
    };
    Ok(segment)
}

/// Searches every historical segment directory for a segment id: the base
/// `segments/` dir plus all `L{n}` level dirs (the compaction era placed
/// leveled segments under `L{n}/segments/{id}`; flushes under
/// `segments/{id}`).
fn open_segment_anywhere(
    base_path: &Path,
    segment_id: u64,
    preferred_level: u8,
) -> Result<Arc<Segment>, SegmentError> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    // preferred level first, then every other level, then the base dir
    for l in 1..=7u8 {
        if l != preferred_level {
            candidates.push(
                base_path
                    .join(format!("L{}", l))
                    .join("segments")
                    .join(segment_id.to_string()),
            );
        }
    }
    candidates.push(base_path.join("segments").join(segment_id.to_string()));
    candidates.push(
        base_path
            .join(format!("L{}", preferred_level))
            .join("segments")
            .join(segment_id.to_string()),
    );

    let mut last_err: Option<SegmentError> = None;
    for candidate in candidates {
        if candidate.exists() {
            match open_segment_at(candidate, segment_id) {
                | Ok(s) => return Ok(s),
                | Err(e) => last_err = Some(e),
            }
        }
    }
    match last_err {
        | Some(e) => {
            error!(
                segment_id,
                error = ?e,
                "segment exists on disk but could not be opened at any candidate path"
            );
            Err(e)
        },
        | None => {
            error!(
                segment_id,
                "no candidate directory exists for the manifest-referenced segment"
            );
            Err(SegmentError::CorruptedBlock)
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // NOTE: encode/decode roundtrips and the manager tests were unchanged in
    // spirit; they were rewritten for the flat set where the old tests poked
    // `l0`/`levels` directly.

    #[test]
    fn test_version_manager_creation() {
        let vm = VersionManager::new(7);
        let stats = vm.stats();
        assert_eq!(stats.total_segments, 0);
        assert_eq!(stats.num_levels, 0);
    }

    #[test]
    fn test_current_returns_snapshot() {
        let vm = VersionManager::new(7);
        let v1 = vm.current();
        assert_eq!(v1.sequence, 0);
        assert_eq!(v1.segments.len(), 0);
    }

    #[test]
    fn test_update_increments_sequence() {
        let vm = VersionManager::new(7);
        vm.update(|_| {});
        vm.update(|_| {});
        let v = vm.current();
        assert_eq!(v.sequence, 2);
        assert_eq!(vm.sequence(), 2);
    }

    #[test]
    fn test_update_modifies_version() {
        let vm = VersionManager::new(7);
        vm.update(|v| {
            v.sequence = 42;
        });
        assert_eq!(vm.current().sequence, 42);
    }

    #[test]
    fn test_install_replaces_version() {
        let vm = VersionManager::new(7);
        let mut replacement = VersionSet::new(100, 0);
        replacement.total_segments = 5;
        let old = vm.install(replacement);
        assert_eq!(old.sequence, 0);
        let current = vm.current();
        assert_eq!(current.sequence, 100);
        assert_eq!(current.total_segments, 5);
    }

    #[test]
    fn test_is_current() {
        let vm = VersionManager::new(7);
        let seq = vm.sequence();
        assert!(vm.is_current(seq));
        vm.update(|_| {});
        assert!(!vm.is_current(seq));
    }

    #[test]
    fn test_stats() {
        let vm = VersionManager::new(7);
        vm.update(|_| {});
        let stats = vm.stats();
        assert_eq!(stats.sequence, 1);
        assert_eq!(stats.total_segments, 0);
    }

    #[test]
    fn test_concurrent_readers() {
        use std::thread;
        let vm = std::sync::Arc::new(VersionManager::new(7));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let vm = std::sync::Arc::clone(&vm);
                thread::spawn(move || {
                    for _ in 0..100 {
                        let _ = vm.current();
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn test_concurrent_updates() {
        use std::thread;
        let vm = std::sync::Arc::new(VersionManager::new(7));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let vm = std::sync::Arc::clone(&vm);
                thread::spawn(move || {
                    for _ in 0..50 {
                        vm.update(|_| {});
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        // 4 threads × 50 updates
        assert_eq!(vm.sequence(), 200);
    }

    #[test]
    fn test_version_edit_add_l0_roundtrip() {
        let edit = VersionEdit::AddL0Segment {
            segment_id: 7,
            key_range: (b"a".to_vec(), b"z".to_vec()),
            size: 4096,
        };
        let decoded = VersionEdit::decode(edit.encode()).unwrap();
        match decoded {
            | VersionEdit::AddL0Segment {
                segment_id,
                key_range,
                size,
            } => {
                assert_eq!(segment_id, 7);
                assert_eq!(key_range.0, b"a".to_vec());
                assert_eq!(key_range.1, b"z".to_vec());
                assert_eq!(size, 4096);
            },
            | other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn test_version_edit_add_segment_roundtrip() {
        let edit = VersionEdit::AddSegment {
            level: 3,
            segment_id: 9,
            key_range: (vec![1u8; 40], vec![2u8; 40]),
            size: 8192,
        };
        let decoded = VersionEdit::decode(edit.encode()).unwrap();
        match decoded {
            | VersionEdit::AddSegment {
                level,
                segment_id,
                key_range,
                size,
            } => {
                assert_eq!(level, 3);
                assert_eq!(segment_id, 9);
                assert_eq!(key_range.0.len(), 40);
                assert_eq!(key_range.1.len(), 40);
                assert_eq!(size, 8192);
            },
            | other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn test_version_edit_remove_segment_roundtrip() {
        let edit = VersionEdit::RemoveSegment {
            level: 2,
            segment_id: 11,
        };
        let decoded = VersionEdit::decode(edit.encode()).unwrap();
        match decoded {
            | VersionEdit::RemoveSegment { level, segment_id } => {
                assert_eq!(level, 2);
                assert_eq!(segment_id, 11);
            },
            | other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn test_version_edit_remove_l0_roundtrip() {
        let edit = VersionEdit::RemoveL0Segment { segment_id: 13 };
        let decoded = VersionEdit::decode(edit.encode()).unwrap();
        match decoded {
            | VersionEdit::RemoveL0Segment { segment_id } => assert_eq!(segment_id, 13),
            | other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn test_version_edit_update_sequence_roundtrip() {
        let edit = VersionEdit::UpdateSequence { sequence: u64::MAX };
        let decoded = VersionEdit::decode(edit.encode()).unwrap();
        match decoded {
            | VersionEdit::UpdateSequence { sequence } => assert_eq!(sequence, u64::MAX),
            | other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn test_version_edit_large_keys() {
        let big_min = vec![b'k'; 70_000];
        let big_max = vec![b'z'; 70_000];
        let edit = VersionEdit::AddL0Segment {
            segment_id: 1,
            key_range: (big_min.clone(), big_max.clone()),
            size: 1,
        };
        let decoded = VersionEdit::decode(edit.encode()).unwrap();
        match decoded {
            | VersionEdit::AddL0Segment { key_range, .. } => {
                assert_eq!(key_range.0, big_min);
                assert_eq!(key_range.1, big_max);
            },
            | other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn test_version_edit_invalid_type() {
        let data = Bytes::from_static(&[0xffu8]);
        assert!(VersionEdit::decode(data).is_err());
    }

    #[test]
    fn test_version_edit_truncated() {
        let edit = VersionEdit::AddL0Segment {
            segment_id: 7,
            key_range: (b"a".to_vec(), b"z".to_vec()),
            size: 4096,
        };
        let full = edit.encode();
        assert!(VersionEdit::decode(full.slice(..8)).is_err());
    }

    #[test]
    fn test_flat_add_remove() {
        use std::sync::Arc;
        let dir = tempfile::tempdir().unwrap();
        let mem = Arc::new(crate::memtable::Memtable::new(1, u64::MAX));
        mem.put(
            crate::encoding::keypair::KeyBytes::new(
                crate::encoding::keypair::DEFAULT_NS,
                Bytes::from_static(b"a"),
                1,
            ),
            crate::encoding::keypair::ValueBytes::new(
                crate::encoding::keypair::DEFAULT_NS,
                Bytes::from_static(b"v"),
            ),
        )
        .unwrap();
        let (segment, min_key, max_key) =
            crate::db::flush::flush_memtable(mem, dir.path().join("1"), 1).unwrap();

        let mut vs = VersionSet::new(0, 0);
        assert_eq!(vs.num_levels(), 0);
        assert_eq!(vs.max_segment_id(), 0);
        vs.add_segment(
            Arc::clone(&segment),
            KeyRange::new(min_key.clone(), max_key.clone(), 1),
        );
        assert_eq!(vs.total_segments, 1);
        assert_eq!(vs.max_segment_id(), 1);
        assert_eq!(vs.segments.len(), vs.key_ranges.len());

        let removed = vs.remove_segment(1).expect("segment removed by id");
        assert_eq!(removed.id(), 1);
        assert_eq!(vs.total_segments, 0);
        assert_eq!(vs.total_size, 0);
        assert!(vs.segments.is_empty() && vs.key_ranges.is_empty());
        assert!(vs.remove_segment(1).is_none());
    }
}
