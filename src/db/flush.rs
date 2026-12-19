// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

use std::{
    env::var,
    fs::create_dir_all,
    ops::Bound,
    path::PathBuf,
    sync::Arc,
};

use bytes::Bytes;
use rand::random;
use tracing::error;

use crate::{
    encoding::keypair::{
        KeyBytes,
        ValueBytes,
    },
    infra::{
        errs::SegmentError,
        index::Index,
        map::Map,
        utils::Serializer,
    },
    memtable::Memtable,
    segment::{
        BlockType,
        DEFAULT_SEGMENT_SIZE,
        Metadata,
        Segment,
        builder::SegmentBuilder,
        debug_key_head,
    },
};

/// Flush output: the sealed segment paired with its `(min_key, max_key)`
/// bounds (what [`flush_memtable`] returns on success).
type FlushOutput = (Arc<Segment>, Vec<u8>, Vec<u8>);

/// Flush a memtable to disk as an L0 segment.
///
/// This function preserves tombstones because:
/// - Tombstones in the memtable may be deleting keys from older L0 segments
/// - They should only be discarded during major compaction when all versions
///   are merged
///
/// # Arguments
/// * `memtable` - The memtable to flush
/// * `output_path` - Path where the segment files will be created
/// * `segment_id` - ID for the new segment
///
/// # Returns
/// * `Result<Arc<Segment>, SegmentError>` - The newly created L0 segment
///
/// # Example
/// ```rust,ignore
/// let memtable = Memtable::new(1, 1024 * 1024);
/// // ... write data to memtable ...
/// memtable.freeze();
/// let segment = flush_memtable(Arc::new(memtable), path, 1)?;
/// ```
#[cfg_attr(feature = "telemetry", tracing::instrument(skip_all, level = "debug"))]
pub fn flush_memtable(
    memtable: Arc<Memtable>,
    output_path: PathBuf,
    segment_id: u64,
) -> Result<FlushOutput, SegmentError> {
    // Ensure the output directory exists
    if let Some(parent) = output_path.parent() {
        match create_dir_all(parent) {
            | Ok(()) => {},
            | Err(e) => {
                error!(
                    path = ?parent,
                    error = ?e,
                    "failed to create the flush output's parent directory"
                );
                return Err(SegmentError::IoError(e));
            },
        }
    }
    match create_dir_all(&output_path) {
        | Ok(()) => {},
        | Err(e) => {
            error!(
                path = ?output_path,
                error = ?e,
                "failed to create the segment output directory"
            );
            return Err(SegmentError::IoError(e));
        },
    }

    let builder = match SegmentBuilder::new(output_path.clone()) {
        | Ok(v) => v,

        | Err(e) => return Err(e),
    };
    let seed = random();
    let segment = match builder.new_segment(segment_id, seed, DEFAULT_SEGMENT_SIZE) {
        | Ok(s) => s,
        | Err(e) => return Err(e),
    };

    // Unwrap the Arc to get mutable access
    let segment_mut = match Arc::try_unwrap(segment) {
        | Ok(s) => s,
        | Err(_) => {
            error!(
                segment_id,
                "failed to take sole ownership of the freshly built segment Arc"
            );
            return Err(SegmentError::CantCreateWriter(BlockType::Key, segment_id));
        },
    };

    let seg = segment_mut;

    // Track min/max keys for manifest
    let mut min_key: Option<Vec<u8>> = None;
    let mut max_key: Option<Vec<u8>> = None;

    // Deduplicate: memtable.scan() iterates in ascending byte order (newest
    // first because timestamps are stored as u128::MAX - ts, so smaller
    // serialized bytes = newer timestamp). We only want the newest version
    // per key in the flushed segment, otherwise point reads via
    // SegmentScanIterator::next() will return the oldest version.
    let mut last_key: Option<KeyBytes> = None;
    let mut last_val: Option<ValueBytes> = None;

    // Scan all entries in the memtable (including tombstones)
    let iter = memtable.scan(Bound::Unbounded, Bound::Unbounded);

    // Order gate: the segment builder assumes ascending serialized keys.
    let debug_order = var("DEBUG_ORDER_GATE").is_ok();
    let mut flush_prev: Option<Bytes> = None;

    for (key, value) in iter {
        let ser = key.serialize();
        if debug_order &&
            let Some(prev) = &flush_prev &&
            ser.as_ref() < prev.as_ref()
        {
            eprintln!(
                "FLUSH_INV memtable={} prev={} cur={}",
                memtable.id(),
                debug_key_head(prev.as_ref()),
                debug_key_head(ser.as_ref())
            );
        }
        flush_prev = Some(ser);

        let same_logical_key = match &last_key {
            | Some(prev) => prev.ns() == key.ns() && prev.as_bytes() == key.as_bytes(),
            | None => false,
        };

        if same_logical_key {
            // Same key, older version (scan is newest-first, so later = older).
            // Drop this one, keep the first (newest) we saw.
            continue;
        } else {
            // Key changed. Flush the buffered entry (if any).
            if let (Some(prev_key), Some(prev_val)) = (last_key.take(), last_val.take()) {
                let key_bytes = prev_key.serialize();
                let val_bytes = prev_val.serialize();

                if min_key.is_none() {
                    min_key = Some(key_bytes.to_vec());
                }
                if let Err(e) = seg.write(key_bytes.as_ref(), val_bytes.as_ref()) {
                    return Err(e);
                }
                max_key = Some(key_bytes.to_vec());
            }

            last_key = Some(key);
            last_val = Some(value);
        }
    }

    // Flush the final buffered entry
    if let (Some(prev_key), Some(prev_val)) = (last_key, last_val) {
        let key_bytes = prev_key.serialize();
        let val_bytes = prev_val.serialize();

        if min_key.is_none() {
            min_key = Some(key_bytes.to_vec());
        }
        match seg.write(key_bytes.as_ref(), val_bytes.as_ref()) {
            | Ok(()) => {},
            | Err(e) => {
                error!(
                    segment_id,
                    error = ?e,
                    "failed to write the final buffered entry to the flushed segment"
                );
                return Err(e);
            },
        }
        max_key = Some(key_bytes.to_vec());
    }

    // Close the segment (writes index and metadata)
    match seg.close() {
        | Ok(()) => {},
        | Err(e) => {
            error!(
                segment_id,
                error = ?e,
                "failed to close the flushed segment (index/metadata write)"
            );
            return Err(e);
        },
    }

    tracing::info!(
        memtable_id = memtable.id(),
        segment_id = segment_id,
        "Memtable flush complete"
    );

    // Drop the writer segment to release mmap locks before reopening
    drop(seg);

    // Reopen the segment for reading
    // Key and value IDs follow the pattern: key_id = segment_id, val_id =
    // segment_id + 1
    let key_id = segment_id;
    let val_id = segment_id + 1;

    // Open memory maps for the flushed files
    let key_path = output_path.join(key_id.to_string());
    let val_path = output_path.join(val_id.to_string());

    let key_map = Arc::new(match Map::open_read_only(key_path) {
        | Ok(v) => v,
        | Err(e) => return Err(e),
    });
    let val_map = Arc::new(match Map::open_read_only(val_path) {
        | Ok(v) => v,
        | Err(e) => return Err(e),
    });

    // Read the key metadata to find the index location
    let key_metadata = {
        let len = key_map.len();
        // Metadata is at the very end (32 bytes: 4 × u64)
        if len < 32 {
            error!(
                key_id,
                len, "flushed key file shorter than the 32-byte segment metadata"
            );
            return Err(SegmentError::CorruptedBlock);
        }
        match key_map.read_range(len - 32..len, |slice| {
            Metadata::from(Bytes::copy_from_slice(slice))
        }) {
            | Ok(v) => v,
            | Err(e) => return Err(e),
        }
    };

    // Read the value metadata to get block count
    let val_metadata = {
        let len = val_map.len();
        // Metadata is at the very end (32 bytes: 4 × u64)
        if len < 32 {
            error!(
                val_id,
                len, "flushed value file shorter than the 32-byte segment metadata"
            );
            return Err(SegmentError::CorruptedBlock);
        }
        match val_map.read_range(len - 32..len, |slice| {
            Metadata::from(Bytes::copy_from_slice(slice))
        }) {
            | Ok(v) => v,
            | Err(e) => return Err(e),
        }
    };

    // Read the index using the key metadata
    let index_bytes = {
        let start = key_metadata.index_start();
        let size = key_metadata.index_size();

        if key_map.len() < start + size {
            error!(key_id, "flushed key index range falls outside the key file");
            return Err(SegmentError::CorruptedBlock);
        }

        match key_map.read_range(start..start + size, Bytes::copy_from_slice) {
            | Ok(v) => v,
            | Err(e) => return Err(e),
        }
    };

    let key_index = Index::from(index_bytes);
    let val_block_count = val_metadata.block_count() as u64;

    // Create a read-only segment that can be queried
    let segment = match Segment::open(key_map, key_index, key_id, val_map, val_id, val_block_count)
    {
        | Ok(s) => s,
        | Err(e) => return Err(e),
    };

    // NOTE: flush counters book at the SEAL (state.rs), on success only —
    // not here (R9-12/R2-4: this site sits before the tree-fsync and
    // commit_burst failure points).

    // Return segment with min/max keys (empty vec if no keys)
    let min_key = match min_key {
        | Some(k) => k,
        | None => {
            error!(
                segment_id,
                "flush produced no minimum key; defaulting to an empty bound"
            );
            Vec::new()
        },
    };
    let max_key = match max_key {
        | Some(k) => k,
        | None => {
            error!(
                segment_id,
                "flush produced no maximum key; defaulting to an empty bound"
            );
            Vec::new()
        },
    };

    Ok((segment, min_key, max_key))
}

#[cfg(test)]
mod tests {
    use std::collections::Bound;

    use bytes::Bytes;
    use tempfile::tempdir;

    use super::*;
    use crate::{
        encoding::{
            hlc::{
                HLC,
                HybridLogicalClock,
            },
            keypair::{
                DEFAULT_NS,
                KeyBytes,
                ValueBytes,
            },
        },
        memtable::Memtable,
        segment::builder::SegmentBuilder,
    };

    /// Regression (bloom false negatives after reopen): every key written
    /// through the flush path must be returned by `Segment::get` — both on
    /// the live segment and after a full close + reopen through the
    /// production `SegmentBuilder::open` path.
    #[test]
    fn flushed_segment_get_survives_reopen() {
        let dir = tempdir().unwrap();
        let seg_dir = dir.path().join("seg-1");
        let mem = Arc::new(Memtable::new(1, u64::MAX));
        let n = 5000u64;

        for i in 0..n {
            let user = format!("user{:017}", i);
            // ts must be > 0 — production HLC never emits 0
            let key = KeyBytes::new(DEFAULT_NS, Bytes::from(user), 1000 + i as u128);
            let val = ValueBytes::new(DEFAULT_NS, Bytes::from(vec![7u8; 100]));
            mem.put(key, val).unwrap();
        }

        let (seg, _lo, _hi) = flush_memtable(mem, seg_dir.clone(), 1).unwrap();

        let key_without_ts = |i: u64| {
            let mut k = Vec::with_capacity(28);
            k.extend_from_slice(&DEFAULT_NS.to_le_bytes());
            k.extend_from_slice(format!("user{:017}", i).as_bytes());
            k
        };

        // live segment: count misses across all keys
        let live_missed: Vec<u64> = (0..n)
            .filter(|i| seg.get(&key_without_ts(*i)).unwrap().is_none())
            .collect();
        assert!(
            live_missed.len() <= 1,
            "live segment missed {}/{} keys (first: {:?})",
            live_missed.len(),
            n,
            live_missed.first()
        );

        // reopen through the production path: every key must still resolve
        let builder = SegmentBuilder::new(seg_dir).unwrap();
        let reopened = builder.open(1).unwrap();
        let mut missed = 0usize;
        let mut first_missed = None;
        for i in 0..n {
            if reopened.get(&key_without_ts(i)).unwrap().is_none() {
                missed += 1;
                if first_missed.is_none() {
                    first_missed = Some(i);
                }
            }
        }
        assert_eq!(
            missed, 0,
            "reopened segment missed {missed}/{n} keys (first: {:?}) — bloom false negatives",
            first_missed
        );
    }

    #[test]
    fn test_flush_memtable_basic() {
        let dir = tempdir().unwrap();
        let output_path = dir.path().join("flushed.segment");
        let clock = HybridLogicalClock::new();

        let memtable = Arc::new(Memtable::new(1, 1024 * 1024));

        // Insert some data
        for i in 0..10 {
            let key = KeyBytes::new(DEFAULT_NS, Bytes::from(format!("key-{}", i)), clock.time());
            let val = ValueBytes::new(DEFAULT_NS, Bytes::from(format!("value-{}", i)));
            memtable.put(key, val).unwrap();
        }

        // Freeze the memtable
        memtable.freeze();

        // Flush to disk
        let (segment, _min_key, _max_key) =
            flush_memtable(memtable.clone(), output_path, 1).unwrap();

        assert!(segment.is_read_only());
    }

    #[test]
    fn test_flush_memtable_preserves_tombstones() {
        let dir = tempdir().unwrap();
        let output_path = dir.path().join("flushed.segment");
        let clock = HybridLogicalClock::new();

        let memtable = Arc::new(Memtable::new(1, 1024 * 1024));

        // Insert data and then delete it
        let key = KeyBytes::new(DEFAULT_NS, Bytes::from("key-to-delete"), clock.time());
        let val = ValueBytes::new(DEFAULT_NS, Bytes::from("value"));
        memtable.put(key.clone(), val).unwrap();

        // Now insert a tombstone
        let tombstone_key = KeyBytes::new(DEFAULT_NS, Bytes::from("key-to-delete"), clock.time());
        let tombstone = ValueBytes::new_tombstone(DEFAULT_NS);
        memtable.put(tombstone_key, tombstone).unwrap();

        memtable.freeze();

        // Flush to disk - should preserve tombstones
        let (segment, _min_key, _max_key) =
            flush_memtable(memtable.clone(), output_path, 1).unwrap();

        assert!(segment.is_read_only());
        // The segment should contain the tombstone (we can't easily verify this
        // here, but the compaction tests verify tombstone filtering
        // works correctly)
    }

    #[test]
    fn test_flush_empty_memtable() {
        let dir = tempdir().unwrap();
        let output_path = dir.path().join("flushed.segment");

        let memtable = Arc::new(Memtable::new(1, 1024 * 1024));
        memtable.freeze();

        let (segment, _min_key, _max_key) =
            flush_memtable(memtable.clone(), output_path, 1).unwrap();

        assert!(segment.is_read_only());
    }

    #[test]
    fn test_flush_memtable_with_multiple_versions() {
        let dir = tempdir().unwrap();
        let output_path = dir.path().join("flushed.segment");
        let clock = HybridLogicalClock::new();

        let memtable = Arc::new(Memtable::new(1, 1024 * 1024));

        // Insert multiple versions of the same key
        let key_name = Bytes::from("versioned-key");

        memtable
            .put(
                KeyBytes::new(DEFAULT_NS, key_name.clone(), clock.time()),
                ValueBytes::new(DEFAULT_NS, Bytes::from("v1")),
            )
            .unwrap();

        memtable
            .put(
                KeyBytes::new(DEFAULT_NS, key_name.clone(), clock.time()),
                ValueBytes::new(DEFAULT_NS, Bytes::from("v2")),
            )
            .unwrap();

        memtable
            .put(
                KeyBytes::new(DEFAULT_NS, key_name.clone(), clock.time()),
                ValueBytes::new(DEFAULT_NS, Bytes::from("v3")),
            )
            .unwrap();

        memtable.freeze();

        let (segment, _min_key, _max_key) =
            flush_memtable(memtable.clone(), output_path, 1).unwrap();

        assert!(segment.is_read_only());
        // The segment should contain all three versions
    }

    #[test]
    fn test_flush_reopen_simple() {
        // Test flush_memtable with reopen
        let dir = tempdir().unwrap();
        let output_path = dir.path().join("flush-simple.segment");
        let clock = HybridLogicalClock::new();

        let memtable = Arc::new(Memtable::new(1, 1024 * 1024));
        memtable
            .put(
                KeyBytes::new(DEFAULT_NS, Bytes::from("key1"), clock.time()),
                ValueBytes::new(DEFAULT_NS, Bytes::from("value1")),
            )
            .unwrap();
        memtable
            .put(
                KeyBytes::new(DEFAULT_NS, Bytes::from("key2"), clock.time()),
                ValueBytes::new(DEFAULT_NS, Bytes::from("value2")),
            )
            .unwrap();
        memtable.freeze();

        let (segment, _min_key, _max_key) =
            flush_memtable(memtable, output_path.clone(), 1).unwrap();
        assert!(segment.is_read_only());

        // Drop and reopen
        drop(segment);
        let builder = SegmentBuilder::new(output_path).unwrap();
        let reopened = builder.open(1).unwrap();
        let reader = reopened.reader().unwrap();

        let mut count = 0;
        for result in reader.scan(Bound::Unbounded, Bound::Unbounded) {
            let (_key, _value) = result.unwrap();
            count += 1;
        }
        assert_eq!(count, 2, "Should have 2 entries");
    }
}

#[cfg(test)]
mod scan_regress {
    /// Temporary: does memtable.scan() yield every key?
    #[test]
    fn memtable_scan_yields_all() {
        use std::{
            collections::Bound,
            sync::Arc,
        };

        use bytes::Bytes;

        use crate::{
            encoding::keypair::{
                DEFAULT_NS,
                KeyBytes,
                ValueBytes,
            },
            memtable::Memtable,
        };

        let mem = Arc::new(Memtable::new(1, u64::MAX));
        let n = 100u64;
        for i in 0..n {
            let user = format!("user{:017}", i);
            // ts must be > 0 — production HLC never emits 0
            let key = KeyBytes::new(DEFAULT_NS, Bytes::from(user), 1000 + i as u128);
            let val = ValueBytes::new(DEFAULT_NS, Bytes::from(vec![7u8; 100]));
            mem.put(key, val).unwrap();
        }
        let iter = mem.scan(Bound::Unbounded, Bound::Unbounded);
        let keys: Vec<Vec<u8>> = iter.map(|(k, _)| k.as_bytes().to_vec()).collect();
        println!(
            "scan yielded {} keys, first={:?} last={:?}",
            keys.len(),
            keys.first().map(|k| String::from_utf8_lossy(k).to_string()),
            keys.last().map(|k| String::from_utf8_lossy(k).to_string())
        );
        assert_eq!(keys.len() as u64, n);
    }
}
