// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Manifest reader for crash recovery
//!
//! The manifest reader parses the MANIFEST file and replays VersionEdit
//! records to reconstruct the LSM-tree state.

use std::{
    fs::File,
    io::Read,
    path::Path,
};

use bytes::Bytes;

use crate::{
    errs::ManifestError,
    levels::VersionSet,
    manifest::{
        EditEntry,
        ManifestHeader,
    },
    version::VersionEdit,
};

/// Manifest reader for recovery
pub struct ManifestReader {
    file: File,
}

/// Replay-quality verdict reported alongside the recovered state. The orphan
/// sweep (compaction engine) may only run when this is `Clean`; every
/// degraded mode must keep on-disk recovery material intact
/// (COMPACTION_UNIFICATION §3.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayQuality {
    /// Every edit decoded, CRC-valid, and applied.
    Clean,
    /// Replay stopped at a truncated/corrupt entry at `offset` — the version
    /// set is a prefix of the true edit history.
    Truncated { offset: u64 },
    /// `count` edits referenced segments that could not be opened and were
    /// skipped during replay.
    SkippedApplies { count: u64 },
}

/// Recovered state plus the replay-quality verdict.
pub struct RecoveredVersionSet {
    pub version_set: Option<VersionSet>,
    pub quality: ReplayQuality,
}

impl ManifestReader {
    /// Open a manifest file for reading
    pub fn open(base_path: &Path) -> Result<Self, ManifestError> {
        let manifest_path = base_path.join("MANIFEST");
        let file = match File::open(manifest_path) {
            | Ok(f) => f,
            | Err(e) => return Err(ManifestError::Io(e)),
        };
        Ok(Self { file })
    }

    /// Read all edits from the manifest
    ///
    /// Returns all successfully parsed edits. If corruption is encountered,
    /// returns edits up to the corruption point.
    /// Reads all edits and reports where replay stopped: `truncated_at` is
    /// `Some(offset)` when the tail could not be decoded (torn write or
    /// corruption at a known offset). The engine's sweep gate consumes this
    /// — a truncated manifest means the recovered state is a *prefix* and
    /// unreferenced on-disk material may still be recovery evidence.
    pub fn read_all_edits_with_quality(
        &mut self,
    ) -> Result<(Vec<VersionEdit>, Option<u64>), ManifestError> {
        let mut buf = Vec::new();
        if let Err(e) = self.file.read_to_end(&mut buf) {
            return Err(ManifestError::Io(e));
        }

        if buf.len() < 48 {
            return Err(ManifestError::CorruptedHeader);
        }

        // Parse and validate header
        let header_bytes = Bytes::copy_from_slice(&buf[0..48]);
        let header = match ManifestHeader::decode(header_bytes) {
            | Ok(h) => h,
            | Err(e) => return Err(e),
        };

        if !header.crc_enabled() {
            // For now, we require CRC to be enabled
            return Err(ManifestError::CorruptedHeader);
        }

        let mut edits = Vec::new();
        let mut offset = 48;

        // Parse edit entries
        while offset < buf.len() {
            let remaining = Bytes::copy_from_slice(&buf[offset..]);

            match EditEntry::decode(remaining) {
                | Ok((entry, bytes_read)) => {
                    // Decode the VersionEdit from the payload
                    match VersionEdit::decode(entry.payload) {
                        | Ok(edit) => {
                            edits.push(edit);
                            offset += bytes_read;
                        },
                        | Err(e) => {
                            // never silently truncate the
                            // edit log and replay a prefix. A bad edit at a
                            // known offset means the manifest is not fully
                            // interpretable — fail the open loudly instead of
                            // silently dropping this and every later edit.
                            return Err(ManifestError::CorruptEntry {
                                offset: offset as u64,
                                reason: format!("version edit failed to decode: {e}"),
                            });
                        },
                    }
                },
                | Err(e) => {
                    // a remaining tail shorter than one minimal entry framing
                    // (type + varint + crc32 = 6 bytes) is a crashed manifest
                    // append: replay the prefix and report it as truncated.
                    // Anything else is corruption at a known offset — hard
                    // error (M0 contract).
                    if buf.len() - offset < 6 {
                        return Ok((edits, Some(offset as u64)));
                    }
                    return Err(ManifestError::CorruptEntry {
                        offset: offset as u64,
                        reason: format!("entry framing/CRC failed: {e}"),
                    });
                },
            }
        }

        Ok((edits, None))
    }

    /// [`Self::recover_version_set`] plus the replay-quality verdict required
    /// by the compaction engine's orphan-sweep gate. The sole production
    /// caller is `DbStorageState::new` (state.rs); the change is
    /// compile-forced at that site.
    pub fn recover_with_quality(
        base_path: &Path,
        num_levels: usize,
    ) -> Result<RecoveredVersionSet, ManifestError> {
        let manifest_path = base_path.join("MANIFEST");

        if !manifest_path.exists() {
            return Ok(RecoveredVersionSet {
                version_set: None,
                quality: ReplayQuality::Clean,
            });
        }

        let mut reader = match Self::open(base_path) {
            | Ok(r) => r,
            | Err(e) => return Err(e),
        };
        let (edits, truncated_at) = match reader.read_all_edits_with_quality() {
            | Ok(e) => e,
            | Err(e) => return Err(e),
        };

        if edits.is_empty() {
            let quality = match truncated_at {
                | Some(offset) => ReplayQuality::Truncated { offset },
                | None => ReplayQuality::Clean,
            };
            return Ok(RecoveredVersionSet {
                version_set: Some(VersionSet::new(0, num_levels)),
                quality,
            });
        }

        // Create initial version set
        let mut version = VersionSet::new(0, num_levels);

        // Apply all edits. An apply failure means a referenced segment could
        // not be opened. Two very different cases hide in there (
        //
        // 1. Benign: the segment was superseded by a later compaction edit
        // (RemoveL0Segment/RemoveSegment) and reclaimed — replay eager-
        // opens every historical Add edit, so cleaned-up intermediates
        // fail here but must NOT fail the open.
        // 2. Fatal: the segment is still LIVE in the final version set and
        // its data is missing — a real hole (possibly reclaimed while
        // the manifest lost its edit). Fail the open loudly.
        let mut failed_adds: Vec<(Option<u8>, u64)> = Vec::new();
        let mut skipped_applies: u64 = 0;
        for edit in edits {
            match edit.apply(&mut version, base_path) {
                | Ok(()) => {},
                | Err(e) => match edit {
                    | VersionEdit::AddL0Segment { segment_id, .. } => {
                        tracing::warn!(segment_id, error = ?e, "manifest replay: L0 segment unopenable");
                        skipped_applies += 1;
                        failed_adds.push((None, segment_id));
                    },
                    | VersionEdit::AddSegment {
                        level, segment_id, ..
                    } => {
                        tracing::warn!(segment_id, level, error = ?e, "manifest replay: segment unopenable");
                        skipped_applies += 1;
                        failed_adds.push((Some(level), segment_id));
                    },
                    | other => {
                        tracing::warn!(error = ?e, edit = ?other, "manifest replay: edit failed to apply");
                    },
                },
            }
        }

        // final-state integrity: a failed ADD whose segment is still
        // live in the recovered version is missing data — refuse to open.
        for (level, segment_id) in failed_adds {
            let live = match level {
                | None => version
                    .l0_key_ranges
                    .iter()
                    .any(|r| r.segment_id == segment_id),
                // levels[] is indexed by level_num - 1 (R3-3: the historical
                // `get(lvl as usize)` checked one level too high, making the
                // integrity check dead code for every Leveled level)
                | Some(lvl) => lvl
                    .checked_sub(1)
                    .and_then(|idx| version.levels.get(idx as usize))
                    .is_some_and(|l| l.key_ranges.iter().any(|r| r.segment_id == segment_id)),
            };
            if live {
                return Err(ManifestError::CorruptEntry {
                    offset: 0,
                    reason: format!(
                        "segment {segment_id} is referenced by the recovered state but its \
                         files are missing or unreadable — refusing to open (on-disk state \
                         preserved for recovery)"
                    ),
                });
            }
        }

        let quality = if skipped_applies > 0 {
            ReplayQuality::SkippedApplies {
                count: skipped_applies,
            }
        } else {
            ReplayQuality::Clean
        };

        Ok(RecoveredVersionSet {
            version_set: Some(version),
            quality,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use tempfile::TempDir;

    use super::*;
    use crate::{
        manifest_writer::ManifestWriter,
        version::VersionEdit,
    };

    #[test]
    fn test_read_empty_manifest() {
        let temp_dir = TempDir::new().unwrap();

        // Create empty manifest
        let _writer = ManifestWriter::create(temp_dir.path().to_path_buf(), 0).unwrap();

        // Read it back
        let mut reader = ManifestReader::open(temp_dir.path()).unwrap();
        let (edits, _quality_offset) = reader.read_all_edits_with_quality().unwrap();

        assert_eq!(edits.len(), 0);
    }

    #[test]
    fn test_read_single_edit() {
        let temp_dir = TempDir::new().unwrap();

        // Write one edit
        {
            let mut writer = ManifestWriter::create(temp_dir.path().to_path_buf(), 0).unwrap();
            let edit = VersionEdit::UpdateSequence { sequence: 42 };
            writer.append_edit(&edit).unwrap();
            writer.sync().unwrap();
        }

        // Read it back
        let mut reader = ManifestReader::open(temp_dir.path()).unwrap();
        let (edits, _quality_offset) = reader.read_all_edits_with_quality().unwrap();

        assert_eq!(edits.len(), 1);
        match &edits[0] {
            | VersionEdit::UpdateSequence { sequence } => assert_eq!(*sequence, 42),
            | _ => panic!("wrong edit type"),
        }
    }

    #[test]
    fn test_read_multiple_edits() {
        let temp_dir = TempDir::new().unwrap();

        // Write multiple edits
        {
            let mut writer = ManifestWriter::create(temp_dir.path().to_path_buf(), 0).unwrap();

            writer
                .append_edit(&VersionEdit::AddL0Segment {
                    segment_id: 1,
                    key_range: (b"a".to_vec(), b"z".to_vec()),
                    size: 1000,
                })
                .unwrap();

            writer
                .append_edit(&VersionEdit::AddSegment {
                    level: 1,
                    segment_id: 2,
                    key_range: (b"a".to_vec(), b"m".to_vec()),
                    size: 2000,
                })
                .unwrap();

            writer
                .append_edit(&VersionEdit::RemoveSegment {
                    level: 1,
                    segment_id: 2,
                })
                .unwrap();

            writer.sync().unwrap();
        }

        // Read them back
        let mut reader = ManifestReader::open(temp_dir.path()).unwrap();
        let (edits, _quality_offset) = reader.read_all_edits_with_quality().unwrap();

        assert_eq!(edits.len(), 3);
    }

    #[test]
    fn test_recover_version_set_no_manifest() {
        let temp_dir = TempDir::new().unwrap();

        let result = ManifestReader::recover_with_quality(temp_dir.path(), 7)
            .unwrap()
            .version_set;
        assert!(result.is_none());
    }

    #[test]
    fn test_recover_version_set_empty() {
        let temp_dir = TempDir::new().unwrap();

        // Create empty manifest
        {
            let _writer = ManifestWriter::create(temp_dir.path().to_path_buf(), 0).unwrap();
        }

        let result = ManifestReader::recover_with_quality(temp_dir.path(), 7)
            .unwrap()
            .version_set;
        assert!(result.is_some());

        let version = result.unwrap();
        assert_eq!(version.sequence, 0);
    }

    #[test]
    fn test_recover_version_set_with_sequence() {
        let temp_dir = TempDir::new().unwrap();

        // Write sequence update
        {
            let mut writer = ManifestWriter::create(temp_dir.path().to_path_buf(), 0).unwrap();
            writer
                .append_edit(&VersionEdit::UpdateSequence { sequence: 123 })
                .unwrap();
            writer.sync().unwrap();
        }

        let result = ManifestReader::recover_with_quality(temp_dir.path(), 7)
            .unwrap()
            .version_set;
        let version = result.unwrap();
        assert_eq!(version.sequence, 123);
    }

    #[test]
    fn test_corrupted_entry_stops_parsing() {
        let temp_dir = TempDir::new().unwrap();
        let manifest_path = temp_dir.path().join("MANIFEST");

        // Write valid edits then corrupt the file
        {
            let mut writer = ManifestWriter::create(temp_dir.path().to_path_buf(), 0).unwrap();
            writer
                .append_edit(&VersionEdit::UpdateSequence { sequence: 1 })
                .unwrap();
            writer
                .append_edit(&VersionEdit::UpdateSequence { sequence: 2 })
                .unwrap();
            writer.sync().unwrap();
        }

        // Append garbage to the file
        {
            use std::{
                fs::OpenOptions,
                io::Write,
            };

            let mut file = OpenOptions::new()
                .append(true)
                .open(&manifest_path)
                .unwrap();
            file.write_all(&[0xff; 100]).unwrap();
        }

        // corruption is a hard error naming the
        // offset — never a silent prefix replay.
        let mut reader = ManifestReader::open(temp_dir.path()).unwrap();
        let err = reader.read_all_edits_with_quality().unwrap_err();
        match err {
            | ManifestError::CorruptEntry { offset, reason } => {
                assert!(offset >= 48, "corruption is past the header");
                assert!(reason.contains("framing/CRC"));
            },
            | other => panic!("expected CorruptEntry, got {other:?}"),
        }
    }

    /// an unknown edit type must also hard-fail (the type byte is
    /// outside the entry CRC, so skipping "unknown but CRC-valid" could
    /// silently drop a live edit whose type byte flipped).
    #[test]
    fn test_unknown_edit_type_hard_fails() {
        use bytes::{
            BufMut,
            BytesMut,
        };

        let temp_dir = TempDir::new().unwrap();
        {
            let mut writer = ManifestWriter::create(temp_dir.path().to_path_buf(), 0).unwrap();
            writer
                .append_edit(&VersionEdit::UpdateSequence { sequence: 1 })
                .unwrap();
            writer.sync().unwrap();

            // hand-craft an entry with an unknown type but a valid CRC over
            // its payload: the reader must still reject it
            let payload = {
                let mut b = BytesMut::new();
                b.put_u8(0x99);
                b.freeze()
            };
            let entry = crate::manifest::EditEntry::new(0x99, payload);
            let mut file = std::fs::OpenOptions::new()
                .append(true)
                .open(temp_dir.path().join("MANIFEST"))
                .unwrap();
            file.write_all(&entry.encode()).unwrap();
            file.sync_all().unwrap();
        }

        let mut reader = ManifestReader::open(temp_dir.path()).unwrap();
        let err = reader.read_all_edits_with_quality().unwrap_err();
        assert!(matches!(err, ManifestError::CorruptEntry { .. }));
    }

    /// a missing manifest still means a fresh database (no error).
    #[test]
    fn test_missing_manifest_is_fresh_start() {
        let temp_dir = TempDir::new().unwrap();
        let result = ManifestReader::recover_with_quality(temp_dir.path(), 7)
            .unwrap()
            .version_set;
        assert!(
            result.is_none(),
            "missing manifest ⇒ Ok(None): a fresh start"
        );
    }
}

#[cfg(test)]
mod probe_regress {
    /// Temporary diagnostic: replay the real benchmark DB and inspect level
    /// navigation (find_segment_for_key_binary) for a scan-visible key.
    #[test]
    fn probe_real_manifest_navigation() {
        use crate::{
            manifest_reader::ManifestReader,
            version::VersionEdit,
        };
        let base = std::path::Path::new("/tmp/cesiumdb_read");
        if !base.exists() {
            return; // probe DB absent — nothing to inspect
        }
        let recovered = ManifestReader::recover_with_quality(base, 7).unwrap();
        let version = recovered.version_set.expect("version present");
        println!(
            "quality={:?} l0={} total_segments={:?}",
            recovered.quality,
            version.l0.len(),
            version
                .levels
                .iter()
                .map(|l| l.segments.len())
                .collect::<Vec<_>>()
        );

        // bookkeeping live-set: pure add/remove accounting, no opens
        let mut reader2 = ManifestReader::open(base).unwrap();
        let (edits2, _) = reader2.read_all_edits_with_quality().unwrap();
        let mut live: std::collections::HashMap<u64, u64> = std::collections::HashMap::new();
        let mut kind_counts = std::collections::BTreeMap::new();
        for e in &edits2 {
            *kind_counts
                .entry(format!("{:?}", std::mem::discriminant(e)))
                .or_insert(0) += 1;
            match e {
                | VersionEdit::AddL0Segment {
                    segment_id, size, ..
                } => {
                    live.insert(*segment_id, *size);
                },
                | VersionEdit::AddSegment {
                    segment_id, size, ..
                } => {
                    live.insert(*segment_id, *size);
                },
                | VersionEdit::RemoveL0Segment { segment_id } => {
                    live.remove(segment_id);
                },
                | VersionEdit::RemoveSegment { segment_id, .. } => {
                    live.remove(segment_id);
                },
                | _ => {},
            }
        }
        let live_bytes: u64 = live.values().sum();
        println!(
            "bookkeeping live: {} segments, {} bytes; edit kinds: {:?}",
            live.len(),
            live_bytes,
            kind_counts
        );

        // sample ranges per level
        for level in &version.levels {
            println!(
                "L{}: segments={} ranges={} first_range={:?}",
                level.level_num,
                level.segments.len(),
                level.key_ranges.len(),
                level
                    .key_ranges
                    .first()
                    .map(|r| (r.segment_id, r.start.len(), r.end.len()))
            );
        }

        // the probe key: ns 0 + "user1000000000000000"
        let mut key = vec![0u8; 8];
        key.extend_from_slice(b"user1000000000000000");
        for level in &version.levels {
            let hit = level.find_segment_for_key_binary(&key);
            println!(
                "L{} binary_search({:?}) = {:?}",
                level.level_num,
                key.len(),
                hit
            );
        }
    }
}

#[cfg(test)]
mod probe_regress2 {
    #[test]
    fn probe_read_probe_db_manifest() {
        use crate::manifest_reader::ManifestReader;
        let base = std::path::Path::new("/tmp/read_probe_db");
        if !base.exists() {
            return;
        }
        let recovered = ManifestReader::recover_with_quality(base, 7).unwrap();
        println!(
            "read_probe_db: quality={:?} l0={:?} per_level={:?}",
            recovered.quality,
            recovered.version_set.as_ref().map(|v| v.l0.len()),
            recovered.version_set.as_ref().map(|v| v
                .levels
                .iter()
                .map(|l| l.segments.len())
                .collect::<Vec<_>>())
        );
        let _ = ManifestReader::open(base);
    }
}

#[cfg(test)]
mod probe_regress3 {
    #[test]
    fn probe_skipped_segment_reasons() {
        use crate::{
            manifest_reader::ManifestReader,
            version::VersionEdit,
        };
        let base = std::path::Path::new("/tmp/cesiumdb_read");
        if !base.exists() {
            return;
        }
        let mut reader = ManifestReader::open(base).unwrap();
        let (edits, truncated) = reader.read_all_edits_with_quality().unwrap();
        println!("truncated_at={:?} edits={}", truncated, edits.len());
        let mut fails = 0usize;
        for edit in &edits {
            if let Err(e) = edit.apply(&mut crate::levels::VersionSet::new(0, 7), base) {
                fails += 1;
                {
                    let (lvl, sid, empty_range) = match edit {
                        | VersionEdit::AddL0Segment { segment_id, .. } => (0u8, *segment_id, false),
                        | VersionEdit::AddSegment {
                            level,
                            segment_id,
                            key_range,
                            ..
                        } => (*level, *segment_id, key_range.0.is_empty()),
                        | _ => continue,
                    };
                    // where is the file, if anywhere?
                    let mut loc = String::from("NOWHERE");
                    for cand in [
                        format!("segments/{}", sid),
                        format!("L1/segments/{}", sid),
                        format!("L2/segments/{}", sid),
                        format!("L3/segments/{}", sid),
                        format!("L4/segments/{}", sid),
                    ] {
                        if base.join(&cand).exists() {
                            loc = cand.clone();
                            break;
                        }
                    }
                    println!(
                        "FAIL L{} seg={} empty_range={} file={} err={}",
                        lvl, sid, empty_range, loc, e
                    );
                }
            }
        }
        println!("total failed applies: {fails}");
    }
}
