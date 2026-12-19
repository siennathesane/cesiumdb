// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! WAL on-disk format.
//!
//! Everything in this module is a **frozen format contract**: the byte layout,
//! the constants, and the reader's torn-tail semantics are stable and must not
//! change without a format-version bump in [`FILE_HEADER_MAGIC`].
//!
//! # Layout
//!
//! ```text
//! wal/wal-{memtable_id:020}.log one file per memtable generation
//! wal/wal-{memtable_id:020}.log.{part} continuation after wal_segment_size
//! wal/wal-{memtable_id:020}.log.corrupt forensics remnant (never replayed)
//! wal/HIGHWATER GC high-water mark
//! wal/LOCK flock'd by the owning process
//! ```
//!
//! # Physical records
//!
//! Files are sequences of 32 KiB blocks. Each record fragment has a 7-byte
//! header: `crc32c(type ‖ payload) | len(u16 LE) | rtype(u8)`. Fragment types
//! are Full/First/Middle/Last (LevelDB-style); a logical record — one write
//! batch — may be fragmented across blocks. Block tails shorter than a header
//! are zero-padded and skipped (`length == 0`).
//!
//! # Torn-tail semantics (frozen)
//!
//! The reader stops a file at the **first** fragment whose CRC fails, whose
//! type is invalid, or which is truncated; the file's valid end is the offset
//! just after the last good record. There is no resynchronization, no skip-
//! and-continue within a file: a batch record is atomic on replay.

use std::path::Path;

use bytes::{
    BufMut,
    Bytes,
    BytesMut,
};
use crc32c::{
    crc32c,
    crc32c_append,
};
use tracing::error;

use crate::{
    encoding::keypair::{
        KeyBytes,
        ValueBytes,
    },
    infra::errs::WalError,
};

/// Magic for WAL file headers: "CESIWAL1".
pub const FILE_HEADER_MAGIC: &[u8; 8] = b"CESIWAL1";
/// On-disk format version. Bump on any layout change.
pub const FILE_FORMAT_VERSION: u32 = 1;
/// Header size in bytes (magic 8 + version 4 + flags 4 + memtable_id 8 +
/// created_hlc 8 + reserved 16).
pub const FILE_HEADER_SIZE: usize = 48;
/// Physical block size (LevelDB convention; frozen).
pub const BLOCK_SIZE: usize = 32 * 1024;
/// Fragment header: crc32c u32 + length u16 + rtype u8.
pub const FRAGMENT_HEADER_SIZE: usize = 4 + 2 + 1;
/// Maximum payload bytes per fragment.
pub const MAX_FRAGMENT_PAYLOAD: usize = BLOCK_SIZE - FRAGMENT_HEADER_SIZE;

pub const FRAGMENT_TYPE_FULL: u8 = 1;
pub const FRAGMENT_TYPE_FIRST: u8 = 2;
pub const FRAGMENT_TYPE_MIDDLE: u8 = 3;
pub const FRAGMENT_TYPE_LAST: u8 = 4;

/// Filename for a memtable generation's base part.
pub fn file_name(memtable_id: u64) -> String {
    format!("wal-{memtable_id:020}.log")
}

/// Filename for a memtable generation's `part` continuation.
pub fn part_file_name(memtable_id: u64, part: usize) -> String {
    format!("wal-{memtable_id:020}.log.{part}")
}

/// Forensics remnant filename.
pub fn corrupt_file_name(memtable_id: u64, part: Option<usize>) -> String {
    match part {
        | Some(p) => format!("wal-{memtable_id:020}.log.{p}.corrupt"),
        | None => format!("wal-{memtable_id:020}.log.corrupt"),
    }
}

/// Parses a WAL file name into `(memtable_id, Some(part))`, or `(id, None)`
/// for base parts. Returns `None` for anything else — `.corrupt` files, other
/// files, foreign names.
///
/// Frozen rule: the replay glob accepts only
/// `wal-[0-9]*.log` and `wal-[0-9]*.log.[0-9]+`; `.corrupt` never replays.
pub fn parse_file_name(name: &str) -> Option<(u64, Option<usize>)> {
    let stripped = name.strip_prefix("wal-");
    let rest = match stripped {
        | Some(rest) => rest,
        | None => return None,
    };
    let (id_str, part) = match rest.split_once(".log.") {
        | Some((id, part)) => (id, Some(part)),
        | None => match rest.strip_suffix(".log") {
            | Some(id) => (id, None),
            | None => return None,
        },
    };
    if id_str.is_empty() || !id_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let id: u64 = match id_str.parse() {
        | Ok(id) => id,
        | Err(_) => return None,
    };
    match part {
        | None => Some((id, None)),
        | Some(p) => {
            if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let p = match p.parse::<usize>() {
                | Ok(p) => p,
                | Err(_) => return None,
            };
            Some((id, Some(p)))
        },
    }
}

/// File header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileHeader {
    pub version: u32,
    /// bit0: crc32c in use (always 1 today)
    pub flags: u32,
    /// Generation this file belongs to. Recovery cross-checks against the
    /// filename; a mismatch is treated as corruption.
    pub memtable_id: u64,
    /// Wall clock at creation (forensics only — never used for ordering).
    pub created_hlc: u64,
}

pub const FLAG_CRC32C: u32 = 1;

impl FileHeader {
    pub fn new(memtable_id: u64, created_hlc: u64) -> Self {
        FileHeader {
            version: FILE_FORMAT_VERSION,
            flags: FLAG_CRC32C,
            memtable_id,
            created_hlc,
        }
    }

    pub fn encode(&self) -> Bytes {
        let mut buf = BytesMut::with_capacity(FILE_HEADER_SIZE);
        buf.put_slice(FILE_HEADER_MAGIC);
        buf.put_u32_le(self.version);
        buf.put_u32_le(self.flags);
        buf.put_u64_le(self.memtable_id);
        buf.put_u64_le(self.created_hlc);
        buf.put_slice(&[0u8; FILE_HEADER_SIZE - 8 - 4 - 4 - 8 - 8]);
        debug_assert_eq!(buf.len(), FILE_HEADER_SIZE);
        buf.freeze()
    }

    /// Decodes and validates a header: magic, version, CRC flag, and (per
    /// ) agreement with the file's memtable id.
    pub fn decode(bytes: &[u8], expected_memtable_id: u64) -> Result<FileHeader, WalError> {
        if bytes.len() < FILE_HEADER_SIZE {
            error!(len = bytes.len(), "wal file header truncated");
            return Err(WalError::CorruptedRecord {
                file: String::new(),
                offset: 0,
                reason: format!(
                    "file header truncated: {} < {FILE_HEADER_SIZE} bytes",
                    bytes.len()
                ),
            });
        }
        if &bytes[0..8] != FILE_HEADER_MAGIC {
            error!(magic = ?&bytes[0..8], "wal file header magic mismatch");
            return Err(WalError::CorruptedRecord {
                file: String::new(),
                offset: 0,
                reason: format!("bad magic {:?}", &bytes[0..8]),
            });
        }
        let version = u32::from_le_bytes(match bytes[8..12].try_into() {
            | Ok(b) => b,
            | Err(_) => unreachable!("slice length statically guaranteed"),
        });
        if version != FILE_FORMAT_VERSION {
            error!(version, "unsupported wal file format version");
            return Err(WalError::CorruptedRecord {
                file: String::new(),
                offset: 0,
                reason: format!("unsupported format version {version}"),
            });
        }
        let flags = u32::from_le_bytes(match bytes[12..16].try_into() {
            | Ok(b) => b,
            | Err(_) => unreachable!("slice length statically guaranteed"),
        });
        if flags & FLAG_CRC32C == 0 {
            error!("wal file header missing crc32c flag");
            return Err(WalError::CorruptedRecord {
                file: String::new(),
                offset: 0,
                reason: "crc32c flag not set".into(),
            });
        }
        let memtable_id = u64::from_le_bytes(match bytes[16..24].try_into() {
            | Ok(b) => b,
            | Err(_) => unreachable!("slice length statically guaranteed"),
        });
        if memtable_id != expected_memtable_id {
            error!(
                memtable_id,
                expected_memtable_id, "wal file header memtable id does not match file name"
            );
            return Err(WalError::CorruptedRecord {
                file: String::new(),
                offset: 0,
                reason: format!(
                    "header memtable id {memtable_id} does not match file name id \
                     {expected_memtable_id}"
                ),
            });
        }
        let created_hlc = u64::from_le_bytes(match bytes[24..32].try_into() {
            | Ok(b) => b,
            | Err(_) => unreachable!("slice length statically guaranteed"),
        });
        Ok(FileHeader {
            version,
            flags,
            memtable_id,
            created_hlc,
        })
    }
}

/// One write batch, in logical op form. Namespaces and
/// tombstone flags are explicit; memtable-serialized forms are never logged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WalOp {
    Put {
        ns: u64,
        ts: u128,
        key: Bytes,
        value: Bytes,
    },
    Delete {
        ns: u64,
        ts: u128,
        key: Bytes,
    },
}

/// Takes `n` bytes off the front of `data`, erroring on truncation with the
/// frozen mid-decode corruption error (same log fields as before).
fn take_slice<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8], WalError> {
    if data.len() < n {
        error!(
            need = n,
            have = data.len(),
            "wal op payload truncated mid-decode"
        );
        return Err(WalError::CorruptedRecord {
            file: String::new(),
            offset: 0,
            reason: "truncated op payload".into(),
        });
    }
    let (head, tail) = data.split_at(n);
    *data = tail;
    Ok(head)
}

/// Takes a fixed-width little-endian field off the front of `data`; the
/// slice length is statically guaranteed by `N`.
fn take_le<const N: usize>(data: &mut &[u8]) -> Result<[u8; N], WalError> {
    let head = match take_slice(data, N) {
        | Ok(head) => head,
        | Err(e) => return Err(e),
    };
    match head.try_into() {
        | Ok(field) => Ok(field),
        | Err(_) => unreachable!("slice length statically guaranteed"),
    }
}

impl WalOp {
    pub fn ns(&self) -> u64 {
        match self {
            | WalOp::Put { ns, .. } | WalOp::Delete { ns, .. } => *ns,
        }
    }

    pub fn ts(&self) -> u128 {
        match self {
            | WalOp::Put { ts, .. } | WalOp::Delete { ts, .. } => *ts,
        }
    }

    pub fn key(&self) -> &Bytes {
        match self {
            | WalOp::Put { key, .. } | WalOp::Delete { key, .. } => key,
        }
    }

    pub fn tombstone(&self) -> bool {
        matches!(self, WalOp::Delete { .. })
    }

    /// Serialized size: op(1) + ns(8) + ts(16) + klen(4) + key + tomb(1) +
    /// vlen(4) + value.
    pub fn encoded_len(&self) -> usize {
        1 + 8 +
            16 +
            4 +
            match self {
                | WalOp::Put { key, value, .. } => key.len() + 1 + 4 + value.len(),
                | WalOp::Delete { key, .. } => key.len() + 1 + 4,
            }
    }

    pub fn encode(&self, buf: &mut BytesMut) {
        match self {
            | WalOp::Put { ns, ts, key, value } => {
                buf.put_u8(1);
                buf.put_u64_le(*ns);
                buf.put_u128_le(*ts);
                buf.put_u32_le(key.len() as u32);
                buf.put_slice(key);
                buf.put_u8(0);
                buf.put_u32_le(value.len() as u32);
                buf.put_slice(value);
            },
            | WalOp::Delete { ns, ts, key } => {
                buf.put_u8(2);
                buf.put_u64_le(*ns);
                buf.put_u128_le(*ts);
                buf.put_u32_le(key.len() as u32);
                buf.put_slice(key);
                buf.put_u8(1);
                buf.put_u32_le(0);
            },
        }
    }

    pub fn decode(data: &mut &[u8]) -> Result<WalOp, WalError> {
        let op = match take_slice(data, 1) {
            | Ok(op) => op[0],
            | Err(e) => return Err(e),
        };
        match op {
            | 1 => {
                let ns = u64::from_le_bytes(match take_le::<8>(data) {
                    | Ok(b) => b,
                    | Err(e) => return Err(e),
                });
                let ts = u128::from_le_bytes(match take_le::<16>(data) {
                    | Ok(b) => b,
                    | Err(e) => return Err(e),
                });
                let klen = u32::from_le_bytes(match take_le::<4>(data) {
                    | Ok(b) => b,
                    | Err(e) => return Err(e),
                }) as usize;
                let key_bytes = match take_slice(data, klen) {
                    | Ok(key) => key,
                    | Err(e) => return Err(e),
                };
                let key = Bytes::copy_from_slice(key_bytes);
                let tomb = match take_slice(data, 1) {
                    | Ok(tomb) => tomb[0],
                    | Err(e) => return Err(e),
                };
                let vlen = u32::from_le_bytes(match take_le::<4>(data) {
                    | Ok(b) => b,
                    | Err(e) => return Err(e),
                }) as usize;
                let value_bytes = match take_slice(data, vlen) {
                    | Ok(value) => value,
                    | Err(e) => return Err(e),
                };
                let value = Bytes::copy_from_slice(value_bytes);
                if tomb != 0 {
                    error!("wal put op carries the tombstone flag");
                    return Err(WalError::CorruptedRecord {
                        file: String::new(),
                        offset: 0,
                        reason: "put op with tombstone flag set".into(),
                    });
                }
                Ok(WalOp::Put { ns, ts, key, value })
            },
            | 2 => {
                let ns = u64::from_le_bytes(match take_le::<8>(data) {
                    | Ok(b) => b,
                    | Err(e) => return Err(e),
                });
                let ts = u128::from_le_bytes(match take_le::<16>(data) {
                    | Ok(b) => b,
                    | Err(e) => return Err(e),
                });
                let klen = u32::from_le_bytes(match take_le::<4>(data) {
                    | Ok(b) => b,
                    | Err(e) => return Err(e),
                }) as usize;
                let key_bytes = match take_slice(data, klen) {
                    | Ok(key) => key,
                    | Err(e) => return Err(e),
                };
                let key = Bytes::copy_from_slice(key_bytes);
                let tomb = match take_slice(data, 1) {
                    | Ok(tomb) => tomb[0],
                    | Err(e) => return Err(e),
                };
                let _vlen = u32::from_le_bytes(match take_le::<4>(data) {
                    | Ok(b) => b,
                    | Err(e) => return Err(e),
                });
                if tomb != 1 {
                    error!("wal delete op is missing the tombstone flag");
                    return Err(WalError::CorruptedRecord {
                        file: String::new(),
                        offset: 0,
                        reason: "delete op without tombstone flag".into(),
                    });
                }
                Ok(WalOp::Delete { ns, ts, key })
            },
            | other => {
                error!(op = other, "unknown wal op discriminant");
                Err(WalError::CorruptedRecord {
                    file: String::new(),
                    offset: 0,
                    reason: format!("unknown op discriminant {other}"),
                })
            },
        }
    }
}

/// Encodes a batch into the logical record payload (batch header + ops).
pub fn encode_batch(ops: &[WalOp]) -> Bytes {
    let total: usize = ops.iter().map(WalOp::encoded_len).sum();
    let mut buf = BytesMut::with_capacity(8 + total);
    buf.put_u32_le(ops.len() as u32);
    buf.put_u32_le(0); // reserved
    for op in ops {
        op.encode(&mut buf);
    }
    buf.freeze()
}

/// Encodes a write batch — the memtable-facing `(KeyBytes, ValueBytes)`
/// form — directly into the logical record payload. Appends into `buf`
/// (cleared first); allocation-free once `buf`'s capacity suffices — the
/// in-place form used by the slot-pool WAL queue. Byte-identical to
/// [`encode_batch_kv`].
pub fn encode_batch_kv_into(batch: &[(KeyBytes, ValueBytes)], buf: &mut Vec<u8>) {
    buf.clear();
    buf.extend_from_slice(&(batch.len() as u32).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
    for (k, v) in batch {
        if v.is_tombstone() {
            buf.push(2);
            buf.extend_from_slice(&k.ns().to_le_bytes());
            buf.extend_from_slice(&k.ts().to_le_bytes());
            buf.extend_from_slice(&(k.as_bytes().len() as u32).to_le_bytes());
            buf.extend_from_slice(&k.as_bytes());
            buf.push(1);
            buf.extend_from_slice(&0u32.to_le_bytes());
        } else {
            buf.push(1);
            buf.extend_from_slice(&k.ns().to_le_bytes());
            buf.extend_from_slice(&k.ts().to_le_bytes());
            buf.extend_from_slice(&(k.as_bytes().len() as u32).to_le_bytes());
            buf.extend_from_slice(&k.as_bytes());
            buf.push(0);
            buf.extend_from_slice(&(v.as_bytes().len() as u32).to_le_bytes());
            buf.extend_from_slice(&v.as_bytes());
        }
    }
}

/// Encodes a batch of WalOps into `buf` (cleared first) — the in-place
/// form of [`encode_batch`]. Byte-identical.
pub fn encode_batch_into(ops: &[WalOp], buf: &mut Vec<u8>) {
    buf.clear();
    buf.extend_from_slice(&(ops.len() as u32).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
    for op in ops {
        match op {
            | WalOp::Put { ns, ts, key, value } => {
                buf.push(1);
                buf.extend_from_slice(&ns.to_le_bytes());
                buf.extend_from_slice(&ts.to_le_bytes());
                buf.extend_from_slice(&(key.len() as u32).to_le_bytes());
                buf.extend_from_slice(key);
                buf.push(0);
                buf.extend_from_slice(&(value.len() as u32).to_le_bytes());
                buf.extend_from_slice(value);
            },
            | WalOp::Delete { ns, ts, key } => {
                buf.push(2);
                buf.extend_from_slice(&ns.to_le_bytes());
                buf.extend_from_slice(&ts.to_le_bytes());
                buf.extend_from_slice(&(key.len() as u32).to_le_bytes());
                buf.extend_from_slice(key);
                buf.push(1);
                buf.extend_from_slice(&0u32.to_le_bytes());
            },
        }
    }
}

pub fn encode_batch_kv(batch: &[(KeyBytes, ValueBytes)]) -> Bytes {
    let per_op: usize = batch
        .iter()
        .map(|(k, v)| {
            let key_len = 1 + 8 + 16 + 4 + k.as_bytes().len() + 1;
            let val_len = if v.is_tombstone() {
                4
            } else {
                4 + v.as_bytes().len()
            };
            key_len + val_len
        })
        .sum();
    let mut buf = BytesMut::with_capacity(8 + per_op);
    buf.put_u32_le(batch.len() as u32);
    buf.put_u32_le(0); // reserved
    for (k, v) in batch {
        if v.is_tombstone() {
            buf.put_u8(2);
            buf.put_u64_le(k.ns());
            buf.put_u128_le(k.ts());
            buf.put_u32_le(k.as_bytes().len() as u32);
            buf.put_slice(&k.as_bytes());
            buf.put_u8(1);
            buf.put_u32_le(0);
        } else {
            buf.put_u8(1);
            buf.put_u64_le(k.ns());
            buf.put_u128_le(k.ts());
            buf.put_u32_le(k.as_bytes().len() as u32);
            buf.put_slice(&k.as_bytes());
            buf.put_u8(0);
            buf.put_u32_le(v.as_bytes().len() as u32);
            buf.put_slice(&v.as_bytes());
        }
    }
    buf.freeze()
}

/// Decodes a logical record payload into ops. Fails (CorruptedRecord) on any
/// truncation or unknown discriminant — replay discards the whole batch.
pub fn decode_batch(mut payload: &[u8]) -> Result<Vec<WalOp>, WalError> {
    if payload.len() < 8 {
        error!(len = payload.len(), "wal batch header truncated");
        return Err(WalError::CorruptedRecord {
            file: String::new(),
            offset: 0,
            reason: "batch header truncated".into(),
        });
    }
    let op_count = u32::from_le_bytes(match payload[0..4].try_into() {
        | Ok(b) => b,
        | Err(_) => unreachable!("slice length statically guaranteed"),
    }) as usize;
    let _reserved = u32::from_le_bytes(match payload[4..8].try_into() {
        | Ok(b) => b,
        | Err(_) => unreachable!("slice length statically guaranteed"),
    });
    payload = &payload[8..];
    let mut ops = Vec::with_capacity(op_count.min(1024));
    for _ in 0..op_count {
        let decoded = WalOp::decode(&mut payload);
        let op = match decoded {
            | Ok(op) => op,
            | Err(e) => return Err(e),
        };
        ops.push(op);
    }
    if !payload.is_empty() {
        error!(
            extra = payload.len(),
            "wal batch carries trailing bytes after the last op"
        );
        return Err(WalError::CorruptedRecord {
            file: String::new(),
            offset: 0,
            reason: format!("{} trailing bytes after batch", payload.len()),
        });
    }
    Ok(ops)
}

/// Writes the framed bytes for `payload` at `file_offset` into `out`,
/// reusing its capacity. Zero-alloc after warmup: the per-append
/// `BytesMut` growth, per-fragment header allocations, and block-padding
/// vectors dominated the leader write path. Byte-identical to
/// [`fragment_record`].
pub fn fragment_into(payload: &[u8], file_offset: u64, out: &mut Vec<u8>) {
    out.clear();
    let mut offset = 0usize; // payload cursor
    let mut file_pos = file_offset as usize;
    loop {
        let rel = file_pos - FILE_HEADER_SIZE;
        let space_in_block = BLOCK_SIZE - (rel % BLOCK_SIZE);
        if space_in_block <= FRAGMENT_HEADER_SIZE {
            // zero-pad the block tail and skip to the next block
            let new_len = out.len() + space_in_block;
            out.resize(new_len, 0);
            file_pos += space_in_block;
            continue;
        }
        let room = (space_in_block - FRAGMENT_HEADER_SIZE).min(MAX_FRAGMENT_PAYLOAD);
        let remaining = payload.len() - offset;
        let take = room.min(remaining);
        let at_end = offset + take == payload.len();
        let rtype = if offset == 0 {
            if at_end {
                FragType::Full
            } else {
                FragType::First
            }
        } else if at_end {
            FragType::Last
        } else {
            FragType::Middle
        };
        let frag = &payload[offset..offset + take];
        let rtype_byte = rtype as u8;
        let crc = crc32c_append(crc32c(&[rtype_byte]), frag);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(take as u16).to_le_bytes());
        out.push(rtype_byte);
        out.extend_from_slice(frag);
        file_pos += FRAGMENT_HEADER_SIZE + take;
        offset += take;
        if offset >= payload.len() {
            break;
        }
    }
}

#[cfg(test)]
mod fragment_into_tests {
    use super::*;

    /// fragment_into must be byte-identical to fragment_record and must
    /// terminate for every offset/payload combination.
    #[test]
    fn fragment_into_matches_fragment_record() {
        for offset in [
            FILE_HEADER_SIZE as u64,
            FILE_HEADER_SIZE as u64 + 1,
            FILE_HEADER_SIZE as u64 + BLOCK_SIZE as u64 - 3,
            FILE_HEADER_SIZE as u64 + BLOCK_SIZE as u64,
            FILE_HEADER_SIZE as u64 + 3 * BLOCK_SIZE as u64 + 11,
        ] {
            for payload_len in [0usize, 1, 60, 200, BLOCK_SIZE, 3 * BLOCK_SIZE + 5] {
                let payload: Vec<u8> = (0..payload_len).map(|i| (i % 251) as u8).collect();
                let reference = fragment_record(&payload, offset);
                let mut out = Vec::new();
                fragment_into(&payload, offset, &mut out);
                assert_eq!(
                    out, reference,
                    "fragment_into diverged at offset {offset} len {payload_len}"
                );
            }
        }
    }
}

/// Logical record = one batch, fragmented across 32 KiB blocks (
/// `file_offset` is the file position the record will be written to —
/// the block grid is laid over the file *after* the 48-byte header, so the
/// committer passes the active file's logical length. Returns the full
/// sequence of bytes to append (fragment headers + payloads, with zero
/// padding at block tails).
pub fn fragment_record(payload: &[u8], file_offset: u64) -> Bytes {
    let mut out = BytesMut::new();
    let mut offset = 0usize; // payload cursor
    // the writer's file position must be tracked explicitly: fragment
    // headers and block padding consume file bytes that the payload cursor
    // never sees
    let mut file_pos = file_offset as usize;
    loop {
        // block boundaries are relative to the end of the file header: the
        // 48-byte header shifts the block grid
        let rel = file_pos - FILE_HEADER_SIZE;
        let space_in_block = BLOCK_SIZE - (rel % BLOCK_SIZE);
        if space_in_block <= FRAGMENT_HEADER_SIZE {
            // can't fit a header + ≥1 payload byte: zero-pad the block tail
            // and skip to the next block (a zero-length fragment here would
            // loop forever)
            out.put_slice(&vec![0u8; space_in_block]);
            file_pos += space_in_block;
            continue;
        }
        let room = (space_in_block - FRAGMENT_HEADER_SIZE).min(MAX_FRAGMENT_PAYLOAD);
        let remaining = payload.len() - offset;
        let take = room.min(remaining);
        let at_end = offset + take == payload.len();
        let rtype = if offset == 0 {
            if at_end {
                FragType::Full
            } else {
                FragType::First
            }
        } else if at_end {
            FragType::Last
        } else {
            FragType::Middle
        };
        let frag = &payload[offset..offset + take];
        let rtype_byte = rtype as u8;
        let mut header = BytesMut::with_capacity(FRAGMENT_HEADER_SIZE);
        header.extend_from_slice(&crc32c_append(crc32c(&[rtype_byte]), frag).to_le_bytes());
        header.put_u16_le(take as u16);
        header.put_u8(rtype_byte);
        out.put_slice(&header);
        out.put_slice(frag);
        file_pos += FRAGMENT_HEADER_SIZE + take;
        offset += take;
        if offset >= payload.len() {
            break;
        }
    }
    out.freeze()
}

/// What a read yielded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Record {
    /// A fully-assembled logical record (one batch payload).
    Batch(Bytes),
}

/// Result of scanning a file: records until the first bad fragment, plus the
/// offset just past the last good record end (the truncation point).
#[derive(Debug)]
pub struct FileScan {
    pub records: Vec<Record>,
    /// Offset just past the last complete, CRC-valid record. Everything at or
    /// after this offset is the torn tail.
    pub valid_end: u64,
    /// Set when the tail was torn/corrupt (replay stops; the tail is renamed
    /// aside as `.corrupt` per ).
    pub torn_tail: bool,
}

/// Validated fragment type (read_fragment never returns an invalid one).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FragType {
    Full   = FRAGMENT_TYPE_FULL as isize,
    First  = FRAGMENT_TYPE_FIRST as isize,
    Middle = FRAGMENT_TYPE_MIDDLE as isize,
    Last   = FRAGMENT_TYPE_LAST as isize,
}

impl FragType {
    fn from_byte(b: u8) -> Option<FragType> {
        match b {
            | FRAGMENT_TYPE_FULL => Some(FragType::Full),
            | FRAGMENT_TYPE_FIRST => Some(FragType::First),
            | FRAGMENT_TYPE_MIDDLE => Some(FragType::Middle),
            | FRAGMENT_TYPE_LAST => Some(FragType::Last),
            | _ => None,
        }
    }
}

/// Outcome of one fragment read at `offset`.
enum Frag<'a> {
    Data {
        rtype: FragType,
        payload: &'a [u8],
        next_offset: usize,
    },
    /// zero-padded block tail: skip to the next block
    Padding { next_offset: usize },
    /// torn/corrupt: stop the file here
    Bad,
    /// clean end of file
    Eof,
}

/// An unfinished fragmented record at clean EOF is still a torn tail (the
/// Last fragment never landed).
fn torn_marker(current: &mut Option<BytesMut>) -> bool {
    current.take().is_some()
}

fn read_fragment(file: &[u8], offset: usize) -> Frag<'_> {
    if offset >= file.len() {
        return Frag::Eof;
    }
    if offset + FRAGMENT_HEADER_SIZE > file.len() {
        // a header that doesn't fit is a torn tail
        return Frag::Bad;
    }
    // Block-tail padding: the writer zero-pads whenever the next fragment
    // cannot fit (block_rest <= header size), and such a pad can be SHORTER
    // than a fragment header — reading header fields here would pick up the
    // next real fragment's crc/len bytes and misread them as a huge len
    // (measured: a 4-byte pad made every later record unreplayable). The
    // writer never starts a fragment this close to a block end, so a
    // position with block_rest <= header size is padding by construction:
    // all zeros → skip to the block end, anything else → torn.
    let rel = offset - FILE_HEADER_SIZE;
    let block_rest = BLOCK_SIZE - (rel % BLOCK_SIZE);
    if block_rest <= FRAGMENT_HEADER_SIZE {
        let pad = &file[offset..(offset + block_rest).min(file.len())];
        if pad.iter().all(|&b| b == 0) {
            return Frag::Padding {
                next_offset: offset + block_rest,
            };
        }
        return Frag::Bad;
    }
    let crc = u32::from_le_bytes(match file[offset..offset + 4].try_into() {
        | Ok(b) => b,
        | Err(_) => unreachable!("slice length statically guaranteed"),
    });
    let len = u16::from_le_bytes(match file[offset + 4..offset + 6].try_into() {
        | Ok(b) => b,
        | Err(_) => unreachable!("slice length statically guaranteed"),
    }) as usize;
    let rtype = file[offset + 6];
    if len == 0 {
        // zero-padded block tail: legal padding is all zeros. Block
        // boundaries are relative to the end of the file header (the 48-byte
        // header shifts the grid, matching the writer).
        let pad = &file[offset..(offset + block_rest).min(file.len())];
        if pad.iter().all(|&b| b == 0) {
            return Frag::Padding {
                next_offset: offset + block_rest,
            };
        }
        return Frag::Bad;
    }
    if len > MAX_FRAGMENT_PAYLOAD {
        return Frag::Bad;
    }
    let Some(rtype) = FragType::from_byte(rtype) else {
        return Frag::Bad;
    };
    let payload_start = offset + FRAGMENT_HEADER_SIZE;
    let payload_end = payload_start + len;
    if payload_end > file.len() {
        return Frag::Bad;
    }
    let payload = &file[payload_start..payload_end];
    let expect = crc32c_append(crc32c(&[rtype as u8]), payload);
    if expect != crc {
        return Frag::Bad;
    }
    Frag::Data {
        rtype,
        payload,
        next_offset: payload_end,
    }
}

/// Scans a full WAL file image (header + records). The header must be valid
/// and match `expected_memtable_id` — a header failure is a *hard* error
/// (recovery renames the file aside and skips; ), unlike a
/// torn tail which stops the scan.
///
/// Frozen torn-tail semantics: stop at the first bad fragment; the batch
/// being assembled at that point is discarded whole (batch atomicity).
pub fn scan_file(
    file_name_for_errors: &Path,
    data: &[u8],
    expected_memtable_id: u64,
) -> Result<FileScan, WalError> {
    let name = file_name_for_errors.display().to_string();
    let decoded_header = FileHeader::decode(data, expected_memtable_id);
    let header = match decoded_header {
        | Ok(header) => header,
        | Err(e) => return Err(e),
    };
    let _ = header; // validated; fields carried by caller context
    let mut records = Vec::new();
    let mut offset = FILE_HEADER_SIZE;
    let mut current: Option<BytesMut> = None;
    let mut last_good_end = FILE_HEADER_SIZE as u64;
    let mut torn = false;

    loop {
        match read_fragment(data, offset) {
            | Frag::Eof => break,
            | Frag::Bad => {
                torn = offset < data.len();
                break;
            },
            | Frag::Padding { next_offset } => {
                offset = next_offset;
            },
            | Frag::Data {
                rtype,
                payload,
                next_offset,
            } => {
                match rtype {
                    | FragType::Full => {
                        if current.is_some() {
                            // a Full fragment inside a fragmented record is a
                            // framing violation
                            torn = true;
                            break;
                        }
                        records.push(Record::Batch(Bytes::copy_from_slice(payload)));
                        last_good_end = next_offset as u64;
                    },
                    | FragType::First => {
                        if current.is_some() {
                            torn = true;
                            break;
                        }
                        let mut buf = BytesMut::with_capacity(payload.len() * 2);
                        buf.put_slice(payload);
                        current = Some(buf);
                        // an unfinished fragmented record does not advance the
                        // watermark until its Last lands
                    },
                    | FragType::Middle => match current {
                        | Some(ref mut buf) => buf.put_slice(payload),
                        | None => {
                            torn = true;
                            break;
                        },
                    },
                    | FragType::Last => match current.take() {
                        | Some(mut buf) => {
                            buf.put_slice(payload);
                            records.push(Record::Batch(buf.freeze()));
                            last_good_end = next_offset as u64;
                        },
                        | None => {
                            torn = true;
                            break;
                        },
                    },
                }
                offset = next_offset;
            },
        }
    }

    let _ = name;
    // valid_end is ALWAYS the end of the last complete record — never the
    // file length: files are preallocated, so trailing bytes are padding,
    // not data (recovery truncates to valid_end; committer resumes there).
    let _ = torn_marker(&mut current);
    Ok(FileScan {
        records,
        valid_end: last_good_end,
        torn_tail: torn || current.is_some(),
    })
}

#[cfg(test)]
mod tests {

    /// The direct batch encoder must be byte-identical to the WalOp
    /// encoder — replay cannot tell which write path produced a record.
    #[test]
    fn append_batch_encoding_matches_walop_encoding() {
        use bytes::Bytes;

        use crate::encoding::keypair::{
            DEFAULT_NS,
            KeyBytes,
            ValueBytes,
        };

        let mut batch = Vec::new();
        let mut ops = Vec::new();
        for i in 0..50u64 {
            let user = format!("k{i}");
            let key = Bytes::from(user.clone());
            let ts = 1000 + i as u128;
            if i % 7 == 3 {
                batch.push((
                    KeyBytes::new(DEFAULT_NS, key.clone(), ts),
                    ValueBytes::new_tombstone(DEFAULT_NS),
                ));
                ops.push(WalOp::Delete {
                    ns: DEFAULT_NS,
                    ts,
                    key,
                });
            } else {
                let value = Bytes::from(format!("value-{i}"));
                batch.push((
                    KeyBytes::new(DEFAULT_NS, key.clone(), ts),
                    ValueBytes::new(DEFAULT_NS, value.clone()),
                ));
                ops.push(WalOp::Put {
                    ns: DEFAULT_NS,
                    ts,
                    key,
                    value,
                });
            }
        }

        let direct = encode_batch_kv(&batch);
        let via_ops = encode_batch(&ops);
        assert_eq!(direct, via_ops, "encoders diverged");

        // the in-place slot-pool encoders must be byte-identical too
        let mut buf = Vec::new();
        encode_batch_kv_into(&batch, &mut buf);
        assert_eq!(buf, direct, "encode_batch_kv_into diverged");
        encode_batch_into(&ops, &mut buf);
        assert_eq!(buf, via_ops, "encode_batch_into diverged");
    }

    use super::*;

    fn header_bytes(id: u64) -> Bytes {
        FileHeader::new(id, 42).encode()
    }

    #[test]
    fn file_name_formats() {
        assert_eq!(file_name(5), "wal-00000000000000000005.log");
        assert_eq!(part_file_name(5, 2), "wal-00000000000000000005.log.2");
        assert_eq!(
            corrupt_file_name(5, None),
            "wal-00000000000000000005.log.corrupt"
        );
        assert_eq!(
            corrupt_file_name(5, Some(1)),
            "wal-00000000000000000005.log.1.corrupt"
        );
    }

    #[test]
    fn parse_file_name_roundtrip() {
        assert_eq!(parse_file_name(&file_name(0)), Some((0, None)));
        assert_eq!(
            parse_file_name(&file_name(u64::MAX)),
            Some((u64::MAX, None))
        );
        assert_eq!(parse_file_name(&part_file_name(7, 1)), Some((7, Some(1))));
        assert_eq!(parse_file_name(&part_file_name(7, 12)), Some((7, Some(12))));
        assert_eq!(
            parse_file_name("wal-00000000000000000007.log.corrupt"),
            None
        );
        assert_eq!(parse_file_name("MANIFEST"), None);
        assert_eq!(parse_file_name("wal-.log"), None);
        assert_eq!(parse_file_name("wal-abc.log"), None);
        assert_eq!(parse_file_name("wal-5.log.x"), None);
        assert_eq!(parse_file_name("wal-5.log"), Some((5, None)));
    }

    #[test]
    fn header_roundtrip() {
        let h = FileHeader::new(9, 12345);
        let bytes = h.encode();
        assert_eq!(bytes.len(), FILE_HEADER_SIZE);
        assert_eq!(FileHeader::decode(&bytes, 9).expect("valid"), h);
    }

    #[test]
    fn header_rejects_bad_magic() {
        let mut bytes = header_bytes(1).to_vec();
        bytes[0] = b'X';
        let err = FileHeader::decode(&bytes, 1).unwrap_err();
        assert!(matches!(err, WalError::CorruptedRecord { .. }));
    }

    #[test]
    fn header_rejects_wrong_version() {
        let mut bytes = header_bytes(1).to_vec();
        bytes[8] = 99;
        assert!(FileHeader::decode(&bytes, 1).is_err());
    }

    #[test]
    fn header_rejects_missing_crc_flag() {
        let mut bytes = header_bytes(1).to_vec();
        bytes[12] = 0;
        assert!(FileHeader::decode(&bytes, 1).is_err());
    }

    #[test]
    fn header_rejects_id_mismatch() {
        let bytes = header_bytes(2);
        assert!(FileHeader::decode(&bytes, 1).is_err());
        assert!(FileHeader::decode(&bytes, 2).is_ok());
    }

    #[test]
    fn header_rejects_truncation() {
        let bytes = header_bytes(1);
        assert!(FileHeader::decode(&bytes[..20], 1).is_err());
        assert!(FileHeader::decode(&[], 1).is_err());
    }

    #[test]
    fn batch_roundtrip() {
        let ops = vec![
            WalOp::Put {
                ns: 1,
                ts: 123,
                key: Bytes::from_static(b"key1"),
                value: Bytes::from_static(b"value1"),
            },
            WalOp::Delete {
                ns: 2,
                ts: 456,
                key: Bytes::from_static(b"key2"),
            },
            WalOp::Put {
                ns: 0,
                ts: 0,
                key: Bytes::new(),
                value: Bytes::new(),
            },
        ];
        let payload = encode_batch(&ops);
        assert_eq!(decode_batch(&payload).expect("roundtrip"), ops);
    }

    #[test]
    fn batch_rejects_unknown_op() {
        let ops = encode_batch(&[WalOp::Put {
            ns: 0,
            ts: 0,
            key: Bytes::from_static(b"k"),
            value: Bytes::from_static(b"v"),
        }]);
        let mut corrupted = ops.to_vec();
        corrupted[8] = 9; // op discriminant
        assert!(decode_batch(&corrupted).is_err());
    }

    #[test]
    fn batch_rejects_truncation() {
        let payload = encode_batch(&[WalOp::Put {
            ns: 0,
            ts: 0,
            key: Bytes::from_static(b"key"),
            value: Bytes::from_static(b"value"),
        }]);
        for cut in 0..payload.len() {
            assert!(
                decode_batch(&payload[..cut]).is_err(),
                "truncated batch at {cut} must fail"
            );
        }
    }

    #[test]
    fn batch_rejects_short_header() {
        assert!(decode_batch(&[0u8; 7]).is_err());
    }

    #[test]
    fn batch_rejects_trailing_bytes() {
        let mut payload = encode_batch(&[]).to_vec();
        payload.push(0);
        assert!(decode_batch(&payload).is_err());
    }

    #[test]
    fn record_fragments_and_reassembles() {
        // small: single FULL fragment
        let small = encode_batch(&[WalOp::Put {
            ns: 0,
            ts: 1,
            key: Bytes::from_static(b"k"),
            value: Bytes::from_static(b"v"),
        }]);
        let frags = fragment_record(&small, FILE_HEADER_SIZE as u64);
        let mut image = header_bytes(3).to_vec();
        let small_start = image.len();
        image.extend_from_slice(&frags);
        let scan = scan_file(Path::new("t"), &image, 3).expect("scan");
        assert!(!scan.torn_tail);
        assert_eq!(scan.records.len(), 1);
        assert_eq!(scan.valid_end, image.len() as u64);
        assert_eq!(scan.records[0], Record::Batch(small.clone()));
        assert_eq!(small.len(), small.len()); // sanity
        let _ = small_start;
    }

    #[test]
    fn large_record_fragments_across_blocks() {
        // multi-block batch: ~96 KiB payload → FIRST/MIDDLE/LAST
        let big_value = Bytes::from(vec![b'x'; 100_000]);
        let ops = vec![WalOp::Put {
            ns: 5,
            ts: 9,
            key: Bytes::from_static(b"big"),
            value: big_value.clone(),
        }];
        let payload = encode_batch(&ops);
        assert!(payload.len() > BLOCK_SIZE);
        let frags = fragment_record(&payload, FILE_HEADER_SIZE as u64);
        let mut image = header_bytes(4).to_vec();
        image.extend_from_slice(&frags);
        let scan = scan_file(Path::new("t"), &image, 4).expect("scan");
        assert!(!scan.torn_tail);
        assert_eq!(scan.records.len(), 1);
        assert_eq!(scan.records[0], Record::Batch(payload.clone()));
        let decoded = decode_batch(&payload).expect("decode");
        assert_eq!(decoded[0].key(), &Bytes::from_static(b"big"));
    }

    #[test]
    fn block_padding_is_skipped() {
        // place a small record, then force padding, then another record
        let a = encode_batch(&[WalOp::Put {
            ns: 0,
            ts: 1,
            key: Bytes::from_static(b"a"),
            value: Bytes::new(),
        }]);
        let b = encode_batch(&[WalOp::Put {
            ns: 0,
            ts: 2,
            key: Bytes::from_static(b"b"),
            value: Bytes::new(),
        }]);
        let mut image = header_bytes(1).to_vec();
        // pad so the next fragment would not fit in the first block
        let used = image.len() + FRAGMENT_HEADER_SIZE + a.len();
        let tail = BLOCK_SIZE - (used % BLOCK_SIZE);
        if tail < FRAGMENT_HEADER_SIZE + 4 {
            image.extend_from_slice(&vec![0u8; tail]);
        }
        image.extend_from_slice(&fragment_record(&a, image.len() as u64));
        // now force pad to the end of the current block before writing b
        let used = image.len() + FRAGMENT_HEADER_SIZE + b.len();
        let tail = BLOCK_SIZE - (used % BLOCK_SIZE);
        if tail < FRAGMENT_HEADER_SIZE + 4 {
            image.extend_from_slice(&vec![0u8; tail]);
        }
        image.extend_from_slice(&fragment_record(&b, image.len() as u64));

        let scan = scan_file(Path::new("t"), &image, 1).expect("scan");
        assert!(!scan.torn_tail);
        assert_eq!(scan.records.len(), 2);
        assert_eq!(scan.valid_end, image.len() as u64);
    }

    /// The exhaustive torn-tail test: for a fixture file
    /// holding two records, a CRC/length-corruption or truncation at EVERY
    /// byte offset must yield a prefix of the logical record stream — never
    /// a partial batch, never invented data.
    #[test]
    fn torn_tail_exhaustive_truncation() {
        let r1 = encode_batch(&[WalOp::Put {
            ns: 0,
            ts: 1,
            key: Bytes::from_static(b"first"),
            value: Bytes::from_static(b"v1"),
        }]);
        let r2 = encode_batch(&[WalOp::Delete {
            ns: 0,
            ts: 2,
            key: Bytes::from_static(b"first"),
        }]);
        let mut image = header_bytes(1).to_vec();
        image.extend_from_slice(&fragment_record(&r1, FILE_HEADER_SIZE as u64));
        image.extend_from_slice(&fragment_record(&r2, image.len() as u64));
        let full = scan_file(Path::new("t"), &image, 1).expect("scan");
        assert_eq!(full.records.len(), 2);

        for cut in FILE_HEADER_SIZE..=image.len() {
            let scan = scan_file(Path::new("t"), &image[..cut], 1).expect("scan must not error");
            // every record must decode as a whole batch
            for r in &scan.records {
                let Record::Batch(payload) = r;
                decode_batch(payload).expect("record must be a complete batch");
            }
            if scan.torn_tail {
                // truncated mid-file: valid_end must be ≤ cut
                assert!(scan.valid_end <= cut as u64);
            } else {
                // clean EOF: everything up to the cut was valid
                assert_eq!(scan.valid_end, cut as u64);
            }
            // the accepted prefix must be a prefix of [r1, r2]
            let expected = if scan.records.is_empty() {
                0
            } else {
                scan.records.len()
            };
            assert!(expected <= 2);
            for (i, r) in scan.records.iter().enumerate() {
                let want = if i == 0 { &r1 } else { &r2 };
                assert_eq!(r, &Record::Batch(want.clone()), "cut={cut} idx={i}");
            }
        }
    }

    /// Corruption injected at EVERY byte offset of the first fragment: either
    /// the record survives (padding/unused bytes) or the scan stops cleanly
    /// with zero or prefix records — never a partial batch.
    #[test]
    fn torn_tail_exhaustive_bitflip_in_first_fragment() {
        let r1 = encode_batch(&[WalOp::Put {
            ns: 0,
            ts: 1,
            key: Bytes::from_static(b"first"),
            value: Bytes::from_static(b"v1"),
        }]);
        let r2 = encode_batch(&[WalOp::Put {
            ns: 0,
            ts: 2,
            key: Bytes::from_static(b"second"),
            value: Bytes::from_static(b"v2"),
        }]);
        let mut image = header_bytes(1).to_vec();
        let r1_start = image.len();
        image.extend_from_slice(&fragment_record(&r1, FILE_HEADER_SIZE as u64));
        image.extend_from_slice(&fragment_record(&r2, image.len() as u64));

        for flip in r1_start..r1_start + FRAGMENT_HEADER_SIZE + r1.len() {
            let mut corrupted = image.clone();
            corrupted[flip] ^= 0xff;
            let scan = scan_file(Path::new("t"), &corrupted, 1).expect("scan");
            for r in &scan.records {
                let Record::Batch(payload) = r;
                decode_batch(payload).expect("surviving record must be complete");
            }
            assert!(
                scan.records.len() <= 2,
                "flip at {flip} produced {} records",
                scan.records.len()
            );
        }
    }

    #[test]
    fn scan_rejects_bad_header() {
        let mut image = header_bytes(1).to_vec();
        image.extend_from_slice(&fragment_record(
            &encode_batch(&[]),
            FILE_HEADER_SIZE as u64,
        ));
        assert!(scan_file(Path::new("t"), &image, 2).is_err()); // id mismatch
        image[0] = b'X';
        assert!(scan_file(Path::new("t"), &image, 1).is_err()); // bad magic
    }

    #[test]
    fn fragment_header_crc_covers_type_and_payload() {
        let payload = encode_batch(&[]);
        let frags = fragment_record(&payload, FILE_HEADER_SIZE as u64);
        // corrupt the type byte (offset 6) → CRC must fail → torn tail
        let mut image = header_bytes(1).to_vec();
        let t_off = image.len() + 6;
        image.extend_from_slice(&frags);
        image[t_off] = FRAGMENT_TYPE_MIDDLE; // wrong type for a single frag
        let scan = scan_file(Path::new("t"), &image, 1).expect("scan");
        assert!(scan.torn_tail);
        assert_eq!(scan.records.len(), 0);
        assert_eq!(scan.valid_end, FILE_HEADER_SIZE as u64);
    }

    #[test]
    fn unfinished_fragmented_record_is_discarded() {
        // FIRST without LAST → torn tail, no records
        let payload = encode_batch(&[WalOp::Put {
            ns: 0,
            ts: 1,
            key: Bytes::from_static(b"k"),
            value: Bytes::from(vec![b'v'; 40_000]),
        }]);
        let frags = fragment_record(&payload, FILE_HEADER_SIZE as u64);
        // drop the final LAST fragment: everything up to the last fragment
        let mut image = header_bytes(1).to_vec();
        image.extend_from_slice(&frags);
        // find start of the last fragment by re-fragmenting a shortened payload
        let last_frag_size = FRAGMENT_HEADER_SIZE + 40_000 % MAX_FRAGMENT_PAYLOAD;
        let cut = image.len() - last_frag_size;
        let scan = scan_file(Path::new("t"), &image[..cut], 1).expect("scan");
        assert!(scan.torn_tail);
        assert_eq!(scan.records.len(), 0);
    }

    #[test]
    fn non_string_path_display() {
        // exercises the name formatting branch
        let scan = scan_file(Path::new("/tmp/some wal"), &[], 1);
        assert!(scan.is_err());
    }
}

#[cfg(test)]
mod gap_tests {
    //! Targeted coverage for the frozen-format branches: accessors, corrupt
    //! flag bits, fragment framing violations, and block-tail padding.

    use super::*;

    #[test]
    fn op_accessors() {
        let p = WalOp::Put {
            ns: 3,
            ts: 9,
            key: Bytes::from_static(b"k"),
            value: Bytes::from_static(b"v"),
        };
        assert_eq!(p.ns(), 3);
        assert_eq!(p.ts(), 9);
        assert_eq!(p.key(), &Bytes::from_static(b"k"));
        assert!(!p.tombstone());
        assert_eq!(p.encoded_len(), 1 + 8 + 16 + 4 + 1 + 1 + 4 + 1);

        let d = WalOp::Delete {
            ns: 4,
            ts: 10,
            key: Bytes::from_static(b"k"),
        };
        assert_eq!(d.ns(), 4);
        assert_eq!(d.ts(), 10);
        assert!(d.tombstone());
    }

    #[test]
    fn put_with_tombstone_flag_is_corrupt() {
        let mut buf = BytesMut::new();
        buf.put_u8(1);
        buf.put_u64_le(0);
        buf.put_u128_le(0);
        buf.put_u32_le(0);
        buf.put_u8(1); // tombstone flag on a Put
        buf.put_u32_le(0);
        assert!(WalOp::decode(&mut &buf[..]).is_err());
    }

    #[test]
    fn delete_without_tombstone_flag_is_corrupt() {
        let mut buf = BytesMut::new();
        buf.put_u8(2);
        buf.put_u64_le(0);
        buf.put_u128_le(0);
        buf.put_u32_le(0);
        buf.put_u8(0); // missing the tombstone flag on a Delete
        buf.put_u32_le(0);
        assert!(WalOp::decode(&mut &buf[..]).is_err());
    }

    #[test]
    fn op_decode_truncation_at_every_field() {
        // a Delete op truncated at each prefix must fail
        let mut buf = BytesMut::new();
        buf.put_u8(2);
        buf.put_u64_le(1);
        buf.put_u128_le(2);
        buf.put_u32_le(2);
        buf.put_slice(b"ke");
        buf.put_u8(1);
        buf.put_u32_le(0);
        let full = buf.freeze();
        for cut in 0..full.len() {
            let mut s: &[u8] = &full[..cut];
            assert!(WalOp::decode(&mut s).is_err(), "cut={cut}");
        }
    }

    #[test]
    fn full_inside_fragmented_record_is_framing_violation() {
        let a = encode_batch(&[]);
        let big = encode_batch(&[WalOp::Put {
            ns: 0,
            ts: 1,
            key: Bytes::from_static(b"k"),
            value: Bytes::from(vec![b'v'; 40_000]),
        }]);
        let f1 = fragment_record(&a, FILE_HEADER_SIZE as u64);
        // FIRST fragment of `big` only
        let big_frags = fragment_record(&big, (FILE_HEADER_SIZE + f1.len()) as u64);
        let first_len = FRAGMENT_HEADER_SIZE + 32_761;
        let first = &big_frags[..first_len];
        // craft: FIRST(big first fragment) then FULL(a)
        let mut crafted = FileHeader::new(1, 0).encode().to_vec();
        crafted.extend_from_slice(first);
        let mut tail = Vec::new();
        tail.extend_from_slice(&fragment_record(
            &a,
            (FILE_HEADER_SIZE + first.len()) as u64,
        ));
        crafted.extend_from_slice(&tail);

        let scan = scan_file(Path::new("t"), &crafted, 1).expect("scan");
        assert!(scan.torn_tail);
        assert_eq!(scan.records.len(), 0);
    }

    #[test]
    fn middle_without_first_is_torn() {
        // craft a MIDDLE fragment directly after the header
        let mut payload = BytesMut::new();
        let crc = crc32c::crc32c_append(crc32c::crc32c(&[FRAGMENT_TYPE_MIDDLE]), b"x");
        payload.put_u32_le(crc);
        payload.put_u16_le(1);
        payload.put_u8(FRAGMENT_TYPE_MIDDLE);
        payload.put_u8(b'x');
        let mut image = FileHeader::new(1, 0).encode().to_vec();
        image.extend_from_slice(&payload);

        let scan = scan_file(Path::new("t"), &image, 1).expect("scan");
        assert!(scan.torn_tail);
        assert_eq!(scan.records.len(), 0);
    }

    #[test]
    fn last_without_first_is_torn() {
        let mut payload = BytesMut::new();
        let crc = crc32c::crc32c_append(crc32c::crc32c(&[FRAGMENT_TYPE_LAST]), b"x");
        payload.put_u32_le(crc);
        payload.put_u16_le(1);
        payload.put_u8(FRAGMENT_TYPE_LAST);
        payload.put_u8(b'x');
        let mut image = FileHeader::new(1, 0).encode().to_vec();
        image.extend_from_slice(&payload);

        let scan = scan_file(Path::new("t"), &image, 1).expect("scan");
        assert!(scan.torn_tail);
        assert_eq!(scan.records.len(), 0);
    }

    #[test]
    fn non_zero_padding_is_corrupt() {
        // block tail zeros with a stray non-zero byte → not legal padding
        let a = encode_batch(&[]);
        let mut image = FileHeader::new(1, 0).encode().to_vec();
        image.extend_from_slice(&fragment_record(&a, FILE_HEADER_SIZE as u64));
        // fill the block tail after the record with 0xAA: not legal padding
        let tail_start = image.len();
        let block_rest = BLOCK_SIZE - ((tail_start - FILE_HEADER_SIZE) % BLOCK_SIZE);
        assert!(block_rest > 0);
        image.extend(std::iter::repeat_n(0xaa, block_rest));
        let scan = scan_file(Path::new("t"), &image, 1).expect("scan");
        // the record is still readable (it precedes the padding), but the
        // tail is torn
        assert!(scan.torn_tail);
        assert_eq!(scan.records.len(), 1);
    }

    #[test]
    fn zero_length_header_with_garbage_tail_is_torn() {
        // length==0 means padding: legal padding is zeros to the block end;
        // garbage there is corruption
        let mut payload = BytesMut::new();
        payload.put_u32_le(0x12345678); // crc ignored for padding
        payload.put_u16_le(0);
        payload.put_u8(0);
        payload.put_slice(&[0u8; 8]);
        payload.put_u8(0xaa);
        let mut image = FileHeader::new(1, 0).encode().to_vec();
        image.extend_from_slice(&payload);

        let scan = scan_file(Path::new("t"), &image, 1).expect("scan");
        assert!(scan.torn_tail);
        assert_eq!(scan.records.len(), 0);
    }

    #[test]
    fn first_inside_fragmented_record_is_framing_violation() {
        let big = encode_batch(&[WalOp::Put {
            ns: 0,
            ts: 1,
            key: Bytes::from_static(b"k"),
            value: Bytes::from(vec![b'v'; 40_000]),
        }]);
        let big_frags = fragment_record(&big, FILE_HEADER_SIZE as u64);
        let first_len = FRAGMENT_HEADER_SIZE + 32_761;

        // craft FIRST(big) followed by ANOTHER FIRST fragment
        let mut crafted = FileHeader::new(1, 0).encode().to_vec();
        crafted.extend_from_slice(&big_frags[..first_len]);
        let second_first_crc = crc32c::crc32c_append(crc32c::crc32c(&[FRAGMENT_TYPE_FIRST]), b"y");
        let mut second = BytesMut::new();
        second.put_u32_le(second_first_crc);
        second.put_u16_le(1);
        second.put_u8(FRAGMENT_TYPE_FIRST);
        second.put_u8(b'y');
        crafted.extend_from_slice(&second);

        let scan = scan_file(Path::new("t"), &crafted, 1).expect("scan");
        assert!(scan.torn_tail);
        assert_eq!(scan.records.len(), 0);
    }

    #[test]
    fn len_overflow_is_torn() {
        // a fragment header claiming len > MAX
        let mut payload = BytesMut::new();
        payload.put_u32_le(crc32c::crc32c(&[FRAGMENT_TYPE_FULL]));
        payload.put_u16_le((MAX_FRAGMENT_PAYLOAD + 1) as u16);
        payload.put_u8(FRAGMENT_TYPE_FULL);
        payload.put_slice(&[0u8; 16]);
        let mut image = FileHeader::new(1, 0).encode().to_vec();
        image.extend_from_slice(&payload);

        let scan = scan_file(Path::new("t"), &image, 1).expect("scan");
        assert!(scan.torn_tail);
    }

    #[test]
    fn writer_padding_branch_writes_zero_tail() {
        // place a record so the next fragment would start with <header+1
        // bytes of block space: the writer must zero-pad the tail
        let a = encode_batch(&[WalOp::Put {
            ns: 0,
            ts: 1,
            key: Bytes::from_static(b"aaaa"),
            value: Bytes::new(),
        }]);
        // choose a file offset leaving exactly `FRAGMENT_HEADER_SIZE` bytes
        // of block space
        let offset = FILE_HEADER_SIZE + BLOCK_SIZE - FRAGMENT_HEADER_SIZE;
        let out = fragment_record(&a, offset as u64);
        // first `space` bytes must be zeros (padding), then the record
        assert!(
            out[..FRAGMENT_HEADER_SIZE].iter().all(|&b| b == 0),
            "expected zero padding first"
        );
        assert!(out.len() > FRAGMENT_HEADER_SIZE + a.len());
    }
}
