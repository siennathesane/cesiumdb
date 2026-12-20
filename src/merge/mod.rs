//! Merge iterators for combining sorted streams
//!
//! `MergeIterator` (basic) is the live read-path merge: newest-first over
//! memtables and segments. The compaction merge machinery (RawEntry,
//! RawMergeIterator, ZeroCopyMerge) was removed with the compaction engine;
//! if the redesign wants dedicated merge shapes, they're in git history.
//!
//! TODO(@siennathesane): revisit the merge iterator — see the README
//! performance notes.

pub mod basic;

pub use basic::MergeIterator;
