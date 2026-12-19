//! Merge iterators for combining sorted streams
//!
//! This module provides different merge iterator implementations:
//! - Basic merge iterator (original implementation)
//! - Zero-copy merge iterator (optimized for compaction)

pub mod basic;
pub(crate) mod raw_merge;
pub mod zero_copy_merge;

pub use basic::MergeIterator;
#[allow(unused_imports)]
pub(crate) use raw_merge::RawMergeIterator;
