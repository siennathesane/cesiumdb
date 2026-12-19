// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! LSM metadata: what exists where. The version set (the flat, ordered
//! list of live segments), the manifest (its durability log), the segment
//! registry (lifecycle tracking), and segment key ranges.

pub(crate) mod key_range;
pub(crate) mod manifest;
pub(crate) mod reader;
pub(crate) mod registry;
pub(crate) mod version;
pub(crate) mod writer;
