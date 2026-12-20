// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only

//! Engine orchestration: database state and lifecycle, options, the
//! read/write cores, the flush (seal) path, the sweeper, and the
//! compaction stub.

pub(crate) mod compaction;
pub(crate) mod flush;
pub(crate) mod inner;
pub(crate) mod options;
pub(crate) mod scan;
pub(crate) mod state;
pub(crate) mod sweeper;
