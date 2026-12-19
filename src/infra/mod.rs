// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Storage primitives with no engine knowledge: raw IO, block framing and
//! allocation, memory-mapped maps, the arena, bloom filters, the block
//! index, error types, engine stats, and shared utilities.

pub(crate) mod arena_map;
pub(crate) mod block;
pub(crate) mod block_alloc;
pub(crate) mod bloom;
pub(crate) mod errs;
pub(crate) mod index;
pub(crate) mod io;
pub(crate) mod map;
pub(crate) mod peek;
pub(crate) mod stats;
pub(crate) mod utils;
