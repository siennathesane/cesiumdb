// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Key/value representation and ordering: the key/value byte types, the
//! hybrid-logical clock, hashing, and SIMD-accelerated key comparison.

pub(crate) mod hash;
pub(crate) mod hlc;
pub(crate) mod keypair;
pub(crate) mod simd;
