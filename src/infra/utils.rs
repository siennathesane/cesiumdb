// Copyright (c) Sienna Satterwhite, CesiumDB Contributors
// SPDX-License-Identifier: GPL-3.0-only
use bytes::Bytes;

pub trait Serializer {
    fn serialize(&self) -> Bytes;
}

// TODO(@siennathesane): it should be:
// `fn deserialize<D>(payload: Bytes) -> Result<Self, CesiumError>`
pub trait Deserializer {
    fn deserialize(payload: Bytes) -> Self;
}

/// Marks the calling thread as background I/O work: on Linux it nices the
/// thread (+10) so compaction workers, the flusher, the sweeper, the WAL
/// writer, and the compaction coordinator yield CPU to foreground writers
/// under contention (RocksDB runs its background pool at low priority for
/// the same reason). Without this, wakeup latency for writers explodes
/// under compaction CPU load — measured: a 1.6 ms pacing sleep returning
/// after 6-7 ms, with the write tail scaling with runqueue depth.
pub(crate) fn become_background_thread() {
    #[cfg(target_os = "linux")]
    // SAFETY: `setpriority(PRIO_PROCESS, …)` only lowers the calling
    // thread's scheduling priority; `gettid()` identifies this same thread,
    // so no foreign thread's state is touched.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, libc::gettid() as u32, 10);
    }
}
