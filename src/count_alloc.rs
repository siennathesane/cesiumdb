// Copyright (c) Sienna Meridian Satterwhite
// SPDX-License-Identifier: GPL-3.0-only WITH Classpath-exception-2.0

//! Counting global allocator (feature `count_allocs`): per-thread
//! allocation counters for the zero-allocation regression gates. Installed
//! as the process-wide global allocator while the feature is enabled.

use std::{
    alloc::{
        GlobalAlloc,
        Layout,
        System,
    },
    cell::Cell,
    sync::atomic::{
        AtomicUsize,
        Ordering,
    },
};

static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_BYTES: Cell<usize> = const { Cell::new(0) };
}

/// Counting allocator over the system allocator.
pub struct CountingAlloc;

// SAFETY: pure pass-through to `System` — allocation semantics (null on
// failure, layout honor, alignment) are inherited unchanged; only counter
// side effects are added, which cannot violate GlobalAlloc's contract.
unsafe impl GlobalAlloc for CountingAlloc {
    // SAFETY: see the impl-level comment — delegates to `System.alloc`.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
        THREAD_BYTES.with(|c| c.set(c.get() + layout.size()));
        // SAFETY: caller upholds GlobalAlloc's layout contract; System does the
        // real work.
        unsafe { System.alloc(layout) }
    }

    // SAFETY: `ptr` came from a prior matching `alloc`/`realloc` — same
    // contract `System` handed us, passed back unchanged.
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: ptr/layout pair originally produced by System via this
        // allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    // SAFETY: pass-through to `System.realloc` with the same ptr/layout
    // pairing the caller received from this allocator.
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
        THREAD_BYTES.with(|c| c.set(c.get() + new_size.saturating_sub(layout.size())));
        // SAFETY: ptr/layout pair originally produced by System via this
        // allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// Resets the calling thread's allocation counters.
pub fn reset() {
    ALLOCS.store(0, Ordering::Relaxed);
    BYTES.store(0, Ordering::Relaxed);
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_BYTES.with(|c| c.set(0));
}

/// The calling thread's allocation count since the last reset.
pub fn thread_count() -> usize {
    THREAD_ALLOCS.with(|c| c.get())
}

/// The process-wide allocation count since the last reset.
pub fn global_count() -> usize {
    ALLOCS.load(Ordering::Relaxed)
}

/// The process-wide allocated bytes since the last reset.
pub fn global_bytes() -> usize {
    BYTES.load(Ordering::Relaxed)
}
