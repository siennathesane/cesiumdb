//! Multithreaded LSM-tree compaction
//!
//! The unified compaction system (COMPACTION_DATAFLOW Part II): one
//! scheduling surface, one admission protocol, one execution shape
//! (sessions of slices), one install funnel, one reclamation path.

pub mod admission;
pub mod executor;
pub mod job;
pub mod manager;
pub mod recorder;
pub mod registry;
pub mod runway;
pub mod engine;
pub mod scheduler;
pub mod session;
pub mod stall;

#[cfg(test)]
mod termination_tests;

pub use engine::CompactionEngine;
pub use executor::CompactionExecutor;
pub use job::{
    CompactionJob,
    CompactionJobType,
};
pub use manager::{
    CompactionManager,
    CompactionStats,
};
pub use registry::SegmentRegistry;
pub use scheduler::{
    CompactionScheduler,
    SchedulerConfig,
};
pub use stall::{
    StallMetrics,
    StallSnapshot,
};
pub use session::SliceSpec;
