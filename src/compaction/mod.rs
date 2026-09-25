//! Multithreaded LSM-tree compaction
//!
//! This module implements the compaction system for the LSM-tree, including:
//! - Job structures for different compaction types
//! - Scheduling logic to pick optimal compactions
//! - Execution engine for running compactions
//! - Background thread coordination
//! - Lock-free job queue
//! - Adaptive resource management
//! - Workload-aware strategy selection

pub mod adaptor;
pub mod executor;
pub mod job;
pub mod manager;
pub mod queue;
pub mod range_deletion;
pub mod registry;
pub mod runway;
pub mod engine;
pub mod scheduler;
pub mod session;
pub mod stall;
pub mod subcompaction;
pub mod workload;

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
pub use queue::CompactionQueue;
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
pub use subcompaction::{
    SubcompactionJob,
    SubcompactionPlanner,
};
pub use workload::WorkloadStats;
