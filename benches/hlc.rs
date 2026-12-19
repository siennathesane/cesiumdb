use cesiumdb::{
    HLC,
    HybridLogicalClock,
};
use criterion::{
    Criterion,
    criterion_group,
    criterion_main,
};

// the library installs no global allocator; benches pin mimalloc so the
// numbers reflect the allocator used in tuned deployments
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pub fn clock_gettime(c: &mut Criterion) {
    let clock = HybridLogicalClock::new();
    c.bench_function("HybridLogicalClock::time()", |b| b.iter(|| clock.time()));
}

criterion_group!(benches, clock_gettime);
criterion_main!(benches);
