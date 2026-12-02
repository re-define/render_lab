//! CPU-only test instrumentation. Each worker records its own inclusive function times.
use std::{
    cell::RefCell,
    collections::BTreeMap,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

static ACTIVE: AtomicBool = AtomicBool::new(false);
thread_local! {
    static COUNTERS: RefCell<BTreeMap<&'static str, (Duration, u64)>> = RefCell::default();
    static CANDIDATES: RefCell<[u64;2]> = const { RefCell::new([0;2]) };
}

pub(crate) fn enable() {
    ACTIVE.store(true, Ordering::Relaxed);
}
pub(crate) fn candidates(count: usize) {
    if ACTIVE.load(Ordering::Relaxed) {
        CANDIDATES.with_borrow_mut(|counts| {
            counts[0] += count as u64;
            counts[1] += 1;
        });
    }
}
pub(crate) struct Timer(&'static str, Instant);
pub(crate) fn time(name: &'static str) -> Option<Timer> {
    ACTIVE
        .load(Ordering::Relaxed)
        .then(|| Timer(name, Instant::now()))
}
impl Drop for Timer {
    fn drop(&mut self) {
        let duration = self.1.elapsed();
        COUNTERS.with_borrow_mut(|all| {
            let (elapsed, n) = all.entry(self.0).or_default();
            *elapsed += duration;
            *n += 1;
        });
    }
}
pub(crate) fn report(pool: &rayon::ThreadPool, ticks: usize) {
    ACTIVE.store(false, Ordering::Relaxed);
    let take = || COUNTERS.with(|v| v.take());
    let mut totals = take();
    for worker in pool.broadcast(|_| take()) {
        for (name, (time, n)) in worker {
            let total = totals.entry(name).or_default();
            total.0 += time;
            total.1 += n;
        }
    }
    for (name, (time, n)) in totals {
        eprintln!(
            "  inner {name}: {:.3} worker-ms/tick, {:.2} calls/tick",
            time.as_secs_f64() * 1000. / ticks as f64,
            n as f64 / ticks as f64
        );
    }
    let mut counts = CANDIDATES.with(|values| values.take());
    for worker in pool.broadcast(|_| CANDIDATES.with(|values| values.take())) {
        counts[0] += worker[0];
        counts[1] += worker[1];
    }
    if counts[1] > 0 {
        eprintln!(
            "  actor collision candidates: {:.2} per query, {:.2} per tick",
            counts[0] as f64 / counts[1] as f64,
            counts[0] as f64 / ticks as f64
        );
    }
}
