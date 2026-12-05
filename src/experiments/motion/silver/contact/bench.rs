//! Ignored crowd simulation benchmark with a per-system breakdown.
//! Run: `cargo test --release --lib crowd_simulation_profile -- --ignored --nocapture`.
use super::*;
use std::time::{Duration, Instant};

#[test]
#[ignore = "CPU benchmark; prints per-system timings"]
fn crowd_simulation_profile() -> Result<()> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let sizes: Vec<usize> = std::env::var("CROWD_SIZES")
        .ok()
        .map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![50, 300, 1000]);
    for n in sizes {
        let w = population::populated_world(n, &pool, false)?;
        let mut schedule = Schedule::default();
        install(&w, &mut schedule)?;
        let mut w = Arc::new(w);
        for _ in 0..30 {
            schedule.tick(&mut w, 1. / 60., &pool)?;
        }
        schedule.set_profiling(true);
        let ticks = 180;
        let mut totals: BTreeMap<Arc<str>, Duration> = BTreeMap::new();
        let mut commit = Duration::ZERO;
        let mut samples = Vec::with_capacity(ticks);
        for _ in 0..ticks {
            let start = Instant::now();
            schedule.tick(&mut w, 1. / 60., &pool)?;
            samples.push(start.elapsed());
            for (name, d) in schedule.system_profile().unwrap() {
                *totals.entry(name.clone()).or_default() += *d;
            }
            commit += schedule.tick_profile().unwrap().commit;
        }
        samples.sort_unstable();
        let ms = |d: Duration| d.as_secs_f64() * 1e3 / ticks as f64;
        let avg = samples.iter().sum::<Duration>().as_secs_f64() * 1e3 / ticks as f64;
        let p95 = samples[ticks * 95 / 100].as_secs_f64() * 1e3;
        eprintln!(
            "crowd n={n} threads={threads}: tick avg {avg:.3} ms, p95 {p95:.3} ms, commit {:.3} ms",
            ms(commit)
        );
        let mut rows: Vec<_> = totals.into_iter().collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1));
        for (name, d) in rows {
            eprintln!("  {:>8.3} ms  {name}", ms(d));
        }
    }
    Ok(())
}
