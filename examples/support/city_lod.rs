use anyhow::{Context, Result, ensure};
use render_lab::{
    console::Console,
    experiments::{self, city},
    scene::World,
};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    time::{Duration, Instant},
};

pub(super) fn compare(world: &World, output: &Path) -> Result<()> {
    let mut csv = BufWriter::new(File::create(output.join("lod-comparison.csv"))?);
    writeln!(
        csv,
        "quality,shot,sample,gpu_ms,main_clusters,recovered_clusters,lod0_triangles,tri_plant_clusters,voxel_plant_clusters,fine_bays"
    )?;
    for (quality, cluster, foliage) in [("default", "1.25", "1.45"), ("fine", "0.65", "0.75")] {
        let mut engine = experiments::open(world.clone())?;
        engine.set_ordered_completions(true);
        let mut console = Console::default();
        console.execute(&mut engine, &[], &format!("lod {cluster}"))?;
        console.execute(&mut engine, &[], &format!("vegetation pixels {foliage}"))?;
        for (shot, sec) in [("skyline", 0.), ("shopfront", 99.)] {
            engine.camera = city::camera(sec * 24. / (city::DURATION * 24. - 1.));
            for frame in 0..64 {
                ensure!(
                    engine.tick(1. / 24., [1920, 1080])?,
                    "lost comparison frame"
                );
                let f = super::support::wait_frame(
                    &engine,
                    Instant::now() + Duration::from_secs(60),
                    Duration::from_micros(150),
                )?;
                if frame >= 32 {
                    let k = |key| f.counters.get(key).copied().unwrap_or(0);
                    let gpu = f.profile.gpu_span_ms.context("GPU timestamps missing")?;
                    writeln!(
                        csv,
                        "{quality},{shot},{},{gpu:.4},{},{},{},{},{},{}",
                        frame - 32,
                        k("Main clusters"),
                        k("Recovered clusters"),
                        k("L0"),
                        k("Triangle plant clusters"),
                        k("Voxel plant clusters"),
                        k("Fine facade bays")
                    )?;
                }
            }
        }
    }
    csv.flush()?;
    Ok(())
}
