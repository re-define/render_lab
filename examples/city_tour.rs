//! Record the same authored route as the interactive city. Preview samples the route once without encoding.
#[path = "support/city_gi.rs"]
mod gi;
#[path = "support/city_lod.rs"]
mod lod;
#[path = "support/mod.rs"]
mod support;
use anyhow::{Context, Result, ensure};
use render_lab::{
    experiments::{self, city, motion::silver},
    recording,
};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    time::{Duration, Instant},
};

const FPS: u32 = 24;
const SHOTS: &[(u32, &str)] = &[
    (0, "skyline"),
    (34, "approach"),
    (61, "boulevard"),
    (76, "sidewalk"),
    (94, "market"),
    (99, "shopfront"),
    (121, "park"),
    (148, "downtown"),
    (174, "square"),
];
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let output = PathBuf::from(
        args.next()
            .context("usage: city_tour OUTPUT_DIR [--gi] [--preview|--compare-lod|--compare-gi]")?,
    );
    let flags: Vec<_> = args.collect();
    let has = |s: &str| flags.iter().any(|f| f == s);
    let preview = has("--preview");
    let compare = has("--compare-lod");
    let compare_gi = has("--compare-gi");
    let gi = compare_gi || has("--gi");
    ensure!(
        flags.iter().all(|f| matches!(
            f.as_str(),
            "--gi" | "--preview" | "--compare-lod" | "--compare-gi"
        )) && [preview, compare, compare_gi]
            .into_iter()
            .filter(|x| *x)
            .count()
            <= 1,
        "unknown or conflicting city capture options"
    );
    std::fs::create_dir_all(&output)?;
    let world = if gi {
        city::gi_scene()?
    } else {
        city::scene()?
    };
    let inventory = &world
        .first_raw_component(city::SETTING)
        .context("missing city inventory")?
        .1;
    std::fs::write(
        output.join("geometry.json"),
        serde_json::to_vec_pretty(inventory)?,
    )?;
    if compare_gi {
        return gi::compare(&world, &output);
    }
    if compare {
        return lod::compare(&world, &output);
    }
    let mut engine = experiments::open(world)?;
    engine.set_ordered_completions(true);
    let route = engine.camera_route.context("city camera route missing")?;
    let frames = (route.seconds * FPS as f32).round() as u32;
    let extent = if preview { [960, 540] } else { [1920, 1080] };
    let mut encoder = (!preview)
        .then(|| recording::Encoder::open(&output.join("city.mp4"), extent, FPS))
        .transpose()?;
    let mut csv = BufWriter::new(File::create(output.join("frames.csv"))?);
    writeln!(
        csv,
        "frame,seconds,eye_x,eye_y,eye_z,world_ms,extract_ms,gpu_ms,walkers,paired,grounded,shortest_walk_m,main_clusters,lod0_triangles,tri_plant_clusters,voxel_plant_clusters,fine_bays,fine_triangles,facade_styles,page_uploads"
    )?;
    let mut walkers: Vec<_> = engine
        .world
        .entities
        .component_owners(silver::PLAYER)
        .iter()
        .map(|&id| (id, engine.world.entities[&id].local.w_axis.truncate(), 0f32))
        .collect();
    ensure!(walkers.len() == city::WALKERS);
    for i in 0..frames + FPS {
        let recorded = i.checked_sub(FPS);
        let index = recorded.unwrap_or(0);
        let shot = SHOTS.iter().find(|(sec, _)| sec * FPS == index);
        if preview && recorded.is_some() && shot.is_none() {
            continue;
        }
        engine.camera = (route.sample)(index as f32 / (frames - 1) as f32);
        // A discontinuous preview camera needs a few submissions for feedback, I/O and publication.
        if preview && recorded.is_some() {
            for _ in 0..12 {
                frame(&mut engine, extent)?;
            }
        }
        let f = frame(&mut engine, extent)?;
        let mut shortest = f32::INFINITY;
        for (id, last, total) in &mut walkers {
            let p = engine.world.entities[&*id].local.w_axis.truncate();
            if recorded.is_some() {
                *total += p.distance(*last);
            }
            *last = p;
            shortest = shortest.min(*total);
        }
        if recorded.is_none() {
            continue;
        }
        let counts = silver::contact::patrol::sample(&engine.world)?;
        ensure!(
            counts.actors == walkers.len()
                && counts.paired == walkers.len()
                && counts.observed == walkers.len(),
            "missing motion feedback at frame {index}"
        );
        let eye = engine.camera.eye();
        let p = &f.profile;
        let k = |key| f.counters.get(key).copied().unwrap_or(0);
        writeln!(
            csv,
            "{index},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{:.4},{},{},{},{shortest:.3},{},{},{},{},{},{},{},{}",
            index as f32 / FPS as f32,
            eye.x,
            eye.y,
            eye.z,
            p.main_ms,
            p.extract_ms,
            p.gpu_span_ms.context("GPU timestamps missing")?,
            counts.actors,
            counts.paired,
            counts.grounded,
            k("Main clusters"),
            k("L0"),
            k("Triangle plant clusters"),
            k("Voxel plant clusters"),
            k("Fine facade bays"),
            k("Fine facade triangles"),
            k("Resident facade styles"),
            k("Facade page uploads")
        )?;
        if let Some(e) = &mut encoder {
            e.write(&f)?;
        }
        if let Some((_, name)) = shot {
            recording::save_capture(output.join(format!("{name}.png")), extent, f.pixels)?;
            csv.flush()?;
            println!("{index}/{frames}: {name}, shortest walk {shortest:.2} m");
        }
        if !preview && index + 1 == frames {
            ensure!(shortest > 5., "pedestrian stopped");
        }
    }
    csv.flush()?;
    if let Some(e) = encoder {
        e.finish()?;
    }
    Ok(())
}

fn frame(
    engine: &mut render_lab::engine::Engine,
    extent: [u32; 2],
) -> Result<render_lab::rhi::Frame> {
    ensure!(engine.tick(1. / FPS as f32, extent)?, "lost city frame");
    support::wait_frame(
        engine,
        Instant::now() + Duration::from_secs(60),
        Duration::from_micros(150),
    )
}
