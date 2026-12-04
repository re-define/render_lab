//! Fixed-view regression probe for the streamed canopy handoff.
use anyhow::{Context, Result, ensure};
use render_lab::{
    console::Console,
    experiments::{self, mistwood},
    recording::save_capture,
    render::post,
    scene::{World, regions::HLOD_HANDOFF},
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

const SIZE: [u32; 2] = [1280, 720];

fn capture(mut world: World, width: f32, radius: f32) -> Result<Vec<u8>> {
    Arc::make_mut(world.regions.as_mut().context("Missing forest index")?).visual_radius = radius;
    for row in world.entities.values_mut() {
        if let Some(setting) = row.components.get_mut(HLOD_HANDOFF) {
            *setting = width.into();
        }
        if let Some(setting) = row.components.get_mut(post::POST_MODE) {
            *setting = "off".into();
        }
    }
    let mut engine = experiments::open(world)?;
    engine.camera = mistwood::camera(0.);
    Console::default().execute(&mut engine, &[], "vegetation wind 0")?;
    for i in 0..225 {
        ensure!(engine.tick(0., SIZE)?, "No frame slot");
        let start = Instant::now();
        let frame = loop {
            if let Some(frame) = engine.take_frame() {
                break frame.map_err(anyhow::Error::msg)?;
            }
            ensure!(
                start.elapsed() < Duration::from_secs(60),
                "Timed out waiting for a frame"
            );
            thread::sleep(Duration::from_millis(1));
        };
        if i == 224 {
            return Ok(frame.pixels);
        }
    }
    unreachable!()
}

fn compare(world: &World, width: f32, distance: f32, out: &Path) -> Result<usize> {
    let before = capture(world.clone(), width, distance - 0.1)?;
    let after = capture(world.clone(), width, distance + 0.1)?;
    let changed = before
        .chunks_exact(4)
        .zip(after.chunks_exact(4))
        .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) >= 32))
        .count();
    for (suffix, pixels) in [("before", before), ("after", after)] {
        save_capture(out.join(format!("{width}m-{suffix}.png")), SIZE, pixels)?;
    }
    Ok(changed)
}

fn main() -> Result<()> {
    let out = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| "target/mistwood-handoff".into());
    fs::create_dir_all(&out)?;
    let eye = mistwood::camera(0.).eye();
    // The closest corner of a tree-filled cell in front of the trail camera.
    let distance = ((64. - eye.x).powi(2) + (-480. - eye.z).powi(2)).sqrt();
    let world = mistwood::scene_with_regional_crowns(distance)?;
    let width = world
        .first_raw_component(HLOD_HANDOFF)
        .and_then(|(_, v)| v.as_f64())
        .context("Missing handoff width")? as f32;
    let hard = compare(&world, 0., distance, &out)?;
    let soft = compare(&world, width, distance, &out)?;
    let report = serde_json::json!({"size":SIZE,"fixed_eye":eye.to_array(),"cell_origin_m":[64,-480],
        "radii_m":[distance-0.1,distance+0.1],"handoff_m":width,"stationary_warmup_frames":224,
        "max_channel_difference_threshold":32,"hard_changed_pixels":hard,"fade_changed_pixels":soft});
    let text = serde_json::to_string_pretty(&report)?;
    println!("{text}");
    fs::write(out.join("summary.json"), format!("{text}\n"))?;
    Ok(())
}
