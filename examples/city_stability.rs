//! Same-world shadow reprojection and sidewalk gait replay for before/after comparisons.
#[path = "support/mod.rs"]
mod support;
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec2, Vec3};
use render_lab::{
    engine::Engine,
    experiments::{self, city, motion::silver},
    recording,
    render::Camera,
    rhi::Frame,
    scene::Shading,
};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    time::{Duration, Instant},
};
const EXTENT: [u32; 2] = [1280, 720];
const FPS: u32 = 30;
fn frame(e: &mut Engine) -> Result<Frame> {
    ensure!(e.tick(1. / FPS as f32, EXTENT)?, "lost diagnostic frame");
    support::wait_frame(
        e,
        Instant::now() + Duration::from_secs(60),
        Duration::from_micros(150),
    )
}
// Fixed-road display luminance: remove gamma, retain the viewport tone curve.
// Reject colours from trees, buildings or NPCs.
fn road_sample(p: Vec3, vp: Mat4, rgba: &[u8]) -> Option<f32> {
    let clip = vp * p.extend(1.);
    if clip.w <= 0. {
        return None;
    }
    let xy = (clip.truncate().truncate() / clip.w * 0.5 + 0.5)
        * Vec2::new(EXTENT[0] as f32, EXTENT[1] as f32)
        - 0.5;
    if xy.min_element() < 0. || xy.x >= EXTENT[0] as f32 - 1. || xy.y >= EXTENT[1] as f32 - 1. {
        return None;
    }
    let f = xy.fract();
    let x = xy.x as usize;
    let y = xy.y as usize;
    let mut shade = 0.;
    for dy in 0..2 {
        for dx in 0..2 {
            let i = ((y + dy) * EXTENT[0] as usize + x + dx) * 4;
            if rgba[i] != rgba[i + 1] || rgba[i] != rgba[i + 2] {
                return None;
            }
            let w = (if dx == 0 { 1. - f.x } else { f.x }) * (if dy == 0 { 1. - f.y } else { f.y });
            shade += w * (rgba[i] as f32 / 255.).powf(2.2);
        }
    }
    Some(shade)
}
fn main() -> Result<()> {
    let out = std::env::args_os()
        .nth(1)
        .context("city_stability OUTPUT_DIR")?;
    let out = Path::new(&out);
    std::fs::create_dir_all(out)?;
    let world = city::scene()?;
    {
        let mut w = world.clone();
        for e in w.entities.values_mut() {
            if let Some(m) = &mut e.material
                && m.shading == Shading::Custom("City surfaces".into())
            {
                m.shading = Shading::Custom(city::SHADOW_MASK.into());
            }
        }
        let mut e = experiments::open(w)?;
        e.set_ordered_completions(true);
        let sites: Vec<_> = (-4..=4)
            .flat_map(|street| {
                (-18..=18).flat_map(move |j| {
                    (-64..256).step_by(2).map(move |z| {
                        Vec3::new(
                            (street * 48) as f32 + j as f32 * 0.24,
                            -0.02,
                            z as f32 + 0.37,
                        )
                    })
                })
            })
            .collect();
        let mut last = vec![None::<f32>; sites.len()];
        let mut deltas = Vec::new();
        let mut mask = recording::Encoder::open(&out.join("shadow.mp4"), EXTENT, FPS)?;
        for i in 0..300 {
            e.camera = city::camera((29. + i as f32 / FPS as f32) / city::DURATION);
            let vp = e.camera.view_projection(EXTENT);
            let f = frame(&mut e)?;
            for (p, prior) in sites.iter().zip(&mut last) {
                let v = road_sample(*p, vp, &f.pixels);
                if let (Some(a), Some(b)) = (v, *prior)
                    && (a > 0.02 && a < 0.98 || b > 0.02 && b < 0.98)
                {
                    deltas.push((a - b).abs());
                }
                *prior = v;
            }
            mask.write(&f)?;
        }
        mask.finish()?;
        deltas.sort_unstable_by(f32::total_cmp);
        ensure!(!deltas.is_empty());
        let mut out = File::create(out.join("shadow.csv"))?;
        writeln!(out, "edge_pairs,mean_abs,p95_abs,jumps_over_10pct")?;
        writeln!(
            out,
            "{},{:.6},{:.6},{}",
            deltas.len(),
            deltas.iter().map(|&v| v as f64).sum::<f64>() / deltas.len() as f64,
            deltas[deltas.len() * 95 / 100],
            deltas.iter().filter(|&&x| x > 0.10).count()
        )?;
    }
    let mut e = experiments::open(world)?;
    e.set_ordered_completions(true);
    let id = e.world.entities.component_owners(silver::PLAYER)[0];
    let lane = e.world.entities[&e.world.entities[&id].parent.unwrap()].local;
    let mut gait = BufWriter::new(File::create(out.join("gait.csv"))?);
    let mut video = recording::Encoder::open(&out.join("walk.mp4"), EXTENT, FPS)?;
    writeln!(
        gait,
        "frame,x,z,local_vx,local_vz,yaw_rad,planted_samples,foot_residual_sq"
    )?;
    let mut prev = e.world.entities[&id].local.w_axis.truncate();
    for i in 0..510 {
        e.camera = Camera {
            target: lane.transform_point3(prev + Vec3::Y * 0.94),
            distance: 3.35,
            yaw: -1.08,
            pitch: 0.13,
            near_floor: e.camera.near_floor,
        };
        let f = frame(&mut e)?;
        let model = e.world.entities[&id].local;
        let pos = model.w_axis.truncate();
        let forward = model.z_axis.truncate().normalize();
        let right = model.x_axis.truncate().normalize();
        let v = (pos - prev) * FPS as f32;
        prev = pos;
        let feet = silver::contact::patrol::sample(&e.world)?.residual;
        writeln!(
            gait,
            "{i},{:.5},{:.5},{:.5},{:.5},{:.6},{},{}",
            pos.x,
            pos.z,
            v.dot(right),
            v.dot(forward),
            forward.x.atan2(forward.z),
            feet.samples,
            feet.solved_sq
        )?;
        video.write(&f)?;
    }
    video.finish()?;
    gait.flush()?;
    Ok(())
}
