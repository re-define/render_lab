//! Isolate depth-order changes from sun filtering on the original city descent.
#[path = "support/mod.rs"]
mod support;
use anyhow::{Context, Result, ensure};
use render_lab::{
    engine::Engine,
    experiments::{self, city},
    recording,
    rhi::Frame,
    scene::Shading,
};
use std::{
    fs::File,
    io::Write,
    path::Path,
    time::{Duration, Instant},
};

const EXTENT: [u32; 2] = [1920, 1080];
const FPS: u32 = 24;
const STARTS: [(&str, f32); 3] = [("skyline", 6.), ("descent", 32.), ("street", 61.)];

fn frame(e: &mut Engine, dt: f32) -> Result<Frame> {
    ensure!(e.tick(dt, EXTENT)?, "missing rendered frame");
    support::wait_frame(
        e,
        Instant::now() + Duration::from_secs(60),
        Duration::from_micros(150),
    )
}

#[derive(Clone, Copy, Default)]
struct Pixel {
    kind: u8,
    visibility: f32,
}
// Invert the actual city display transfer (tone_map.comp) once, before classifying readbacks.
struct Transfer {
    marker: u8,
    kinds: [u8; 256],
    visibility: [f32; 256],
}
impl Transfer {
    fn new() -> Self {
        let display = |x: f32| {
            (255.
                * ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14))
                    .clamp(0., 1.)
                    .powf(1. / 2.2))
            .round() as u8
        };
        let mut kinds = [0; 256];
        for kind in 1..=20 {
            kinds[display((f32::from(kind) / 32.).powf(2.2)) as usize] = kind;
        }
        let visibility = std::array::from_fn(|code| {
            // Solve the positive root of the tone curve after removing the display gamma.
            let t = (code as f32 / 255.).powf(2.2);
            let a = 2.51 - 2.43 * t;
            let b = 0.03 - 0.59 * t;
            ((-b + (b * b + 4. * a * 0.14 * t).sqrt()) / (2. * a)).clamp(0., 1.)
        });
        Self {
            marker: display(1.),
            kinds,
            visibility,
        }
    }
    fn unpack(&self, p: &[u8]) -> Pixel {
        if p[0] != self.marker {
            return Pixel::default();
        }
        Pixel {
            kind: self.kinds[p[1] as usize],
            visibility: self.visibility[p[2] as usize],
        }
    }
}

#[derive(Default)]
struct Counts {
    valid: u64,
    wrong: u64,
    disagree: u64,
    stable: u64,
    flicker: u64,
}

#[derive(Clone, Copy, Default)]
struct Prior {
    reference: Pixel,
    errors: [f32; 2],
}

fn measure(
    transfer: &Transfer,
    images: &[Frame],
    history: &mut [Prior],
    bins: &mut [[Counts; 3]; 2],
) {
    for (i, last) in history.iter_mut().enumerate() {
        let samples: [Pixel; 4] =
            std::array::from_fn(|s| transfer.unpack(&images[s].pixels[4 * i..4 * i + 4]));
        let r = samples[3];
        // Only count pixels on which both finer-depth controls agree.
        if r.kind == 0
            || samples[2].kind != r.kind
            || (samples[2].visibility - r.visibility).abs() > 0.01
            || samples[..2].iter().any(|s| s.kind == 0)
        {
            *last = Prior::default();
            continue;
        }
        let class = match r.kind - 1 {
            0 | 1 => 0,
            2..=4 => 1,
            15 => {
                *last = Prior::default();
                continue;
            }
            _ => 2,
        };
        let stable = last.reference.kind == r.kind
            && (r.visibility - last.reference.visibility).abs() < 0.01;
        for k in 0..2 {
            let b = &mut bins[k][class];
            let error = samples[k].visibility - r.visibility;
            b.valid += 1;
            b.wrong += u64::from(samples[k].kind != r.kind);
            b.disagree += u64::from(error.abs() > 0.10);
            if stable {
                b.stable += 1;
                b.flicker += u64::from((error - last.errors[k]).abs() > 0.10);
            }
            last.errors[k] = error;
        }
        last.reference = r;
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let out = args
        .next()
        .context("city_shadow_precision OUTPUT_DIR [--beauty]")?;
    let out = Path::new(&out);
    let mode = args.next();
    let beauty = mode.as_deref() == Some(std::ffi::OsStr::new("--beauty"));
    ensure!(
        args.next().is_none() && (mode.is_none() || beauty),
        "unexpected mode"
    );
    std::fs::create_dir_all(out)?;
    let mut world = city::scene()?;
    if !beauty {
        for e in world.entities.values_mut() {
            if let Some(m) = &mut e.material
                && matches!(&m.shading,Shading::Custom(s) if s=="City surfaces")
            {
                m.shading = Shading::Custom(city::RECEIVERS.into());
            }
        }
    }
    let mut e = experiments::open(world)?;
    e.set_ordered_completions(true);
    let mut file = if beauty {
        None
    } else {
        Some(File::create(out.join("precision.csv"))?)
    };
    if let Some(f) = &mut file {
        writeln!(
            f,
            "shot,lens,receiver,valid,wrong_surface,shadow_error_gt_10pp,stable_pairs,false_shadow_changes_gt_10pp"
        )?;
    }
    let mut movies = Vec::new();
    if beauty {
        for name in ["old", "new"] {
            movies.push(recording::Encoder::open(
                &out.join(format!("{name}.mp4")),
                EXTENT,
                FPS,
            )?);
        }
    }
    let transfer = Transfer::new();
    for (shot, start) in STARTS {
        e.camera = city::camera(start / city::DURATION);
        for _ in 0..16 {
            frame(&mut e, 1. / FPS as f32)?;
        }
        let mut bins: [[Counts; 3]; 2] = Default::default();
        let mut history = vec![Prior::default(); (EXTENT[0] * EXTENT[1]) as usize];
        for n in 0..2 * FPS {
            e.camera = city::camera((start + n as f32 / FPS as f32) / city::DURATION);
            let floor = e.camera.near_floor;
            let lenses = &[0., floor, 1., 2.][..if beauty { 2 } else { 4 }];
            let mut pictures = Vec::new();
            for (i, near) in lenses.iter().enumerate() {
                e.camera.near_floor = *near;
                let f = frame(&mut e, if i == 0 { 1. / FPS as f32 } else { 0. })?;
                if !beauty && n == 0 {
                    recording::save_capture(
                        out.join(format!("{shot}-{i}.png")),
                        EXTENT,
                        f.pixels.clone(),
                    )?;
                }
                if beauty {
                    movies[i].write(&f)?;
                } else {
                    pictures.push(f);
                }
            }
            if !beauty {
                measure(&transfer, &pictures, &mut history, &mut bins);
            }
        }
        if let Some(f) = &mut file {
            ensure!(
                bins[0].iter().all(|b| b.valid > 0 && b.stable > 0),
                "no usable shadow receiver samples"
            );
            if shot != "street" {
                let jumps = |classes: &[Counts; 3]| classes.iter().map(|b| b.flicker).sum::<u64>();
                ensure!(
                    jumps(&bins[1]) < jumps(&bins[0]),
                    "{shot}: city lens did not reduce false shadow changes"
                );
            }
            for (name, classes) in ["orbit", "city"].iter().zip(bins) {
                for (receiver, b) in ["street", "facade", "trim_and_props"].iter().zip(classes) {
                    writeln!(
                        f,
                        "{shot},{name},{receiver},{},{},{},{},{}",
                        b.valid, b.wrong, b.disagree, b.stable, b.flicker
                    )?;
                }
            }
            f.flush()?;
        }
        println!("{shot} complete");
    }
    for m in movies {
        m.finish()?;
    }
    Ok(())
}
