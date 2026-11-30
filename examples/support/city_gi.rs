use super::{FPS, frame};
use anyhow::{Context, Result, ensure};
use render_lab::{
    experiments::{self, city},
    recording,
    scene::World,
};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

pub(super) fn compare(world: &World, output: &Path) -> Result<()> {
    let extent = [1920, 1080];
    let mut timings = BufWriter::new(File::create(output.join("gi-times.csv"))?);
    writeln!(timings, "mode,shot,frame,gpu_ms,gi_pass_ms")?;
    let mut luma = BufWriter::new(File::create(output.join("gi-receivers.csv"))?);
    writeln!(luma, "mode,shot,x0,y0,x1,y1,display_luma_pct")?;
    for mode in ["direct", "single", "multi"] {
        let mut engine = experiments::open(world.clone())?;
        engine.set_ordered_completions(true);
        render_lab::console::Console::default().execute(
            &mut engine,
            &[],
            &format!("restir gi {mode}"),
        )?;
        for (sec, shot, [x0, y0, x1, y1]) in [
            (34., "approach", [552, 498, 610, 571]),
            (76., "sidewalk", [80, 680, 255, 725]),
            (99., "shopfront", [760, 615, 855, 661]),
        ] {
            engine.camera = city::camera(sec * FPS as f32 / (city::DURATION * FPS as f32 - 1.));
            for i in 0..32 {
                let f = frame(&mut engine, extent)?;
                let gi_passes: Vec<_> = f
                    .passes
                    .iter()
                    .filter(|p| p.name.starts_with("GI-1.2"))
                    .collect();
                ensure!(
                    (mode == "direct") == gi_passes.is_empty(),
                    "unexpected GI graph for {mode}"
                );
                if i >= 16 {
                    let gi_ms: f64 = gi_passes.iter().fold(0., |sum, p| sum + p.ms);
                    writeln!(
                        timings,
                        "{mode},{shot},{i},{:.4},{gi_ms:.4}",
                        f.profile.gpu_span_ms.context("GPU timestamps missing")?
                    )?;
                }
                if i == 31 {
                    let mut sum = 0.;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let index = 4 * (y * extent[0] + x) as usize;
                            let c = &f.pixels[index..index + 3];
                            sum += 0.2126 * f64::from(c[2])
                                + 0.7152 * f64::from(c[1])
                                + 0.0722 * f64::from(c[0]);
                        }
                    }
                    let pct = 100. * sum / (255. * f64::from((x1 - x0) * (y1 - y0)));
                    writeln!(luma, "{mode},{shot},{x0},{y0},{x1},{y1},{pct:.4}")?;

                    recording::save_capture(
                        output.join(format!("{shot}-{mode}.png")),
                        extent,
                        f.pixels,
                    )?;
                }
            }
            timings.flush()?;
            println!("{mode} {shot}");
        }
    }
    luma.flush()?;
    Ok(())
}
