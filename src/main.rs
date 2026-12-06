mod cli;
mod record_trace;
mod ui;
use anyhow::Result;
use cli::{Options, Output, WindowMode};
use render_lab::{experiments, presets, recording::save_capture};
use std::time::{Duration, Instant};

struct ExperimentsInspector;

impl ui::SceneInspector for ExperimentsInspector {
    fn controls(&self, world: &render_lab::scene::World) -> Vec<ui::ControlGroup> {
        experiments::inspect::controls(world)
            .into_iter()
            .map(|g| ui::ControlGroup {
                label: g.label,
                buttons: g.buttons,
            })
            .collect()
    }

    fn details(
        &self,
        world: &render_lab::scene::World,
        target: Option<render_lab::scene::Id>,
    ) -> Result<Vec<String>> {
        experiments::inspect::details(world, target)
    }
}

fn main() -> Result<()> {
    let Some(Options {
        experiment,
        npcs,
        scene,
        commands,
        output,
    }) = cli::parse(std::env::args_os().skip(1))?
    else {
        return Ok(());
    };
    let startup = Instant::now();
    render_lab::movement::validate_configuration()?;
    let world = presets::load(&experiment, scene.as_deref(), npcs)?;
    let scene_ms = startup.elapsed().as_secs_f64() * 1000.;
    let init = Instant::now();
    let mut engine = experiments::open(world)?;
    if matches!(output, Output::Window(WindowMode::Benchmark(_))) {
        println!(
            "STARTUP scene_ms={scene_ms:.3} engine_ms={:.3}",
            init.elapsed().as_secs_f64() * 1000.
        );
    }
    engine.audio.set_scene_cues(matches!(
        output,
        Output::Window(WindowMode::Interactive | WindowMode::Tour { .. })
    ));
    let mut console = experiments::console();
    for line in commands {
        println!("{}", console.execute(&mut engine, &[], &line)?);
    }
    match output {
        Output::Record {
            tour,
            frame_log,
            paths: recordings,
            secondary: secondary_record,
            size: output_size,
            yaw: secondary_yaw,
            duration,
            fps,
            events,
        } => {
            let route = if tour {
                Some(
                    engine
                        .camera_route
                        .ok_or_else(|| anyhow::anyhow!("this scene has no camera tour"))?,
                )
            } else {
                None
            };
            let mut trace = frame_log
                .as_deref()
                .map(record_trace::Trace::new)
                .transpose()?;
            let mut encoders = recordings
                .iter()
                .map(|p| render_lab::recording::Encoder::open(p, output_size, fps))
                .collect::<Result<Vec<_>>>()?;
            let mut second_encoder = secondary_record
                .as_ref()
                .map(|p| render_lab::recording::Encoder::open(p, output_size, fps))
                .transpose()?;
            let mut events = events.into_iter().peekable();
            let n = (duration * fps as f64).ceil() as u64;
            let mut previous_activity = String::new();
            for i in 0..n {
                let time = i as f64 / fps as f64;
                while events.peek().is_some_and(|(t, _)| *t <= time) {
                    println!(
                        "{time:.2}s {}",
                        console.execute(&mut engine, &[], &events.next().unwrap().1)?
                    );
                }
                if let Some(route) = route {
                    engine.camera =
                        engine.route_camera(route, i as f32 / n.saturating_sub(1).max(1) as f32);
                }
                let begin = Instant::now();
                let (frame, secondary) = read_views(
                    &mut engine,
                    output_size,
                    second_encoder.as_ref().map(|_| secondary_yaw),
                    if i == 0 || console.ui.paused {
                        0.
                    } else {
                        1. / fps as f32
                    },
                )?;
                if let Some(trace) = trace.as_mut() {
                    trace.frame(&engine, &frame, i, time, begin.elapsed())?;
                }
                if let (Some(encoder), Some(view)) = (&mut second_encoder, secondary) {
                    encoder.write(&view)?;
                }
                for encoder in &mut encoders {
                    encoder.write(&frame)?;
                }
                if let Some((key, text)) = experiments::inspect::activity(&engine.world)?
                    && key != previous_activity
                {
                    println!("{time:.2}s {text}");
                    previous_activity = key;
                }
            }
            for encoder in encoders.into_iter().chain(second_encoder) {
                encoder.finish()?;
            }
            if let Some(trace) = trace {
                trace.finish()?;
            }
            println!("Recorded {n} frames at {fps} fps");
        }
        Output::Capture {
            path,
            secondary: secondary_capture,
            size: output_size,
            yaw: secondary_yaw,
            warmup,
        } => {
            // Capture the same reproducible animated pose on every run.
            for _ in 0..12 {
                engine.advance_world(1. / 60., None)?;
            }
            let orbit = secondary_capture.as_ref().map(|_| secondary_yaw);
            for i in 0..warmup {
                let (frame, _) = read_views(&mut engine, output_size, orbit, 1. / 60.)?;
                if i == 0 {
                    println!(
                        "First frame pipelines={} create_ms={:.3}",
                        frame.profile.pipeline_creations, frame.profile.pipeline_create_ms
                    );
                }
            }
            let (f, secondary) = read_views(&mut engine, output_size, orbit, 0.)?;
            if let (Some(p), Some(s)) = (secondary_capture, secondary) {
                save_capture(p, s.extent, s.pixels)?;
            }
            println!(
                "Capture pipelines={} create_ms={:.3} culled_passes={}",
                f.profile.pipeline_creations, f.profile.pipeline_create_ms, f.profile.culled_passes
            );
            println!("{:?}", f.counters);
            save_capture(path, f.extent, f.pixels)?;
            println!("{}", f.gpu);
            for p in &f.passes {
                let parents = p
                    .parents
                    .iter()
                    .map(|&i| f.passes[i].name.as_str())
                    .collect::<Vec<_>>();
                println!("{}   {:.3} ms   inputs {:?}", p.name, p.ms, parents);
            }
        }
        Output::Window(mode) => {
            anyhow::ensure!(
                !matches!(mode, WindowMode::Tour { .. }) || engine.camera_route.is_some(),
                "this scene has no camera tour"
            );
            ui::run(engine, console, Box::new(ExperimentsInspector), mode);
        }
    }
    Ok(())
}

fn read_views(
    engine: &mut render_lab::engine::Engine,
    size: [u32; 2],
    orbit_degrees: Option<f32>,
    dt: f32,
) -> Result<(render_lab::rhi::Frame, Option<render_lab::rhi::Frame>)> {
    let secondary = orbit_degrees.map(|yaw| {
        let mut camera = engine.camera;
        camera.yaw += yaw.to_radians();
        let mut post = render_lab::render::post::Settings::default();
        post.select(render_lab::render::post::Mode::Taa);
        render_lab::engine::OffscreenView {
            camera,
            extent: size,
            post,
        }
    });
    anyhow::ensure!(
        engine.tick_with_view(dt, size, secondary)?,
        "capture queue unexpectedly full"
    );
    let deadline = Instant::now() + Duration::from_secs(120);
    let primary = engine
        .wait_frame(deadline.saturating_duration_since(Instant::now()))
        .ok_or_else(|| anyhow::anyhow!("frame timed out"))?
        .map_err(anyhow::Error::msg)?;
    let other = if secondary.is_some() {
        Some(
            engine
                .wait_view_frame(
                    render_lab::render::ViewId::SECONDARY,
                    deadline.saturating_duration_since(Instant::now()),
                )
                .ok_or_else(|| anyhow::anyhow!("secondary frame timed out"))?
                .map_err(anyhow::Error::msg)?,
        )
    } else {
        None
    };
    Ok((primary, other))
}
