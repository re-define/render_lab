//! Run a fixed simulation route and measure full-pipeline GPU frame retirements.
#[path = "support/mod.rs"]
mod support;
use anyhow::{Context, Result, ensure};
use render_lab::{
    experiments::{self, highlands, melbourne},
    render::post::Mode,
    rhi::Frame,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

const EXTENT: [u32; 2] = [1280, 720];
const SIM_HZ: u32 = 60;

#[derive(Serialize)]
struct Sample {
    tick: u64,
    retired_ms: f64,
    main_ms: f64,
    render_ms: f64,
    build_ms: f64,
    compile_ms: f64,
    rdg_template_hit: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    template_miss: Option<Value>,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    build_stages_us: std::collections::BTreeMap<&'static str, u64>,
    rhi_prepare_record_submit_ms: f64,
    rhi_prepare_ms: f64,
    rhi_record_ms: f64,
    rhi_submit_ms: f64,
    pipeline_create_ms: f64,
    pipeline_creations: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    slow_resources_ms: Vec<(String, f64)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    slow_rhi_detail: Option<Value>,
    gpu_span_ms: Option<f64>,
    tick_to_retire_ms: f64,
    frames_in_flight: usize,
    passes: usize,
    shaded_pixels: u64,
    texture_visible_samples: u64,
    texture_fallback_samples: u64,
    texture_page_uploads: u64,
    texture_disk_reads: u64,
    texture_first_use_p95_us: u64,
    texture_resident_tiles: u64,
    main_clusters: u64,
    geometry_page_uploads: u64,
    resident_geometry_units: u64,
    shadow_pages_requested: u64,
    sun_shadowed_pixels: u64,
    peak_device_local_bytes: u64,
}

fn collect(frame: Frame, expected: u64, start: Instant) -> Result<Sample> {
    let p = frame.profile;
    ensure!(
        p.tick_id == expected
            && p.snapshot_id == expected
            && p.submission_id == expected
            && p.skipped_render_ticks == 0,
        "unexpected frame sequence at tick {expected}"
    );
    ensure!(
        frame.presentation.is_none()
            && p.tick_to_present_request_ms.is_none()
            && p.wsi_binary_pairs == 0
            && p.wsi_transitions == 0
            && frame.pixels.is_empty()
            && p.output_readback_ms == 0.,
        "presentation or output readback at tick {expected}"
    );
    let cpu = p.cpu_times_us.context("missing CPU timeline")?;
    let rhi_ms = p.rhi_prepare_ms + p.record_ms + p.submit_ms;
    let slow_rhi_detail = (rhi_ms > 1000. / f64::from(SIM_HZ)).then(|| {
        json!({
            "slot_setup_ms": p.rhi_slot_setup_ms, "materialize_ms": p.rhi_materialize_ms,
            "addresses_ms": p.rhi_addresses_ms, "pass_setup_ms": p.rhi_pass_setup_ms,
            "buffers": p.rhi_buffer_preparation
        })
    });
    Ok(Sample {
        tick: expected,
        retired_ms: (frame.completed - start).as_secs_f64() * 1000.,
        main_ms: (cpu.snapshot - cpu.tick) as f64 / 1000.,
        render_ms: (cpu.plan - cpu.render) as f64 / 1000.,
        build_ms: p.build_ms,
        compile_ms: p.compile_ms,
        rdg_template_hit: p.rdg_template_hit,
        template_miss: p.rdg_template_miss,
        build_stages_us: p.build_stages_us,
        rhi_prepare_record_submit_ms: rhi_ms,
        slow_rhi_detail,
        rhi_prepare_ms: p.rhi_prepare_ms,
        rhi_record_ms: p.record_ms,
        rhi_submit_ms: p.submit_ms,
        pipeline_create_ms: p.pipeline_create_ms,
        pipeline_creations: p.pipeline_creations,
        slow_resources_ms: p.rhi_slow_resources_ms,
        gpu_span_ms: p.gpu_span_ms,
        tick_to_retire_ms: p
            .tick_to_completion_ms
            .context("missing retirement timestamp")?,
        frames_in_flight: p.frames_in_flight,
        passes: frame.passes.len(),
        texture_visible_samples: frame
            .counters
            .get("VT visible samples")
            .copied()
            .unwrap_or_default(),
        texture_fallback_samples: frame
            .counters
            .get("VT fallback samples")
            .copied()
            .unwrap_or_default(),
        texture_page_uploads: frame
            .counters
            .get("VT page uploads")
            .copied()
            .unwrap_or_default(),
        texture_disk_reads: frame
            .counters
            .get("VT cumulative reads")
            .copied()
            .unwrap_or_default(),
        texture_first_use_p95_us: frame
            .counters
            .get("VT first use p95 us")
            .copied()
            .unwrap_or_default(),
        texture_resident_tiles: frame
            .counters
            .get("VT resident tiles")
            .copied()
            .unwrap_or_default(),
        shaded_pixels: frame
            .counters
            .get("PBR pixels")
            .copied()
            .unwrap_or_default(),
        main_clusters: frame
            .counters
            .get("Main clusters")
            .copied()
            .unwrap_or_default(),
        geometry_page_uploads: frame
            .counters
            .get("Virtual cluster page uploads")
            .copied()
            .unwrap_or_default(),
        resident_geometry_units: frame
            .counters
            .get("Virtual cluster units resident")
            .copied()
            .unwrap_or_default(),
        shadow_pages_requested: frame
            .counters
            .get("Sun shadow pages requested")
            .copied()
            .unwrap_or_default(),
        sun_shadowed_pixels: frame
            .counters
            .get("Sun shadowed pixels")
            .copied()
            .unwrap_or_default(),
        peak_device_local_bytes: frame.memory.managed.peak_device_local_bytes,
    })
}

fn distribution(values: impl Iterator<Item = f64>) -> Value {
    let mut values: Vec<_> = values.collect();
    if values.is_empty() {
        return Value::Null;
    }
    values.sort_unstable_by(f64::total_cmp);
    let percentile = |p: usize| values[(values.len() * p).div_ceil(100) - 1];
    json!({"samples":values.len(), "p50":percentile(50), "p95":percentile(95),
        "p99":percentile(99), "max":values.last()})
}

fn summary(samples: &[Sample]) -> Value {
    let intervals = samples
        .windows(2)
        .map(|w| w[1].retired_ms - w[0].retired_ms);
    let elapsed_ms = intervals.clone().sum::<f64>();
    let budget = 1000. / f64::from(SIM_HZ);
    json!({
        "frames": samples.len(),
        "completed_fps": (elapsed_ms > 0.).then(|| 1000. * (samples.len()-1) as f64 / elapsed_ms),
        "retire_interval_ms": distribution(intervals.clone()),
        "retire_intervals_over_60hz_budget": intervals.filter(|ms| *ms > budget).count(),
        "main_tick_to_snapshot_ms": distribution(samples.iter().map(|s| s.main_ms)),
        "render_dequeue_to_plan_ms": distribution(samples.iter().map(|s| s.render_ms)),
        "rhi_prepare_record_submit_ms": distribution(samples.iter().map(|s| s.rhi_prepare_record_submit_ms)),
        "gpu_span_ms": distribution(samples.iter().filter_map(|s| s.gpu_span_ms)),
        "tick_to_retire_ms": distribution(samples.iter().map(|s| s.tick_to_retire_ms)),
        "peak_frames_in_flight": samples.iter().map(|s| s.frames_in_flight).max(),
    })
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let first = args.next().context(
        "usage: render_throughput [--melbourne DIR] OUT.json [total_frames] [startup_frames]",
    )?;
    if first == "--cook-melbourne" {
        let root = args.next().context("missing survey directory")?;
        ensure!(args.next().is_none(), "too many arguments");
        let (_, inventory) = melbourne::world(Path::new(&root), true)?;
        println!("{}", serde_json::to_string_pretty(&inventory)?);
        return Ok(());
    }
    if first == "--preview-melbourne" {
        let root = args.next().context("missing survey directory")?;
        let image = args.next().context("missing preview image path")?;
        ensure!(args.next().is_none(), "too many arguments");
        let (world, _) = melbourne::world(Path::new(&root), false)?;
        let mut engine = experiments::open(world)?;
        engine.select_post(Mode::Taa)?;
        engine.camera =
            engine.route_camera(engine.camera_route.context("missing camera route")?, 0.5);
        for _ in 0..180 {
            ensure!(engine.tick(0., EXTENT)?, "preview frame skipped");
            let frame = support::wait_frame(
                &engine,
                Instant::now() + Duration::from_secs(60),
                Duration::from_millis(1),
            )?;
            let visible = frame
                .counters
                .get("VT visible samples")
                .copied()
                .unwrap_or(0);
            let fallback = frame
                .counters
                .get("VT fallback samples")
                .copied()
                .unwrap_or(0);
            if frame.sequence >= 30
                && visible > 0
                && fallback * 100 <= visible
                && engine
                    .residency
                    .as_ref()
                    .is_some_and(|r| r.counts().missing_visual_sectors == 0)
                && frame
                    .counters
                    .get("PBR pixels")
                    .copied()
                    .unwrap_or_default()
                    > 0
                && frame
                    .counters
                    .get("Virtual cluster page uploads")
                    .copied()
                    .unwrap_or_default()
                    == 0
            {
                return render_lab::recording::save_capture(image, EXTENT, frame.pixels);
            }
        }
        anyhow::bail!("city preview did not settle");
    }
    let turn = first == "--melbourne-turn";
    let (city, path) = if first == "--melbourne" || turn {
        (
            Some(PathBuf::from(
                args.next().context("missing survey directory")?,
            )),
            args.next().context("missing JSON output path")?,
        )
    } else {
        (None, first)
    };
    let mut next_count = || {
        args.next()
            .map(|s| s.to_string_lossy().parse::<u32>())
            .transpose()
    };
    let requested = next_count()?;
    let startup = next_count()?.unwrap_or(2 * SIM_HZ);
    ensure!(args.next().is_none(), "too many arguments");
    let setup = Instant::now();
    let (world, inventory, name) = if let Some(dir) = &city {
        let (world, inventory) = melbourne::world(dir, false)?;
        (world, Some(inventory), "Melbourne CBD 2020")
    } else {
        (highlands::scene()?, None, "Highlands")
    };
    let mut engine = experiments::open(world)?;
    engine.select_post(Mode::Taa)?;
    engine.set_ordered_completions(true);
    let route = engine.camera_route.context("missing camera route")?;
    let last_route_step = (route.seconds * SIM_HZ as f32).round() as u32;
    let total = requested.unwrap_or(if turn { 600 } else { last_route_step + 1 });
    ensure!(
        last_route_step > 0 && total <= last_route_step + 1 && total.saturating_sub(startup) >= 2,
        "select a route prefix containing at least two measured frames after startup"
    );
    let mut samples = Vec::with_capacity(total as usize);
    let mut sector_counts = Vec::new();
    let mut gpu = String::new();
    let start = Instant::now();
    let setup_ms = (start - setup).as_secs_f64() * 1000.;
    let mut drain =
        |engine: &render_lab::engine::Engine, samples: &mut Vec<Sample>| -> Result<()> {
            while let Some(result) = engine.take_frame() {
                let frame = result.map_err(anyhow::Error::msg)?;
                if samples.is_empty() {
                    gpu.clone_from(&frame.gpu);
                }
                samples.push(collect(frame, samples.len() as u64 + 1, start)?);
            }
            Ok(())
        };
    for step in 0..total {
        drain(&engine, &mut samples)?;
        engine.camera = engine.route_camera(
            route,
            if turn {
                0.5
            } else {
                step as f32 / last_route_step as f32
            },
        );
        if turn && step >= total / 2 {
            let eye = engine.camera.eye();
            engine.camera.yaw += std::f32::consts::FRAC_PI_2;
            engine.camera.target += eye - engine.camera.eye();
        }
        engine.tick_headless(if step == 0 { 0. } else { 1. / SIM_HZ as f32 }, EXTENT)?;
        if city.is_some() {
            let residency = engine
                .residency
                .as_ref()
                .context("missing city residency")?;
            if let Some((key, error)) = residency.page_errors().next() {
                anyhow::bail!("sector {key}: {error:#}");
            }
            let counts = residency.counts();
            sector_counts.push((counts.visual_sectors, counts.missing_visual_sectors));
        }
    }
    let deadline = Instant::now() + Duration::from_secs(60);
    while samples.len() < total as usize {
        drain(&engine, &mut samples)?;
        if samples.len() < total as usize {
            ensure!(
                Instant::now() < deadline,
                "timed out draining the final GPU frames"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }
    let steady = summary(&samples[startup as usize..]);
    if city.is_some() {
        ensure!(
            samples[startup as usize..]
                .iter()
                .any(|s| s.shaded_pixels > 0 && s.main_clusters > 0),
            "no visible shaded city geometry during measurement"
        );
    }
    let report = json!({
        "scene":name, "turn_frame":turn.then_some(total/2+1), "assets":inventory, "active_and_missing_visual_sectors_by_tick":sector_counts,
        "mode":"headless_throughput", "gpu":gpu, "extent":EXTENT, "post":"TAA",
        "simulation_hz":SIM_HZ, "simulated_seconds": (total-1) as f64 / f64::from(SIM_HZ),
        "setup_ms": setup_ms, "first_retire_ms": samples[0].retired_ms,
        "last_retire_ms": samples.last().unwrap().retired_ms, "startup":summary(&samples[..startup as usize]),
        "steady":steady, "frames": samples,
    });
    let mut writer = BufWriter::new(File::create(path)?);
    serde_json::to_writer(&mut writer, &report)?;
    writer.flush()?;
    println!("{}", serde_json::to_string_pretty(&steady)?);
    Ok(())
}
