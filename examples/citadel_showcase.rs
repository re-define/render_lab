//! Record the 30-second Citadel flagship showcase video, keyframe screenshots, per-frame
//! CSV telemetry, GPU pass breakdown, CPU schedule profile, Chrome Tracing timeline,
//! and optional `--sweep` scaling curve across NPC counts, GI modes, and SimLOD.
#[path = "support/mod.rs"]
mod support;

use anyhow::{Context, Result, ensure};
use render_lab::{
    console::Console,
    experiments::{
        self, citadel,
        motion::silver::{self, contact::patrol},
    },
    movement::linear::LINEAR_BODY,
    recording,
    render::post::Mode,
    rhi,
};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    time::{Duration, Instant},
};

const FPS: u32 = 30;
const WARMUP_FRAMES: u32 = 48;
const EXTENT: [u32; 2] = [1280, 720];

const KEYFRAMES: &[(u32, &str)] = &[
    (0, "shot1_sanctuary_approach"),
    (180, "shot2_colonnade_dragons"),
    (360, "shot3_parkour_gallery"),
    (525, "shot4_physics_chute_water"),
    (705, "shot5_plaza_crowd_turntables"),
    (870, "shot6_spire_sunset"),
];

#[derive(Serialize)]
struct MetricDistribution {
    mean: f64,
    p50: f64,
    p95: f64,
    max: f64,
}

#[derive(Serialize)]
struct PassStat {
    name: String,
    calls_per_frame: f64,
    sum_ms_per_frame: f64,
    mean_ms: f64,
    p95_ms: f64,
    max_ms: f64,
}

#[derive(Serialize)]
struct SystemStat {
    name: String,
    mean_us: f64,
    max_us: f64,
}

#[derive(Serialize)]
struct SweepPoint {
    label: String,
    npcs: usize,
    entities: usize,
    main_ms: MetricDistribution,
    extract_ms: MetricDistribution,
    build_compile_ms: MetricDistribution,
    rhi_ms: MetricDistribution,
    gpu_ms: MetricDistribution,
    skin_upload_kib: f64,
    device_local_mib: f64,
    nonlocal_mib: f64,
    updated_transforms: f64,
    updated_palettes: f64,
}

fn stats_of(values: &[f64]) -> MetricDistribution {
    if values.is_empty() {
        return MetricDistribution {
            mean: 0.0,
            p50: 0.0,
            p95: 0.0,
            max: 0.0,
        };
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let mean = sorted.iter().sum::<f64>() / n as f64;
    let p50 = sorted[n / 2];
    let p95 = sorted[((n as f64 * 0.95).floor() as usize).min(n - 1)];
    let max = sorted[n - 1];
    MetricDistribution {
        mean,
        p50,
        p95,
        max,
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let output = PathBuf::from(
        args.next()
            .context("usage: citadel_showcase OUTPUT_DIR [--npcs N] [--sweep | --profile-only] [--profile-images] [--command COMMAND]")?,
    );
    let mut npcs = citadel::default_npcs()?;
    let mut run_sweep = false;
    let mut profile_only = false;
    let mut profile_images = false;
    let mut commands = vec![];
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--npcs" => {
                npcs = args
                    .next()
                    .context("expected count after --npcs")?
                    .parse()?;
            }
            "--sweep" => run_sweep = true,
            "--profile-only" => profile_only = true,
            "--profile-images" => profile_images = true,
            "--command" => commands.push(args.next().context("--command needs a console command")?),
            other => anyhow::bail!("unknown option {other:?}"),
        }
    }

    std::fs::create_dir_all(&output)?;
    if profile_only {
        ensure!(!run_sweep, "--profile-only and --sweep are separate runs");
        return profile(&output, npcs, &commands, profile_images);
    }
    ensure!(!profile_images, "--profile-images requires --profile-only");
    ensure!(
        commands.is_empty(),
        "--command is available in --profile-only mode"
    );
    let world = citadel::scene_with_npcs(npcs)?;
    let inventory = world
        .first_raw_component(citadel::SETTING)
        .context("missing citadel metadata")?
        .1
        .clone();

    let total_entities = world.entities.len();
    let rigid_bodies = world.entities.component_owners(LINEAR_BODY).len();
    let spring_plates = world
        .entities
        .component_owners(render_lab::physics::SPRING)
        .len();
    let turntables = world
        .entities
        .component_owners(render_lab::physics::TURNTABLE)
        .len();

    let mut engine = experiments::open(world)?;
    engine.set_ordered_completions(true);
    engine.select_post(Mode::Taa)?;
    engine.schedule.set_profiling(true);

    let route = engine
        .camera_route
        .context("citadel camera route missing")?;
    let total_frames = (route.seconds * FPS as f32).round() as u32;

    let mp4_path = output.join("citadel_showcase.mp4");
    let mut encoder = recording::Encoder::open(&mp4_path, EXTENT, FPS)?;
    let mut csv = BufWriter::new(File::create(output.join("frames.csv"))?);
    writeln!(
        csv,
        "frame,seconds,eye_x,eye_y,eye_z,main_ms,extract_ms,build_ms,compile_ms,rhi_prepare_ms,record_ms,gpu_ms,entities_visited,transforms_updated,palettes_updated,skin_upload_bytes,main_clusters,lod0_tris,tri_plant_clusters,voxel_plant_clusters,visible_voxel_bricks,wind_bones,deferred_units,potential_clusters,resident_units,page_uploads,stream_reads,region_pages,region_proxies,region_live_colliders,npcs_grounded,npcs_on_plank"
    )?;

    let mut walkers: Vec<_> = engine
        .world
        .entities
        .component_owners(silver::PLAYER)
        .iter()
        .map(|&id| (id, engine.world.entities[&id].local.w_axis.truncate(), 0f32))
        .collect();

    let mut main_samples = Vec::with_capacity(total_frames as usize);
    let mut extract_samples = Vec::with_capacity(total_frames as usize);
    let mut build_samples = Vec::with_capacity(total_frames as usize);
    let mut compile_samples = Vec::with_capacity(total_frames as usize);
    let mut rhi_samples = Vec::with_capacity(total_frames as usize);
    let mut gpu_samples = Vec::with_capacity(total_frames as usize);
    let mut pass_series: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut sys_series: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut peak_device_local = 0u64;
    let mut peak_nonlocal = 0u64;
    let mut peak_atlas = 0u64;
    let mut peak_skin_upload = 0u64;
    let mut gpu_name = String::new();
    let mut total_page_uploads = 0u64;
    let mut max_stream_reads = 0u64;
    let mut max_stream_rereads = 0u64;
    let mut max_live_colliders = 0usize;
    let mut foot_ik_authored_sq = 0.0f32;
    let mut foot_ik_solved_sq = 0.0f32;
    let mut foot_ik_samples = 0u32;

    println!(
        "Recording Citadel showcase: {} frames @ {} FPS ({}x{}), npcs={}, entities={}, rigid_bodies={}, springs={}, turntables={}",
        total_frames,
        FPS,
        EXTENT[0],
        EXTENT[1],
        npcs,
        total_entities,
        rigid_bodies,
        spring_plates,
        turntables
    );

    for step in 0..(WARMUP_FRAMES + total_frames) {
        let recorded = step.checked_sub(WARMUP_FRAMES);
        let frame_idx = recorded.unwrap_or(0);
        let progress = frame_idx as f32 / (total_frames.saturating_sub(1).max(1)) as f32;
        engine.camera = (route.sample)(progress);

        let f = step_frame(&mut engine, EXTENT)?;
        if gpu_name.is_empty() {
            gpu_name.clone_from(&f.gpu);
        }

        for (id, last, dist) in &mut walkers {
            let p = engine.world.entities[id].local.w_axis.truncate();
            if recorded.is_some() {
                *dist += p.distance(*last);
            }
            *last = p;
        }

        let Some(index) = recorded else {
            continue;
        };

        if let Some(sys_map) = engine.schedule.system_profile() {
            for (name, &dur) in sys_map {
                sys_series
                    .entry(name.to_string())
                    .or_default()
                    .push(dur.as_secs_f64() * 1e6);
            }
        }

        let p = &f.profile;
        let gpu_ms = p.gpu_span_ms.unwrap_or(0.0);
        main_samples.push(p.main_ms);
        extract_samples.push(p.extract_ms);
        build_samples.push(p.build_ms);
        compile_samples.push(p.compile_ms);
        rhi_samples.push(p.rhi_ms);
        gpu_samples.push(gpu_ms);

        for pass in &f.passes {
            pass_series
                .entry(pass.name.clone())
                .or_default()
                .push(pass.ms);
        }

        peak_device_local = peak_device_local.max(f.memory.device_local_bytes);
        peak_nonlocal = peak_nonlocal.max(f.memory.nonlocal_bytes);
        peak_atlas = peak_atlas.max(f.memory.atlas_buffer_bytes);
        peak_skin_upload = peak_skin_upload.max(p.skin_pose_upload_bytes);

        let reg_counts = engine
            .residency
            .as_ref()
            .map(|r| r.counts())
            .unwrap_or_default();
        max_live_colliders = max_live_colliders.max(reg_counts.active);

        let crowd_sample = if npcs > 0 {
            patrol::sample(&engine.world)?
        } else {
            patrol::Sample::default()
        };
        foot_ik_authored_sq += crowd_sample.residual.authored_sq;
        foot_ik_solved_sq += crowd_sample.residual.solved_sq;
        foot_ik_samples += crowd_sample.residual.samples;

        let c = |key: &str| f.counters.get(key).copied().unwrap_or(0);
        total_page_uploads += c("Virtual cluster page uploads");
        max_stream_reads = max_stream_reads.max(c("Virtual cluster disk reads"));
        max_stream_rereads = max_stream_rereads.max(c("Virtual cluster disk rereads"));

        let eye = engine.camera.eye();
        writeln!(
            csv,
            "{index},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            index as f32 / FPS as f32,
            eye.x,
            eye.y,
            eye.z,
            p.main_ms,
            p.extract_ms,
            p.build_ms,
            p.compile_ms,
            p.preparation.rhi_prepare_ms,
            p.record_ms,
            gpu_ms,
            p.extracted_entities,
            p.updated_transforms,
            p.updated_palettes,
            p.skin_pose_upload_bytes,
            c("Main clusters"),
            c("L0"),
            c("Triangle plant clusters"),
            c("Voxel plant clusters"),
            c("Visible voxel bricks"),
            c("Active wind bones"),
            c("Virtual cluster deferred units"),
            c("Potential clusters"),
            c("Virtual cluster units resident"),
            c("Virtual cluster page uploads"),
            c("Virtual cluster disk reads"),
            reg_counts.pages,
            reg_counts.proxies,
            reg_counts.active,
            crowd_sample.grounded,
            crowd_sample.on_plank,
        )?;

        if index == total_frames / 2 {
            rhi::timeline::export(&f.passes, &output.join("timeline.json"))?;
        }

        encoder.write(&f)?;

        if let Some((_, shot_name)) = KEYFRAMES.iter().find(|(frame, _)| *frame == index) {
            recording::save_capture(output.join(format!("{shot_name}.png")), EXTENT, f.pixels)?;
            csv.flush()?;
            println!(
                "  [{index:03}/{total_frames}] {shot_name}: main={:.2}ms extract={:.2}ms build={:.2}ms rhi={:.2}ms gpu={:.2}ms proxies={} live_col={} res_units={}",
                p.main_ms,
                p.extract_ms,
                p.build_ms + p.compile_ms,
                p.rhi_ms,
                gpu_ms,
                reg_counts.proxies,
                reg_counts.active,
                c("Virtual cluster units resident"),
            );
        }
    }

    csv.flush()?;
    encoder.finish()?;

    let mut top_passes: Vec<PassStat> = pass_series
        .into_iter()
        .map(|(name, vals)| {
            let d = stats_of(&vals);
            let sum_ms: f64 = vals.iter().sum();
            PassStat {
                name,
                calls_per_frame: vals.len() as f64 / total_frames as f64,
                sum_ms_per_frame: sum_ms / total_frames as f64,
                mean_ms: d.mean,
                p95_ms: d.p95,
                max_ms: d.max,
            }
        })
        .collect();
    top_passes.sort_by(|a, b| b.sum_ms_per_frame.total_cmp(&a.sum_ms_per_frame));
    top_passes.truncate(28);

    let mut system_stats: Vec<SystemStat> = sys_series
        .into_iter()
        .map(|(name, vals)| {
            let d = stats_of(&vals);
            SystemStat {
                name,
                mean_us: d.mean,
                max_us: d.max,
            }
        })
        .collect();
    system_stats.sort_by(|a, b| b.mean_us.total_cmp(&a.mean_us));

    let total_walked_m: f32 = walkers.iter().map(|(_, _, d)| *d).sum();
    let summary = serde_json::json!({
        "gpu": gpu_name,
        "resolution": EXTENT,
        "fps": FPS,
        "recorded_frames": total_frames,
        "inventory": inventory,
        "scene_counts": {
            "entities": total_entities,
            "npcs": npcs,
            "dynamic_rigid_bodies": rigid_bodies,
            "spring_plates": spring_plates,
            "turntables": turntables,
        },
        "timings_ms": {
            "cpu_simulation_main": stats_of(&main_samples),
            "scene_extract": stats_of(&extract_samples),
            "rdg_build": stats_of(&build_samples),
            "rdg_compile": stats_of(&compile_samples),
            "rhi_total": stats_of(&rhi_samples),
            "gpu_span": stats_of(&gpu_samples),
        },
        "memory_peak_bytes": {
            "device_local_bytes": peak_device_local,
            "nonlocal_bytes": peak_nonlocal,
            "atlas_buffer_bytes": peak_atlas,
            "skin_pose_upload_bytes": peak_skin_upload,
        },
        "streaming_and_crowd": {
            "total_page_uploads": total_page_uploads,
            "max_stream_disk_reads": max_stream_reads,
            "max_stream_disk_rereads": max_stream_rereads,
            "max_live_region_colliders": max_live_colliders,
            "total_npc_distance_walked_m": total_walked_m,
            "foot_ik_samples": foot_ik_samples,
            "foot_ik_authored_rms_mm": if foot_ik_samples > 0 { (foot_ik_authored_sq / foot_ik_samples as f32).sqrt() * 1000.0 } else { 0.0 },
            "foot_ik_solved_rms_mm": if foot_ik_samples > 0 { (foot_ik_solved_sq / foot_ik_samples as f32).sqrt() * 1000.0 } else { 0.0 },
        },
        "cpu_systems_us": system_stats,
        "top_gpu_passes_ms": top_passes,
    });
    std::fs::write(
        output.join("summary.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;

    drop(engine);

    if run_sweep {
        println!("Running scaling sweep across NPC counts, GI modes, and SimLOD...");
        let mut points = Vec::new();
        for (label, count, cmds) in [
            (
                "0 NPCs (Static + Foliage + Water + 40 RigidBodies + GI-1.2)",
                0usize,
                vec![],
            ),
            ("64 NPCs (Full Sim + GI-1.2)", 64, vec![]),
            ("160 NPCs (Default Flagship + GI-1.2)", 160, vec![]),
            (
                "160 NPCs + SimLOD (18m / 36m)",
                160,
                vec!["simlod on 18 36"],
            ),
            (
                "160 NPCs + Direct ReSTIR Only (GI Off)",
                160,
                vec!["restir gi direct"],
            ),
            ("256 NPCs (Extreme Crowd + GI-1.2)", 256, vec![]),
        ] {
            let pt = benchmark_point(label, count, &cmds)?;
            println!(
                "  {label}: main={:.2}ms extract={:.2}ms gpu={:.2}ms skin={:.0}KiB",
                pt.main_ms.mean, pt.extract_ms.mean, pt.gpu_ms.mean, pt.skin_upload_kib
            );
            points.push(pt);
        }
        std::fs::write(
            output.join("scaling_sweep.json"),
            serde_json::to_vec_pretty(&points)?,
        )?;
    }

    println!("Showcase complete -> {}", output.display());
    Ok(())
}

fn benchmark_point(label: &str, npcs: usize, commands: &[&str]) -> Result<SweepPoint> {
    let world = citadel::scene_with_npcs(npcs)?;
    let entities = world.entities.len();
    let mut engine = experiments::open(world)?;
    engine.set_ordered_completions(true);
    engine.select_post(Mode::Taa)?;
    let mut console = Console::default();
    for &cmd in commands {
        console.execute(&mut engine, &[], cmd)?;
    }
    engine.camera = citadel::camera(0.78); // Dense plaza + spires + foliage view

    for _ in 0..24 {
        step_frame(&mut engine, EXTENT)?;
    }
    let sample_frames = 48usize;
    let mut main_v = Vec::with_capacity(sample_frames);
    let mut ext_v = Vec::with_capacity(sample_frames);
    let mut bc_v = Vec::with_capacity(sample_frames);
    let mut rhi_v = Vec::with_capacity(sample_frames);
    let mut gpu_v = Vec::with_capacity(sample_frames);
    let mut skin_bytes = 0.0;
    let mut dev_mib = 0.0;
    let mut non_mib = 0.0;
    let mut upd_xf = 0.0;
    let mut upd_pal = 0.0;

    for i in 0..sample_frames {
        engine.camera = citadel::camera(0.74 + 0.10 * (i as f32 / sample_frames as f32));
        let f = step_frame(&mut engine, EXTENT)?;
        let p = &f.profile;
        main_v.push(p.main_ms);
        ext_v.push(p.extract_ms);
        bc_v.push(p.build_ms + p.compile_ms);
        rhi_v.push(p.rhi_ms);
        gpu_v.push(p.gpu_span_ms.unwrap_or(0.0));
        skin_bytes += p.skin_pose_upload_bytes as f64;
        dev_mib += f.memory.device_local_bytes as f64 / (1024.0 * 1024.0);
        non_mib += f.memory.nonlocal_bytes as f64 / (1024.0 * 1024.0);
        upd_xf += p.updated_transforms as f64;
        upd_pal += p.updated_palettes as f64;
    }
    let inv = 1.0 / sample_frames as f64;
    Ok(SweepPoint {
        label: label.into(),
        npcs,
        entities,
        main_ms: stats_of(&main_v),
        extract_ms: stats_of(&ext_v),
        build_compile_ms: stats_of(&bc_v),
        rhi_ms: stats_of(&rhi_v),
        gpu_ms: stats_of(&gpu_v),
        skin_upload_kib: (skin_bytes * inv) / 1024.0,
        device_local_mib: dev_mib * inv,
        nonlocal_mib: non_mib * inv,
        updated_transforms: upd_xf * inv,
        updated_palettes: upd_pal * inv,
    })
}

fn step_frame(engine: &mut render_lab::engine::Engine, extent: [u32; 2]) -> Result<rhi::Frame> {
    ensure!(
        engine.tick(1.0 / FPS as f32, extent)?,
        "dropped frame admission during deterministic showcase"
    );
    support::wait_frame(
        engine,
        Instant::now() + Duration::from_secs(90),
        Duration::from_micros(200),
    )
}

/// A deterministic, single-in-flight sample without image encoding or a swapchain.
fn profile(
    output: &std::path::Path,
    npcs: usize,
    commands: &[String],
    save_images: bool,
) -> Result<()> {
    use serde_json::json;
    const WARM: usize = 32;
    const SAMPLES: usize = 96;
    let start = Instant::now();
    let world = citadel::scene_with_npcs(npcs)?;
    let scene_ms = start.elapsed().as_secs_f64() * 1000.;
    let inventory = world
        .first_raw_component(citadel::SETTING)
        .context("no Citadel inventory")?
        .1
        .clone();
    let start = Instant::now();
    let mut engine = experiments::open(world)?;
    let open_ms = start.elapsed().as_secs_f64() * 1000.;
    engine.set_ordered_completions(true);
    engine.select_post(Mode::Taa)?;
    engine.schedule.set_profiling(true);
    let mut console = Console::default();
    for cmd in commands {
        console.execute(&mut engine, &[], cmd)?;
    }
    let mut rows = Vec::with_capacity(WARM + SAMPLES);
    let mut images = Vec::new();
    let mut last_gpu = String::new();
    for i in 0..WARM + SAMPLES {
        engine.camera =
            citadel::camera(0.74 + 0.10 * i.saturating_sub(WARM) as f32 / (SAMPLES - 1) as f32);
        let start = Instant::now();
        let f = step_frame(&mut engine, EXTENT)?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
        let schedule = engine
            .schedule
            .tick_profile()
            .context("CPU profile missing")?;
        let systems: BTreeMap<_, _> = engine
            .schedule
            .system_profile()
            .unwrap()
            .iter()
            .map(|(name, t)| (name.as_ref(), t.as_secs_f64() * 1000.))
            .collect();
        let mut passes = BTreeMap::<&str, f64>::new();
        for pass in &f.passes {
            *passes.entry(&pass.name).or_default() += pass.ms;
        }
        let purposes: Vec<_> = f
            .memory
            .managed
            .purposes
            .iter()
            .filter(|p| {
                !p.frame_driver.is_empty()
                    || (!p.frame_bindings.is_empty()
                        && f.profile
                            .preparation
                            .rhi_buffer_preparation
                            .contains_key(p.name.as_ref()))
            })
            .map(|p| {
                json!({"name":p.name, "slot":p.slot, "heap":p.heap_index,"class":p.class,
                "capacity_bytes":p.capacity_bytes, "used_bytes":p.used_bytes,
                "driver":p.frame_driver, "bindings":p.frame_bindings})
            })
            .collect();
        rows.push(json!({
            "index": i, "wall_ms": elapsed_ms, "profile": f.profile, "counters": &*f.counters,
            "gpu_pass_ms": passes, "system_ms": systems,
            "schedule_evaluate_ms": schedule.evaluate.as_secs_f64() * 1000.,
            "schedule_commit_ms": schedule.commit.as_secs_f64() * 1000.,
            "pose_bytes": schedule.counts.pose_bytes,
            "device_local_bytes": f.memory.device_local_bytes,
            "nonlocal_bytes": f.memory.nonlocal_bytes, "buffer_memory_activity": purposes,
            "driver_memory_activity": f.memory.managed.activity,
            "device_local_committed_bytes": f.memory.managed.device_local.total(),
            "driver_heap_budget_bytes": f.memory.managed.driver_heap_budget_bytes,
            "driver_heap_usage_bytes": f.memory.managed.driver_heap_usage_bytes,
        }));
        last_gpu = f.gpu;
        if save_images && [WARM, WARM + SAMPLES / 2, WARM + SAMPLES - 1].contains(&i) {
            images.push((i, f.pixels));
        }
    }
    for (i, pixels) in images {
        recording::save_capture(output.join(format!("frame-{i:03}.png")), EXTENT, pixels)?;
    }
    let result = json!({"gpu": last_gpu, "extent": EXTENT, "npcs": npcs, "dt": 1./f64::from(FPS),
        "warmup_frames": WARM, "sample_frames": SAMPLES, "scene_ms": scene_ms, "open_ms": open_ms,
        "inventory": inventory, "commands": commands, "frames": rows});
    let mut file = BufWriter::new(File::create(output.join("profile.json"))?);
    serde_json::to_writer(&mut file, &result)?;
    file.flush()?;
    println!(
        "{}-NPC profile: {}",
        npcs,
        output.join("profile.json").display()
    );
    Ok(())
}
