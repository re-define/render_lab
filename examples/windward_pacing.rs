//! Measure wall-clock frame pacing along a tour or at a stationary viewpoint.
use anyhow::{Context, Result, ensure};
use render_lab::{
    experiments::{self, highlands, mistwood, windward},
    render::post::Mode,
    rhi::Frame,
};
use std::{
    io::Write,
    path::PathBuf,
    ptr::{null, null_mut},
    time::{Duration, Instant},
};
use windows_sys::Win32::{
    Foundation::HWND, System::LibraryLoader::GetModuleHandleW, UI::WindowsAndMessaging::*,
};

struct HiddenViewport(HWND);

impl HiddenViewport {
    fn open(extent: [u32; 2]) -> Result<Self> {
        unsafe {
            // The swapchain matches the client extent in physical pixels.
            SetProcessDPIAware();
            let hwnd = CreateWindowExW(
                WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                windows_sys::w!("STATIC"),
                windows_sys::w!("Windward pacing"),
                WS_POPUP,
                0,
                0,
                extent[0] as i32,
                extent[1] as i32,
                null_mut(),
                null_mut(),
                GetModuleHandleW(null()),
                null(),
            );
            if hwnd.is_null() {
                return Err(std::io::Error::last_os_error())
                    .context("create hidden Vulkan viewport");
            }
            Ok(Self(hwnd))
        }
    }

    fn pump(&self) {
        unsafe {
            let mut message = MSG::default();
            while PeekMessageW(&mut message, self.0, 0, 0, PM_REMOVE) != 0 {
                TranslateMessage(&message);
                DispatchMessageW(&message);
            }
        }
    }
}

impl Drop for HiddenViewport {
    fn drop(&mut self) {
        unsafe { DestroyWindow(self.0) };
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let present = args.iter().any(|arg| arg == "--present");
    let gpu_only = args.iter().any(|arg| arg == "--gpu-only");
    ensure!(!(gpu_only && present), "select one output mode");
    let highlands = args.iter().any(|arg| arg == "--highlands");
    let forest = args.iter().any(|arg| arg == "--mistwood");
    ensure!(!(forest && highlands), "select one scene");
    let fixed_camera = args.iter().any(|arg| arg == "--fixed-camera");
    let turn = args.iter().any(|arg| arg == "--turn");
    ensure!(!(fixed_camera && turn), "select one camera motion");
    let (scene_name, extent) = if forest {
        ("mistwood", [2560, 1440])
    } else if highlands {
        ("highlands", [1280, 720])
    } else {
        ("windward", [1920, 1080])
    };
    let mut args = args.into_iter().filter(|arg| {
        arg != "--present"
            && arg != "--gpu-only"
            && arg != "--highlands"
            && arg != "--mistwood"
            && arg != "--fixed-camera"
            && arg != "--turn"
    });
    let path = PathBuf::from(
        args.next()
            .context("usage: windward_pacing [--present|--gpu-only] [--highlands|--mistwood] [--fixed-camera|--turn] OUT.jsonl [seconds] [Hz] [WxH]")?,
    );
    let seconds = args
        .next()
        .map(|s| s.to_string_lossy().parse::<u32>())
        .transpose()?
        .unwrap_or(48);
    let hz = args
        .next()
        .map(|s| s.to_string_lossy().parse::<u32>())
        .transpose()?
        .unwrap_or(30);
    let extent = if let Some(size) = args.next() {
        let size = size.to_string_lossy();
        let (width, height) = size.split_once('x').context("expected WxH")?;
        [width.parse()?, height.parse()?]
    } else {
        extent
    };
    ensure!(
        (1..=300).contains(&seconds)
            && (1..=120).contains(&hz)
            && extent.iter().all(|v| (1..=16384).contains(v))
            && args.next().is_none(),
        "invalid pacing interval"
    );
    // Drop the engine first so its RHI thread releases the surface while the HWND is alive.
    let viewport = present.then(|| HiddenViewport::open(extent)).transpose()?;
    let setup = Instant::now();
    let mut world = if forest {
        mistwood::scene()?
    } else if highlands {
        highlands::scene()?
    } else {
        windward::scene()?
    };
    // Start both fixed-camera measurements at tick one, including the offscreen path.
    if fixed_camera && let Some(index) = &mut world.regions {
        std::sync::Arc::make_mut(index).startup_refinement_frames = 0;
    }
    let mut engine = experiments::open(world)?;
    if let Some(viewport) = &viewport {
        unsafe { engine.set_viewport_window(viewport.0 as isize) };
    }
    engine.select_post(Mode::Taa)?;
    engine.set_ordered_completions(true);
    let route = engine.camera_route.context("missing camera route")?;
    let slots = seconds * hz;
    let mut next = 0;
    let mut admitted = 0;
    let mut region_samples = Vec::new();
    let mut ticks = 0;
    let mut records = Vec::new();
    let mut present_requests = 0;
    let mut readback_frames = 0;
    if !highlands {
        engine.prepare_initial_view(extent)?;
    }
    let profile_main = std::env::var_os("RENDER_LAB_PROFILE_MAIN").is_some();
    let mut skipped_samples = Vec::new();
    let profile_passes = std::env::var_os("RENDER_LAB_PROFILE_PASSES").is_some();
    engine
        .schedule
        .set_profiling(std::env::var_os("RENDER_LAB_PROFILE_SYSTEMS").is_some());
    let setup_ms = setup.elapsed().as_secs_f64() * 1000.;
    let origin = Instant::now();
    let mut collect = |f: Frame, records: &mut Vec<serde_json::Value>| {
        let p = f.profile;
        let present_requested = p.tick_to_present_request_ms.is_some();
        let readback = !f.pixels.is_empty();
        present_requests += usize::from(present_requested);
        readback_frames += usize::from(readback);
        let mut record = serde_json::json!({"kind":"frame","tick":p.tick_id,"snapshot":p.snapshot_id,"submission":p.submission_id,
            "retired_ms":f.completed.duration_since(origin).as_secs_f64()*1000.,"gpu_ms":p.gpu_span_ms,
            "extract_ms":p.extract_ms,"latency_ms":p.tick_to_completion_ms,"build_ms":p.build_ms,"compile_ms":p.compile_ms,"plan_hit":p.rdg_template_hit,"main_ms":p.main_ms,
            "render_queue_ms":p.render_queue_ms,"rhi_queue_ms":p.rhi_queue_ms,"rhi_prepare_ms":p.preparation.rhi_prepare_ms,
            "rhi_detail_ms":{
                "queue_plan":p.preparation.rhi_queue_plan_ms, "transient_plan":p.preparation.rhi_transient_plan_ms,
                "resources":p.preparation.rhi_resources_ms, "slot_setup":p.preparation.rhi_slot_setup_ms,
                "materialize":p.preparation.rhi_materialize_ms, "addresses":p.preparation.rhi_addresses_ms, "pass_setup":p.preparation.rhi_pass_setup_ms
            },
            "physical_queues":p.physical_queues, "queue_limit":p.physical_queue_limit,
            "acquire_ms":p.acquire_ms,"record_ms":p.record_ms,"submit_ms":p.submit_ms,"present_ms":p.present_ms,
            "tick_to_present_request_ms":p.tick_to_present_request_ms,"retire_ms":p.retire_ms,"rhi_ms":p.rhi_ms,
            "output_readback_ms":p.output_readback_ms,
            "device_local_peak_bytes":f.memory.managed.peak_device_local_bytes,
            "present_requested":present_requested,"presentation":f.presentation,"readback":readback});
        if profile_main {
            record["extraction"] = serde_json::json!({"full_rebuild":p.extraction_full_rebuild,"entities_visited":p.extracted_entities,
                "transforms_updated":p.updated_transforms,"palettes_updated":p.updated_palettes});
        }
        if let Some(change) = p.rdg_template_miss {
            record["template_miss"] = change;
        }
        record["region_model_rows"] = serde_json::json!(p.region_model_rows);
        record["shadow_proxy_pages"] = serde_json::json!(p.shadow_proxy_pages);
        record["cpu_times_us"] = serde_json::json!(p.cpu_times_us);
        record["swapchain_recreate_ms"] = serde_json::json!(p.swapchain_recreate_ms);
        record["surface_create_ms"] = serde_json::json!(p.surface_create_ms);
        record["pipeline_creations"] = serde_json::json!(p.pipeline_creations);
        record["pipeline_create_ms"] = serde_json::json!(p.pipeline_create_ms);
        if !p.preparation.rhi_buffer_preparation.is_empty() {
            record["rhi_buffers"] = serde_json::json!(p.preparation.rhi_buffer_preparation);
        }
        if profile_passes {
            let mut timings = std::collections::BTreeMap::<&str, f64>::new();
            for pass in &f.passes {
                *timings.entry(&pass.name).or_default() += pass.ms;
            }
            record["gpu_pass_ms"] = serde_json::json!(timings);
            record["counters"] = serde_json::json!(f.counters);
        }
        if !p.preparation.rhi_slow_resources_ms.is_empty() {
            record["rhi_slow_resources_ms"] =
                serde_json::json!(p.preparation.rhi_slow_resources_ms);
        }
        records.push(record);
    };
    let pump = || {
        if let Some(viewport) = &viewport {
            viewport.pump();
        }
    };
    while next < slots {
        pump();
        let deadline = origin + Duration::from_secs_f64(f64::from(next) / f64::from(hz));
        while Instant::now() < deadline {
            pump();
            if let Some(frame) = engine.take_frame() {
                collect(frame.map_err(anyhow::Error::msg)?, &mut records);
            }
            std::thread::sleep(
                deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(2)),
            );
        }
        while let Some(frame) = engine.take_frame() {
            collect(frame.map_err(anyhow::Error::msg)?, &mut records);
        }
        let slot = ((origin.elapsed().as_secs_f64() * f64::from(hz)) as u32).clamp(next, slots - 1);
        let progress = if fixed_camera || turn {
            0.
        } else {
            slot as f32 / (slots - 1).max(1) as f32
        };
        engine.camera = engine.route_camera(route, progress);
        if turn {
            let eye = engine.camera.eye();
            // Rotate through the forward hemisphere, then snap to a previously unseen direction.
            let sweep = ((slot as f32 / hz as f32 - seconds as f32 * 0.25)
                / (seconds as f32 * 0.25))
                .clamp(0., 1.);
            let yaw = if slot >= slots * 3 / 4 {
                -120.
            } else {
                sweep * 90.
            };
            engine.camera.yaw += f32::to_radians(yaw);
            engine.camera.target += eye - engine.camera.eye();
        }
        let dt = if ticks == 0 {
            0.
        } else {
            (slot - next + 1) as f32 / hz as f32
        };
        let tick_start_ms = origin.elapsed().as_secs_f64() * 1000.;
        let submitted = if gpu_only {
            engine.try_tick_headless(dt, extent)?
        } else {
            engine.tick(dt, extent)?
        };
        if submitted {
            let simulation=engine.schedule.tick_profile().zip(engine.schedule.system_profile()).map(|(tick,systems)|{
                let ms=|d:Duration|d.as_secs_f64()*1000.;
                let per_system:std::collections::BTreeMap<_,_>=systems.iter().map(|(name,&d)|(name.clone(),ms(d))).collect();
                (per_system,serde_json::json!({"binding":ms(tick.binding),"evaluate":ms(tick.evaluate),
                    "commit":ms(tick.commit),"capture_undo":ms(tick.capture_undo),"rollback":ms(tick.rollback)}))
            });
            region_samples.push((
                slot,
                tick_start_ms,
                engine.world.region_origin,
                engine.residency.as_ref().map(|r| r.counts()),
                engine.world_step_us(),
                simulation,
            ));
            admitted += 1;
        } else if profile_main {
            skipped_samples.push(
                serde_json::json!({"target_slot": slot, "world_step_us": engine.world_step_us(),
                "region": engine.residency.as_ref().map(|r| r.counts())}),
            );
        }
        ticks += 1;
        next = slot + 1;
    }
    let deadline = Instant::now() + Duration::from_secs(60);
    while records.len() < admitted {
        pump();
        ensure!(
            Instant::now() < deadline,
            "timed out retiring the last pacing frames"
        );
        if let Some(frame) = engine.take_frame() {
            collect(frame.map_err(anyhow::Error::msg)?, &mut records);
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    records.sort_by_key(|r| r["submission"].as_u64());
    for (mut record, (slot, started, region_origin, counts, world_step_us, simulation)) in
        records.into_iter().zip(region_samples)
    {
        record["region_origin"] = serde_json::json!(region_origin);
        record["target_slot"] = slot.into();
        record["tick_start_ms"] = started.into();
        if profile_main {
            record["world_step_us"] = serde_json::json!(world_step_us);
        }
        if let Some(c) = counts {
            if profile_main {
                record["region_stages_us"] = serde_json::json!(c.stages_us);
                record["activated"] = c.activated.into();
                record["hibernated"] = c.hibernated.into();
            }
            record["uncovered_cells"] = c.uncovered_cells.into();
            record["failed_pages"] = c.failed_pages.into();
            record["visual_sectors"] = c.visual_sectors.into();
            record["missing_visual_sectors"] = c.missing_visual_sectors.into();
            record["deferred_rows"] = c.deferred_rows.into();
            record["proxy_pages_checked"] = c.proxy_pages_checked.into();
            record["actor_migrations"] = c.actor_migrations.into();
            record["active_entities"] = c.active.into();
            record["region_ms"] = serde_json::json!(c.advance_us as f64 / 1000.);
            record["cpu_staging_bytes"] = serde_json::json!(c.cpu_staging_bytes);
        }
        if let Some((systems, phases)) = simulation {
            record["cpu_system_ms"] = serde_json::to_value(systems)?;
            record["schedule_ms"] = phases;
        }
        writeln!(out, "{record}")?;
    }
    writeln!(
        out,
        "{}",
        serde_json::json!({"kind":"summary","experiment":scene_name,"seconds":seconds,"hz":hz,"extent":extent,
        "mode":if present {"present"} else if gpu_only {"gpu_only"} else {"offscreen"},"present_requests":present_requests,"readback_frames":readback_frames,
        "fixed_camera":fixed_camera,"turn":turn,"setup_ms":setup_ms,"initial_view":engine.initial_view,"target_slots":slots,"ticks":ticks,"submitted":admitted,"missed_tick_slots":slots-ticks,"skipped_tick_samples":skipped_samples,
        "rejected_ticks":ticks as usize-admitted})
    )?;
    out.flush()?;
    ensure!(
        !gpu_only || (readback_frames == 0 && present_requests == 0 && admitted > 0),
        "GPU-only pacing must complete frames without readback or presentation"
    );
    ensure!(
        !present || present_requests > 0,
        "no swapchain present request during the run"
    );
    Ok(())
}
