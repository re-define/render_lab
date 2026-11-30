//! Replay the actual engine tick and Vulkan submission. Output contains one row per completed frame.
#[path = "world_residency/patrol.rs"]
mod patrol;

use anyhow::{Context, Result, ensure};
use glam::Vec3;
use render_lab::{
    engine::OffscreenView,
    experiments::{self, vegetation::streaming},
    render::{Camera, post},
};
use std::{
    io::{BufWriter, Write},
    path::PathBuf,
    time::{Duration, Instant},
};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let kind = args.next().unwrap_or("forest".into());
    let require_voxels = kind == "library-paging";
    let record = kind == "library" || require_voxels;
    let woodland = record || kind == "library-bench";
    let output = PathBuf::from(args.next().unwrap_or("target/world-replay".into()));
    let frames = args
        .next()
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(if woodland { 450 } else { 180 });
    let width = args
        .next()
        .map(|v| v.parse::<u32>())
        .transpose()?
        .unwrap_or(if woodland { 1280 } else { 640 });
    let pixel_error = if woodland {
        args.next().map(|v| v.parse::<f32>()).transpose()?
    } else {
        None
    };
    let npcs = if woodland {
        args.next()
            .map(|v| v.parse::<usize>())
            .transpose()?
            .unwrap_or(streaming::DEFAULT_NPCS)
    } else {
        0
    };
    ensure!(
        (1..=if woodland { 1800 } else { 180 }).contains(&frames)
            && (32..=if woodland { 1920 } else { 1280 }).contains(&width)
            && args.next().is_none(),
        "usage: world_residency {{library|library-paging|library-bench|forest|scale|silver}} DIR [FRAMES] [WIDTH] [LIBRARY_PIXEL_ERROR] [NPC_COUNT]"
    );
    let extent = [width, width * 9 / 16];
    std::fs::create_dir_all(&output)?;
    if record {
        ensure!(
            extent.iter().all(|n| n % 2 == 0),
            "MP4 needs even dimensions"
        );
    }
    let world = match kind.as_str() {
        "library" | "library-paging" | "library-bench" => streaming::woodland_population(
            pixel_error.unwrap_or(streaming::DEFAULT_PIXEL_ERROR),
            npcs,
        )?,
        "forest" => streaming::scene()?,
        "scale" => streaming::large()?,
        "silver" => streaming::silver()?,
        _ => anyhow::bail!(
            "expected library, library-paging, library-bench, forest, scale or silver"
        ),
    };
    let total = world.regions.as_ref().unwrap().placements();
    let ordinary = world.entities.len();
    let mut engine = experiments::open(world)?;
    engine.set_ordered_completions(true);
    let mut encoder = record
        .then(|| render_lab::recording::Encoder::open(&output.join("library.mp4"), extent, 30))
        .transpose()?;
    let mut crowd = woodland
        .then(|| patrol::PatrolReport::create(&output, &engine.world, npcs))
        .transpose()?;
    let mut joint_frames = 0;
    let mut loaded_voxel_frames = 0;
    let mut uploaded = false;
    let mut csv = BufWriter::new(std::fs::File::create(output.join(format!("{kind}.csv")))?);
    writeln!(
        csv,
        "frame,placements,pages,proxy_count,active_entities,region_payload_bytes,world_tick_ms,extract_ms,gpu_ms,tick_to_completion_ms,live_page_bytes,committed_block_bytes,root_bytes,retiring_bytes,staging_bytes,device_local_bytes,fine_pixels,coarse_pixels,canopy_groups,first_bind_p95_us,reread_bytes,portable_uploads,native_uploads,visible_voxel_pixels,desired_bark_mask,sampled_bark_mask,selected_voxel_bricks,retire_interval_ms,atlas_copy_bytes,atlas_binding_bytes,pipeline_creations,pipeline_create_ms,rhi_prepare_ms,rdg_compile_ms,coarse_ground_pixels,fine_ground_pixels,group_candidates,occluded_candidates,issued_candidates,selected_ranges,selected_packets,oak_instances,bvh_nodes,bvh_pruned,unique_canopy_groups,all_slot_atlas_bytes,vsm_requested,vsm_hits,vsm_updated,vsm_empty,vsm_deferred,vsm_parent_pixels,vsm_uncovered_pixels,vsm_shadowed_pixels,vsm_pass_ms,vsm_cache_bytes,streamed_voxel_pixels,canopy_triangles,resident_voxel_groups,page_uploads"
    )?;
    let mut first_wanted = [None; 28];
    let mut first_pixel_ms = [None; 28];
    let mut voxel_pixels = 0;
    let mut crossed = false;
    let mut fine = false;
    let mut geometry = false;
    let mut fine_ground = false;
    let mut peak_active = 0;
    let mut dual = false;
    let (mut shadow_hits, mut shadow_updates, mut shadowed) = (0, 0, 0);
    let player_start = if kind == "silver" {
        engine
            .movement
            .target(&engine.world)
            .map(|id| (id, engine.world.entities[&id].local.w_axis.truncate()))
    } else {
        None
    };
    let mut distance = 0f32;
    let mut last_bytes = 0;
    let mut last_retired = None;
    let preroll = if woodland { 80 } else { 0 };
    for i in 0..frames + preroll {
        engine.camera = if woodland {
            let progress =
                i.saturating_sub(preroll) as f32 / (frames.saturating_sub(1).max(1) as f32);
            (engine
                .camera_route
                .context("forest camera route missing")?
                .sample)(progress)
        } else {
            regression_camera(&kind, i)
        };
        let second = (!woodland && i == 76).then(|| OffscreenView {
            camera: Camera {
                target: Vec3::new(-5., 2., -4.),
                ..engine.camera
            },
            extent: [320, 180],
            post: post::Settings::default(),
        });
        ensure!(
            engine.tick_with_view(1. / 30., extent, second)?,
            "unexpected admission drop"
        );
        let deadline = Instant::now() + Duration::from_secs(45);
        let mut first = None;
        while first.is_none() || (second.is_some() && !dual) {
            if let Some(v) = engine.take_frame() {
                first = Some(v.map_err(anyhow::Error::msg)?)
            }
            if second.is_some()
                && let Some(v) = engine.take_secondary_frame()
            {
                let f = v.map_err(anyhow::Error::msg)?;
                ensure!(f.extent == [320, 180]);
                dual = true
            }
            ensure!(Instant::now() < deadline, "frame timeout");
            std::thread::sleep(Duration::from_micros(200));
        }
        let f = first.context("missing primary frame")?;
        if let Some((id, start)) = player_start {
            let pos = engine.world.entities[&id].local.w_axis.truncate();
            let cell = |p: Vec3| ((p.x / 32.).floor() as i32, (p.z / 32.).floor() as i32);
            crossed |= cell(pos) != cell(start);
            distance = distance.max(pos.distance(start));
        }
        let c = engine.residency.as_ref().unwrap().counts();
        if let Some(report) = &mut crowd {
            report.observe(&engine.world, i.checked_sub(preroll), c, &f.profile)?;
        }
        let k = |s| f.counters.get(s).copied().unwrap_or_default();
        let streamed = k("streamed voxel pixels");
        ensure!(
            streamed <= k("visible voxel pixels"),
            "streamed voxel counter exceeds total"
        );
        uploaded |= k("forest page uploads") > 0;
        let m = &f.memory.managed;
        let now = Instant::now();
        let vsm = [
            "VSM requested pages",
            "VSM cache hits",
            "VSM updated pages",
            "VSM empty pages",
            "VSM deferred pages",
            "VSM parent pixels",
            "VSM uncovered pixels",
            "VSM shadowed pixels",
        ]
        .map(k);
        ensure!(
            vsm[0] == vsm[1] + vsm[2] + vsm[3] + vsm[4],
            "VSM lost page demand"
        );
        shadow_hits += vsm[1];
        shadow_updates += vsm[2];
        shadowed += vsm[7];
        let shadow_ms: f64 = f
            .passes
            .iter()
            .filter(|p| p.name.starts_with("VSM "))
            .map(|p| p.ms)
            .sum();
        let shadow_bytes: u64 = m
            .purposes
            .iter()
            .filter(|p| {
                matches!(
                    p.name.as_ref(),
                    "Physical shadow depths" | "Physical shadow page identities"
                )
            })
            .map(|p| p.capacity_bytes)
            .sum();
        if woodland && i >= preroll {
            if let Some(encoder) = encoder.as_mut() {
                encoder.write(&f)?;
            }
            loaded_voxel_frames += usize::from(streamed > 0);
            joint_frames += usize::from(
                c.pages > 0
                    && streamed > 0
                    && k("canopy triangles") > 0
                    && k("resident canopy groups") > 0
                    && k("fine bark pixels") > 0
                    && k("fine ground pixels") > 0
                    && vsm[7] > 0,
            );
        }
        fine_ground |= k("fine ground pixels") > 0;
        ensure!(
            k("eligible group requests")
                == k("issued group requests") + k("occluded group requests"),
            "invalid group feedback counters"
        );
        let desired = k("desired bark mask");
        let sampled = k("sampled bark mask");
        for i in 0..28 {
            if desired & (1 << i) != 0 {
                first_wanted[i].get_or_insert(now);
            }
            if sampled & (1 << i) != 0
                && let Some(t) = first_wanted[i]
            {
                first_pixel_ms[i].get_or_insert(now.duration_since(t).as_secs_f64() * 1000.);
            }
        }
        voxel_pixels += k("visible voxel pixels");
        fine |= k("fine bark pixels") > 0;
        geometry |= k("resident canopy groups") > 0;
        peak_active = peak_active.max(c.active);
        last_bytes = m.stream_root_bytes
            + m.stream_pool_bytes
            + m.stream_staging_bytes
            + m.stream_dedicated_bytes
            + m.texture_pool_bytes()
            + shadow_bytes;
        let p = &f.profile;
        let retired = p
            .cpu_times_us
            .as_ref()
            .context("frame clock missing")?
            .retired;
        let interval = last_retired
            .replace(retired)
            .map_or(0., |t| (retired - t) as f64 / 1000.);
        writeln!(
            csv,
            "{i},{total},{},{},{},{},{:.5},{:.5},{:.5},{:.5},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.5},{},{},{},{:.5},{:.5},{:.5},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.5},{},{},{},{},{}",
            c.pages,
            c.proxies,
            c.active,
            c.payload_bytes,
            p.main_ms,
            p.extract_ms,
            p.gpu_span_ms.unwrap_or_default(),
            p.tick_to_completion_ms.unwrap_or_default(),
            m.device_local.stream_page,
            m.stream_pool_bytes,
            m.stream_root_bytes,
            m.stream_retiring_bytes,
            m.stream_staging_bytes,
            f.memory.device_local_bytes,
            k("fine bark pixels"),
            k("coarse bark pixels"),
            k("resident canopy groups"),
            k("forest first use p95 us"),
            k("forest reread bytes"),
            k("stream host uploads"),
            k("stream DirectStorage uploads"),
            k("visible voxel pixels"),
            desired,
            sampled,
            k("selected voxel bricks"),
            interval,
            p.tile_atlas_copy_bytes,
            p.tile_atlas_binding_bytes,
            p.pipeline_creations,
            p.pipeline_create_ms,
            p.rhi_prepare_ms,
            p.compile_ms,
            k("coarse ground pixels"),
            k("fine ground pixels"),
            k("eligible group requests"),
            k("occluded group requests"),
            k("issued group requests"),
            k("selected packet ranges"),
            k("selected packet lanes"),
            k("forest oak instances"),
            k("visited spatial nodes"),
            k("pruned spatial nodes"),
            k("unique canopy demands"),
            m.texture_pool_bytes(),
            vsm[0],
            vsm[1],
            vsm[2],
            vsm[3],
            vsm[4],
            vsm[5],
            vsm[6],
            vsm[7],
            shadow_ms,
            shadow_bytes,
            streamed,
            k("canopy triangles"),
            k("resident voxel groups"),
            k("forest page uploads")
        )?;
        csv.flush()?;
        if (woodland && i == preroll + frames / 2)
            || (!woodland && (i == 74 || (frames < 180 && i + 1 == frames)))
        {
            render_lab::recording::save_capture(
                output.join(format!("{kind}.png")),
                f.extent,
                f.pixels,
            )?;
        }
    }
    csv.flush()?;
    if woodland {
        if let Some(encoder) = encoder {
            encoder.finish()?;
        }
        if let Some(report) = crowd {
            report.finish()?;
        }
        println!(
            "Completed {frames} frames, {joint_frames} joint frames, {loaded_voxel_frames} frames shaded from streamed bricks, page uploads {uploaded}"
        );
        ensure!(
            fine && fine_ground
                && geometry
                && uploaded
                && shadow_hits > 0
                && shadow_updates > 0
                && shadowed > 0,
            "missing combined forest evidence"
        );
        ensure!(
            !require_voxels || joint_frames > 0,
            "no frames combined streamed-brick pixels with both virtual textures, geometry and VSM"
        );
        return Ok(());
    }
    if frames < 180 {
        println!(
            "{kind}: {frames} completed frames at {}x{}, sampled fine bark {fine}, refined canopy {geometry}, {voxel_pixels} voxel pixels",
            extent[0], extent[1]
        );
        return Ok(());
    }
    ensure!(
        shadow_hits > 0 && shadow_updates > 0 && shadowed > 0,
        "missing VSM cache reuse or visible shadows"
    );
    let mut latencies = first_pixel_ms.into_iter().flatten().collect::<Vec<_>>();
    latencies.sort_by(f64::total_cmp);
    let requested = first_wanted.into_iter().flatten().count();
    ensure!(!latencies.is_empty(), "no visible fine mip tiles");
    let p95 = latencies[(95 * latencies.len()).div_ceil(100) - 1];
    println!(
        "first bark pixel P95 {p95:.2} ms, {} of {requested} requested tiles, {voxel_pixels} visible voxel samples, crossed cell {crossed}",
        latencies.len()
    );
    println!(
        "{kind}: {total} placements, {ordinary} persistent entities, {peak_active} peak interactive placements, character travel {distance:.2} m, dual view {dual}, final stream bytes {last_bytes}"
    );
    ensure!(
        fine && fine_ground && geometry && dual && voxel_pixels > 0,
        "missing sampled fine texture, refined geometry or secondary view"
    );
    ensure!(
        last_bytes == 0,
        "visual streaming allocations survived exit"
    );
    if kind == "silver" {
        ensure!(
            peak_active > 0 && distance > 0.05 && crossed,
            "character did not interact or move"
        )
    } else {
        ensure!(peak_active == 0, "camera alone activated simulation")
    }
    Ok(())
}

fn regression_camera(kind: &str, i: usize) -> Camera {
    let focus = if i < 45 {
        22.
    } else if i < 95 {
        if i % 30 < 15 { 12. } else { -2. }
    } else if i < 140 {
        0.
    } else {
        3500.
    };
    let mut camera = Camera {
        near_floor: 0.,
        target: Vec3::new(focus, 2., 0.),
        distance: if i < 40 { 16. - i as f32 * 0.18 } else { 10. },
        pitch: 0.13,
        yaw: 0.07,
    };
    if kind == "silver" && i < 140 {
        camera.target = Vec3::new(0., 1.2, -1.);
        camera.distance = 7.
    }
    camera
}
