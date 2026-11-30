//! Replay the out-of-core woodland streaming route and Vulkan submission, logging per-frame residency metrics.
#[path = "world_residency/patrol.rs"]
mod patrol;

use anyhow::{Context, Result, ensure};
use render_lab::experiments::{self, vegetation::streaming};
use std::{
    io::{BufWriter, Write},
    path::PathBuf,
    time::{Duration, Instant},
};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let kind = args.next().unwrap_or_else(|| "library".into());
    ensure!(
        matches!(
            kind.as_str(),
            "library" | "library-paging" | "library-bench"
        ),
        "expected library, library-paging or library-bench"
    );
    let require_voxels = kind == "library-paging";
    let record = kind == "library" || require_voxels;
    let output = PathBuf::from(args.next().unwrap_or_else(|| "target/world-replay".into()));
    let frames = args
        .next()
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(450);
    let width = args
        .next()
        .map(|v| v.parse::<u32>())
        .transpose()?
        .unwrap_or(1280);
    let pixel_error = args.next().map(|v| v.parse::<f32>()).transpose()?;
    let npcs = args
        .next()
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(streaming::DEFAULT_NPCS);
    ensure!(
        (1..=1800).contains(&frames) && (32..=1920).contains(&width) && args.next().is_none(),
        "usage: world_residency {{library|library-paging|library-bench}} DIR [FRAMES] [WIDTH] [LIBRARY_PIXEL_ERROR] [NPC_COUNT]"
    );
    let extent = [width, width * 9 / 16];
    std::fs::create_dir_all(&output)?;
    if record {
        ensure!(
            extent.iter().all(|n| n % 2 == 0),
            "MP4 needs even dimensions"
        );
    }
    let world = streaming::woodland_population(
        pixel_error.unwrap_or(streaming::DEFAULT_PIXEL_ERROR),
        npcs,
    )?;
    let total = world.regions.as_ref().unwrap().placements();
    let mut engine = experiments::open(world)?;
    engine.set_ordered_completions(true);
    let mut encoder = record
        .then(|| render_lab::recording::Encoder::open(&output.join("library.mp4"), extent, 30))
        .transpose()?;
    let mut crowd = patrol::PatrolReport::create(&output, &engine.world, npcs)?;
    let mut joint_frames = 0;
    let mut loaded_voxel_frames = 0;
    let mut uploaded = false;
    let mut csv = BufWriter::new(std::fs::File::create(output.join(format!("{kind}.csv")))?);
    writeln!(
        csv,
        "frame,placements,pages,proxy_count,active_entities,region_payload_bytes,world_tick_ms,extract_ms,gpu_ms,tick_to_completion_ms,live_page_bytes,committed_block_bytes,root_bytes,retiring_bytes,staging_bytes,device_local_bytes,fine_pixels,coarse_pixels,canopy_groups,first_bind_p95_us,reread_bytes,portable_uploads,native_uploads,visible_voxel_pixels,desired_bark_mask,sampled_bark_mask,selected_voxel_bricks,retire_interval_ms,atlas_copy_bytes,atlas_binding_bytes,pipeline_creations,pipeline_create_ms,rhi_prepare_ms,rdg_compile_ms,coarse_ground_pixels,fine_ground_pixels,group_candidates,occluded_candidates,issued_candidates,selected_ranges,selected_packets,oak_instances,bvh_nodes,bvh_pruned,unique_canopy_groups,all_slot_atlas_bytes,vsm_requested,vsm_hits,vsm_updated,vsm_empty,vsm_deferred,vsm_parent_pixels,vsm_uncovered_pixels,vsm_shadowed_pixels,vsm_pass_ms,vsm_cache_bytes,streamed_voxel_pixels,canopy_triangles,resident_voxel_groups,page_uploads"
    )?;
    let mut fine = false;
    let mut geometry = false;
    let mut fine_ground = false;
    let (mut shadow_hits, mut shadow_updates, mut shadowed) = (0, 0, 0);
    let mut last_retired = None;
    let preroll = 80;
    for i in 0..frames + preroll {
        let progress = i.saturating_sub(preroll) as f32 / (frames.saturating_sub(1).max(1) as f32);
        engine.camera = (engine
            .camera_route
            .context("forest camera route missing")?
            .sample)(progress);
        ensure!(engine.tick(1. / 30., extent)?, "unexpected admission drop");
        let deadline = Instant::now() + Duration::from_secs(45);
        let f = loop {
            if let Some(v) = engine.take_frame() {
                break v.map_err(anyhow::Error::msg)?;
            }
            ensure!(Instant::now() < deadline, "frame timeout");
            std::thread::sleep(Duration::from_micros(200));
        };
        let c = engine.residency.as_ref().unwrap().counts();
        crowd.observe(&engine.world, i.checked_sub(preroll), c, &f.profile)?;
        let k = |s| f.counters.get(s).copied().unwrap_or_default();
        let streamed = k("streamed voxel pixels");
        ensure!(
            streamed <= k("visible voxel pixels"),
            "streamed voxel counter exceeds total"
        );
        uploaded |= k("forest page uploads") > 0;
        let m = &f.memory.managed;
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
        if i >= preroll {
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
        fine |= k("fine bark pixels") > 0;
        fine_ground |= k("fine ground pixels") > 0;
        geometry |= k("resident canopy groups") > 0;
        ensure!(
            k("eligible group requests")
                == k("issued group requests") + k("occluded group requests"),
            "invalid group feedback counters"
        );
        let desired = k("desired bark mask");
        let sampled = k("sampled bark mask");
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
        if i == preroll + frames / 2 {
            render_lab::recording::save_capture(
                output.join(format!("{kind}.png")),
                f.extent,
                f.pixels,
            )?;
        }
    }
    csv.flush()?;
    if let Some(encoder) = encoder {
        encoder.finish()?;
    }
    crowd.finish()?;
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
    Ok(())
}
