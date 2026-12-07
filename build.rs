use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

struct ShaderTarget<'a> {
    out: &'a str,
    source: &'a str,
    stage: &'a str,
    defines: &'a [&'a str],
    per_primitive_locations: &'a [u32],
}

const fn target<'a>(out: &'a str, source: &'a str, stage: &'a str) -> ShaderTarget<'a> {
    ShaderTarget {
        out,
        source,
        stage,
        defines: &[],
        per_primitive_locations: &[],
    }
}

const fn variant<'a>(
    out: &'a str,
    source: &'a str,
    stage: &'a str,
    defines: &'a [&'a str],
) -> ShaderTarget<'a> {
    ShaderTarget {
        out,
        source,
        stage,
        defines,
        per_primitive_locations: &[],
    }
}

const fn frag_per_prim<'a>(
    out: &'a str,
    source: &'a str,
    defines: &'a [&'a str],
    per_primitive_locations: &'a [u32],
) -> ShaderTarget<'a> {
    ShaderTarget {
        out,
        source,
        stage: "fragment",
        defines,
        per_primitive_locations,
    }
}

fn main() {
    export_builtin_presets();
    build_storage();
    build_ngx();
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
        println!("cargo:rerun-if-changed=windows.manifest");
        println!("cargo:rustc-link-arg-bins=/MANIFESTINPUT:windows.manifest");
    }
    println!("cargo:rerun-if-env-changed=SLANGC");
    let mut shader_sources = HashMap::new();
    collect_shader_files(Path::new("shaders"), &mut shader_sources);

    let targets: &[ShaderTarget<'_>] = &[
        // Tests
        target(
            "atlas_sample_probe.comp",
            "tests/atlas_sample_probe.slang",
            "compute",
        ),
        target(
            "retained_buffer_probe.comp",
            "tests/retained_buffer_probe.slang",
            "compute",
        ),
        variant(
            "retained_buffer_append.comp",
            "tests/retained_buffer_probe.slang",
            "compute",
            &["-DAPPEND_PROBE"],
        ),
        target(
            "storage_image_write.comp",
            "tests/storage_image_probe.slang",
            "compute",
        ),
        variant(
            "storage_image_accum.comp",
            "tests/storage_image_probe.slang",
            "compute",
            &["-DACCUMULATE"],
        ),
        // Post-processing
        target("tone_map.comp", "post/tone_map.slang", "compute"),
        variant(
            "tone_map_image.comp",
            "post/tone_map.slang",
            "compute",
            &["-DINPUT_IMAGE"],
        ),
        target("taa.comp", "post/taa.slang", "compute"),
        variant(
            "taa_debug.comp",
            "post/taa.slang",
            "compute",
            &["-DVISUALIZE"],
        ),
        target("dlss_input.comp", "post/dlss.slang", "compute"),
        target("motion_view.comp", "post/motion_view.slang", "compute"),
        target(
            "motion_trajectory.comp",
            "post/motion_trajectory.slang",
            "compute",
        ),
        // Effects
        target(
            "water_integrate.comp",
            "effects/water_integrate.slang",
            "compute",
        ),
        target(
            "water_surface.comp",
            "effects/water_surface.slang",
            "compute",
        ),
        target(
            "river_surface.comp",
            "effects/river_surface.slang",
            "compute",
        ),
        variant(
            "river_previous.comp",
            "effects/river_surface.slang",
            "compute",
            &["-DPREVIOUS"],
        ),
        target(
            "river_reflections.comp",
            "effects/river_reflections.slang",
            "compute",
        ),
        // GPU Compute Particles
        target(
            "particle_simulate.comp",
            "particles/particle_simulate.slang",
            "compute",
        ),
        target(
            "particle_emit.comp",
            "particles/particle_emit.slang",
            "compute",
        ),
        target(
            "particle_bin.comp",
            "particles/particle_bin.slang",
            "compute",
        ),
        target(
            "particle_shade.comp",
            "particles/particle_shade.slang",
            "compute",
        ),
        // Geometry: Plain, Ordinary, Skin, Outlines, Plants & Visibility
        target("plain.mesh", "geometry/plain_mesh.slang", "mesh"),
        variant(
            "alpha_mask.mesh",
            "geometry/plain_mesh.slang",
            "mesh",
            &["-DALPHA_MASK"],
        ),
        variant(
            "district.mesh",
            "geometry/plain_mesh.slang",
            "mesh",
            &["-DDISTRICT_HLOD"],
        ),
        variant(
            "district_partial.mesh",
            "geometry/plain_mesh.slang",
            "mesh",
            &["-DDISTRICT_HLOD", "-DPARTIAL_COVERAGE"],
        ),
        frag_per_prim(
            "alpha_mask.frag",
            "geometry/alpha_mask_frag.slang",
            &[],
            &[0],
        ),
        frag_per_prim(
            "visibility.frag",
            "geometry/visibility_frag.slang",
            &[],
            &[0],
        ),
        frag_per_prim(
            "visibility_plant.frag",
            "geometry/visibility_frag.slang",
            &["-DPLANTS"],
            &[0, 1],
        ),
        target(
            "ordinary_cull.comp",
            "geometry/ordinary_cull.slang",
            "compute",
        ),
        target(
            "ordinary_work.comp",
            "geometry/ordinary_work.slang",
            "compute",
        ),
        target("ordinary.mesh", "geometry/ordinary_mesh.slang", "mesh"),
        target(
            "ordinary_slots.comp",
            "geometry/ordinary_slots.slang",
            "compute",
        ),
        variant(
            "ordinary_placed.comp",
            "geometry/ordinary_slots.slang",
            "compute",
            &["-DPLACED"],
        ),
        target("skin.comp", "geometry/skin.slang", "compute"),
        variant(
            "skin_previous.comp",
            "geometry/skin.slang",
            "compute",
            &["-DPOSITION_ONLY"],
        ),
        target(
            "outline_edges.comp",
            "geometry/outline_edges.slang",
            "compute",
        ),
        target(
            "outline_hull.mesh",
            "geometry/outline_hull_mesh.slang",
            "mesh",
        ),
        target(
            "outline_quad.mesh",
            "geometry/outline_quad_mesh.slang",
            "mesh",
        ),
        target(
            "outline_image.comp",
            "geometry/outline_image.slang",
            "compute",
        ),
        target("plants.comp", "geometry/plants.slang", "compute"),
        variant(
            "plants_previous.comp",
            "geometry/plants.slang",
            "compute",
            &["-DPREVIOUS"],
        ),
        target("plant_proxy.comp", "geometry/plant_proxy.slang", "compute"),
        variant(
            "skeletal_proxy.comp",
            "geometry/plant_proxy.slang",
            "compute",
            &["-DSKELETAL_PROXY"],
        ),
        variant(
            "plant_proxy_indexed.comp",
            "geometry/plant_proxy.slang",
            "compute",
            &["-DINDEXED"],
        ),
        variant(
            "plant_shadow_detail.comp",
            "geometry/plant_proxy.slang",
            "compute",
            &["-DINDEXED", "-DDETAIL"],
        ),
        target(
            "surface_motion.comp",
            "geometry/surface_motion.slang",
            "compute",
        ),
        target(
            "surface_tail.comp",
            "geometry/surface_tail.slang",
            "compute",
        ),
        target(
            "count_region_visibility.comp",
            "geometry/count_region_visibility.slang",
            "compute",
        ),
        // Geometry: Cluster LOD
        target("instances.comp", "geometry/instances.slang", "compute"),
        target(
            "cluster_tables.comp",
            "geometry/cluster_tables.slang",
            "compute",
        ),
        variant(
            "regional_cluster_tables.comp",
            "geometry/cluster_tables.slang",
            "compute",
            &["-DREGIONAL_SLOTS"],
        ),
        target("bvh.comp", "geometry/bvh.slang", "compute"),
        variant(
            "bvh_last.comp",
            "geometry/bvh.slang",
            "compute",
            &["-DLAST_LEVEL"],
        ),
        target(
            "cluster_cull.comp",
            "geometry/cluster_cull.slang",
            "compute",
        ),
        target("occlusion.comp", "geometry/occlusion.slang", "compute"),
        variant(
            "occlusion_post.comp",
            "geometry/occlusion.slang",
            "compute",
            &["-DPOST"],
        ),
        variant(
            "occlusion_bricks.comp",
            "geometry/occlusion.slang",
            "compute",
            &["-DBRICKS"],
        ),
        variant(
            "occlusion_bricks_post.comp",
            "geometry/occlusion.slang",
            "compute",
            &["-DBRICKS", "-DPOST"],
        ),
        target("hiz.comp", "geometry/hiz.slang", "compute"),
        variant(
            "hiz_depth.comp",
            "geometry/hiz.slang",
            "compute",
            &["-DSOURCE_DEPTH"],
        ),
        variant(
            "hiz_winners.comp",
            "geometry/hiz.slang",
            "compute",
            &["-DSOURCE_WINNERS"],
        ),
        target("cluster.mesh", "geometry/cluster_mesh.slang", "mesh"),
        variant(
            "cluster_plant.mesh",
            "geometry/cluster_mesh.slang",
            "mesh",
            &["-DPLANTS"],
        ),
        // Geometry: Voxel Bricks
        target("brick.mesh", "geometry/brick_mesh.slang", "mesh"),
        frag_per_prim(
            "brick.frag",
            "geometry/brick_frag.slang",
            &[],
            &[0, 1, 2, 3, 4, 5, 6, 7, 8],
        ),
        target("brick_seed.comp", "geometry/brick_seed.slang", "compute"),
        variant(
            "brick_seed_merge.comp",
            "geometry/brick_seed.slang",
            "compute",
            &["-DMERGE"],
        ),
        target(
            "brick_raster.comp",
            "geometry/brick_raster.slang",
            "compute",
        ),
        variant(
            "brick_raster_measure.comp",
            "geometry/brick_raster.slang",
            "compute",
            &["-DMEASURE"],
        ),
        target(
            "brick_bin_prefix.comp",
            "geometry/brick_bin_prefix.slang",
            "compute",
        ),
        target(
            "brick_bin_scatter.comp",
            "geometry/brick_bin_scatter.slang",
            "compute",
        ),
        target(
            "brick_resolve.comp",
            "geometry/brick_resolve.slang",
            "compute",
        ),
        variant(
            "brick_resolve_direct.comp",
            "geometry/brick_resolve.slang",
            "compute",
            &["-DDIRECT_IMAGE"],
        ),
        target(
            "brick_resolve_job.comp",
            "geometry/brick_resolve_job.slang",
            "compute",
        ),
        variant(
            "brick_resolve_job_direct.comp",
            "geometry/brick_resolve_job.slang",
            "compute",
            &["-DDIRECT_IMAGE"],
        ),
        target(
            "brick_compare.comp",
            "geometry/brick_compare.slang",
            "compute",
        ),
        target("brick_clas.comp", "geometry/brick_clas.slang", "compute"),
        variant(
            "shadow_cut_roots.comp",
            "geometry/brick_clas.slang",
            "compute",
            &["-DROOT_CUT"],
        ),
        // Materials & Visibility Classification
        target("classify.comp", "materials/classify.slang", "compute"),
        variant(
            "scatter.comp",
            "materials/classify.slang",
            "compute",
            &["-DSCATTER"],
        ),
        target("allocate.comp", "materials/allocate.slang", "compute"),
        target(
            "material_feedback.comp",
            "materials/material_feedback.slang",
            "compute",
        ),
        target("pbr.comp", "materials/pbr.slang", "compute"),
        variant(
            "pbr_scene.comp",
            "materials/pbr.slang",
            "compute",
            &["-DSCENE_LIGHTING"],
        ),
        target("toon.comp", "materials/toon.slang", "compute"),
        variant(
            "toon_scene.comp",
            "materials/toon.slang",
            "compute",
            &["-DSCENE_LIGHTING"],
        ),
        target(
            "mixed_material.comp",
            "materials/mixed_material.slang",
            "compute",
        ),
        variant(
            "mixed_toon.comp",
            "materials/mixed_material.slang",
            "compute",
            &["-DCEL"],
        ),
        target("character.comp", "materials/character.slang", "compute"),
        variant(
            "character_gi.comp",
            "materials/character.slang",
            "compute",
            &["-DMATERIAL_INDIRECT"],
        ),
        variant(
            "water_material.comp",
            "materials/effect_material.slang",
            "compute",
            &["-DWATER"],
        ),
        variant(
            "stone_material.comp",
            "materials/effect_material.slang",
            "compute",
            &["-DSTONE"],
        ),
        target(
            "river_material.comp",
            "materials/river_material.slang",
            "compute",
        ),
        target(
            "vegetation_material.comp",
            "materials/vegetation_material.slang",
            "compute",
        ),
        variant(
            "vegetation_scene.comp",
            "materials/vegetation_material.slang",
            "compute",
            &["-DSCENE_LIGHTING"],
        ),
        variant(
            "vegetation_bark.comp",
            "materials/vegetation_material.slang",
            "compute",
            &["-DBARK"],
        ),
        variant(
            "vegetation_bark_scene.comp",
            "materials/vegetation_material.slang",
            "compute",
            &["-DBARK", "-DSCENE_LIGHTING"],
        ),
        variant(
            "vegetation_ground.comp",
            "materials/vegetation_material.slang",
            "compute",
            &["-DGROUND"],
        ),
        variant(
            "vegetation_ground_scene.comp",
            "materials/vegetation_material.slang",
            "compute",
            &["-DGROUND", "-DSCENE_LIGHTING"],
        ),
        variant(
            "river_ground.comp",
            "materials/vegetation_material.slang",
            "compute",
            &["-DRIVER_GROUND", "-DGROUND"],
        ),
        variant(
            "river_ground_scene.comp",
            "materials/vegetation_material.slang",
            "compute",
            &["-DRIVER_GROUND", "-DGROUND", "-DSCENE_LIGHTING"],
        ),
        variant(
            "gi_woodland_soil.comp",
            "materials/vegetation_material.slang",
            "compute",
            &["-DGI_STUDY", "-DGROUND", "-DKARST_SOIL"],
        ),
        variant(
            "gi_limestone.comp",
            "materials/vegetation_material.slang",
            "compute",
            &["-DGI_STUDY", "-DGROUND", "-DLIMESTONE"],
        ),
        variant(
            "gi_foliage.comp",
            "materials/vegetation_material.slang",
            "compute",
            &["-DGI_STUDY"],
        ),
        variant(
            "gi_bark.comp",
            "materials/vegetation_material.slang",
            "compute",
            &["-DGI_STUDY", "-DBARK"],
        ),
        target("blend_bins.comp", "materials/blend_bins.slang", "compute"),
        target(
            "blend_resolve.comp",
            "materials/blend_resolve.slang",
            "compute",
        ),
        variant(
            "blend_resolve_motion.comp",
            "materials/blend_resolve.slang",
            "compute",
            &["-DMOTION_OUTPUT"],
        ),
        // Lighting: IBL
        target("ibl_sky.comp", "lighting/ibl/ibl_sky.slang", "compute"),
        target(
            "vegetation_sky.comp",
            "lighting/ibl/vegetation_sky.slang",
            "compute",
        ),
        // Lighting: Shadows (VSM, Shadow Cut & MegaGeometry RT)
        target(
            "vsm_mark.comp",
            "lighting/shadows/vsm_mark.slang",
            "compute",
        ),
        variant(
            "vsm_actor_mark.comp",
            "lighting/shadows/vsm_mark.slang",
            "compute",
            &["-DACTOR_DEPTH"],
        ),
        target(
            "vsm_allocate.comp",
            "lighting/shadows/vsm_allocate.slang",
            "compute",
        ),
        target(
            "vsm_clear.comp",
            "lighting/shadows/vsm_clear.slang",
            "compute",
        ),
        target(
            "vsm_probe.comp",
            "lighting/shadows/vsm_probe.slang",
            "compute",
        ),
        target(
            "vsm_raster.comp",
            "lighting/shadows/vsm_raster.slang",
            "compute",
        ),
        target(
            "vsm_skin_bounds.comp",
            "lighting/shadows/vsm_skin_bounds.slang",
            "compute",
        ),
        target(
            "vsm_skin_jobs.comp",
            "lighting/shadows/vsm_skin_jobs.slang",
            "compute",
        ),
        target(
            "vsm_raster_skinned.comp",
            "lighting/shadows/vsm_raster_skinned.slang",
            "compute",
        ),
        target(
            "skinned_vsm_resolve.comp",
            "lighting/shadows/skinned_vsm_resolve.slang",
            "compute",
        ),
        variant(
            "skinned_vsm_mask.comp",
            "lighting/shadows/skinned_vsm_resolve.slang",
            "compute",
            &["-DMASK_OUTPUT"],
        ),
        target(
            "regional_vsm_resolve.comp",
            "lighting/shadows/regional_vsm_resolve.slang",
            "compute",
        ),
        variant(
            "regional_vsm_mask.comp",
            "lighting/shadows/regional_vsm_resolve.slang",
            "compute",
            &["-DMASK_OUTPUT"],
        ),
        target(
            "shadow_cut_cost.comp",
            "lighting/shadows/shadow_cut_cost.slang",
            "compute",
        ),
        target(
            "shadow_cut_priority.comp",
            "lighting/shadows/shadow_cut_priority.slang",
            "compute",
        ),
        target(
            "shadow_cut_admit.comp",
            "lighting/shadows/shadow_cut_admit.slang",
            "compute",
        ),
        target(
            "mega_clusters.comp",
            "lighting/shadows/mega_clusters.slang",
            "compute",
        ),
        variant(
            "mega_finalize.comp",
            "lighting/shadows/mega_clusters.slang",
            "compute",
            &["-DFINALIZE"],
        ),
        target(
            "mega_shadow.rgen",
            "lighting/shadows/mega_shadow_rgen.slang",
            "raygeneration",
        ),
        variant(
            "proxy_shadow.rgen",
            "lighting/shadows/mega_shadow_rgen.slang",
            "raygeneration",
            &["-DPROXY_SHADOWS"],
        ),
        variant(
            "inline_shadow.comp",
            "lighting/shadows/mega_shadow_rgen.slang",
            "compute",
            &["-DPROXY_SHADOWS", "-DSCENE_RAY_INLINE"],
        ),
        target(
            "mega_shadow.rahit",
            "lighting/shadows/mega_shadow_rahit.slang",
            "anyhit",
        ),
        variant(
            "mega_gi.rahit",
            "lighting/shadows/mega_shadow_rahit.slang",
            "anyhit",
            &["-DGI_SHADOW"],
        ),
        target(
            "mega_shadow.rmiss",
            "lighting/shadows/mega_shadow_rmiss.slang",
            "miss",
        ),
        target(
            "opaque_shadow.rchit",
            "lighting/shadows/opaque_shadow_rchit.slang",
            "closesthit",
        ),
        // Lighting: Ray Acceleration & Preview
        target(
            "ray_gather.comp",
            "lighting/accel/ray_gather.slang",
            "compute",
        ),
        target(
            "ray_indices.comp",
            "lighting/accel/ray_indices.slang",
            "compute",
        ),
        variant(
            "skinned_templates.comp",
            "lighting/accel/skinned_clusters.slang",
            "compute",
            &["-DBUILD_TEMPLATES"],
        ),
        target(
            "skinned_instantiate.comp",
            "lighting/accel/skinned_clusters.slang",
            "compute",
        ),
        target(
            "ray_inspect.comp",
            "lighting/accel/ray_inspect.slang",
            "compute",
        ),
        target(
            "ray_refit.comp",
            "lighting/accel/ray_refit.slang",
            "compute",
        ),
        target(
            "ray_preview.rgen",
            "lighting/accel/ray_preview_rgen.slang",
            "raygeneration",
        ),
        target(
            "ray_preview.rmiss",
            "lighting/accel/ray_preview_rmiss.slang",
            "miss",
        ),
        target(
            "ray_preview.rchit",
            "lighting/accel/ray_preview_rchit.slang",
            "closesthit",
        ),
        // Lighting: ReSTIR DI & SVGF
        target(
            "restir_surface.comp",
            "lighting/restir/restir_surface.slang",
            "compute",
        ),
        target(
            "restir_reproject.comp",
            "lighting/restir/restir_reproject.slang",
            "compute",
        ),
        variant(
            "restir_reproject_stats.comp",
            "lighting/restir/restir_reproject.slang",
            "compute",
            &["-DREPROJECTION_STATS"],
        ),
        target(
            "restir_initial.comp",
            "lighting/restir/restir_initial.slang",
            "compute",
        ),
        target(
            "restir_spatial.comp",
            "lighting/restir/restir_spatial.slang",
            "compute",
        ),
        target(
            "restir_light.comp",
            "lighting/restir/restir_light.slang",
            "compute",
        ),
        target(
            "restir_temporal_filter.comp",
            "lighting/restir/restir_temporal_filter.slang",
            "compute",
        ),
        target(
            "restir_atrous.comp",
            "lighting/restir/restir_atrous.slang",
            "compute",
        ),
        target(
            "restir_commit.comp",
            "lighting/restir/restir_commit.slang",
            "compute",
        ),
        // Lighting: GI-1.2 Screen Probes & World Radiance Cache
        target("gi12_trace.comp", "lighting/gi/gi12_trace.slang", "compute"),
        variant(
            "gi12_inline.comp",
            "lighting/gi/gi12_trace.slang",
            "compute",
            &["-DPROXY_SHADOWS", "-DSCENE_RAY_INLINE"],
        ),
        target("gi12_cache.comp", "lighting/gi/gi12_cache.slang", "compute"),
        variant(
            "gi12_clear.comp",
            "lighting/gi/gi12_cache.slang",
            "compute",
            &["-DCLEAR_BATCH"],
        ),
        target("gi12_probe.comp", "lighting/gi/gi12_probe.slang", "compute"),
        target(
            "gi12_uncached.comp",
            "lighting/gi/gi12_uncached.slang",
            "compute",
        ),
        target(
            "gi12_resolve.comp",
            "lighting/gi/gi12_resolve.slang",
            "compute",
        ),
        target("gi12_store.comp", "lighting/gi/gi12_store.slang", "compute"),
        target(
            "gi12_mega.rgen",
            "lighting/gi/gi12_mega_rgen.slang",
            "raygeneration",
        ),
        variant(
            "gi12_proxy.rgen",
            "lighting/gi/gi12_mega_rgen.slang",
            "raygeneration",
            &["-DPROXY_SHADOWS"],
        ),
        target(
            "gi12_hit.rchit",
            "lighting/gi/gi12_hit_rchit.slang",
            "closesthit",
        ),
        variant(
            "gi12_cluster.rchit",
            "lighting/gi/gi12_hit_rchit.slang",
            "closesthit",
            &["-DGI_CLUSTER_HIT"],
        ),
        target("gi12_hit.rmiss", "lighting/gi/gi12_hit_rmiss.slang", "miss"),
    ];

    let compiler = env::var_os("SLANGC").unwrap_or_else(|| "slangc".into());
    let compiler_id = Command::new(&compiler)
        .arg("-v")
        .output()
        .map(|out| {
            let mut id = out.stdout;
            id.extend_from_slice(&out.stderr);
            id
        })
        .expect("install Vulkan SDK slangc or set SLANGC");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let jobs: Vec<ShaderJob<'_>> = targets
        .iter()
        .map(|t| ShaderJob {
            out_name: format!("{}.spv", t.out),
            source: t.source,
            stage: t.stage,
            defines: t.defines,
            per_primitive_locations: t.per_primitive_locations,
        })
        .collect();

    // Prune stale .spv/.meta files left over from removed shaders so OUT_DIR stays exact.
    let expected: HashSet<&str> = jobs.iter().map(|j| j.out_name.as_str()).collect();
    if let Ok(entries) = fs::read_dir(&out_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("spv")
                && let Some(name) = path.file_name().and_then(|n| n.to_str())
                && !expected.contains(name)
            {
                let _ = fs::remove_file(&path);
                let _ = fs::remove_file(out_dir.join(format!("{name}.meta")));
            }
        }
    }

    compile_shaders_parallel(&compiler, &compiler_id, &out_dir, &shader_sources, &jobs);
}

// Preserve the public compile-time preset constants without keeping another copy of their values.
fn export_builtin_presets() {
    fn module(name: &str) -> serde_json::Value {
        let path = Path::new("config").join(name);
        println!("cargo:rerun-if-changed={}", path.display());
        let bytes = fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
    }
    let city = module("citadel.json");
    let constants = format!(
        "pub const CITADEL_NPCS: usize = {city_npcs};\n\
         pub const CITADEL_SECONDS: f32 = {seconds}f32;\n",
        city_npcs = city["default_npcs"].as_u64().expect("citadel.default_npcs"),
        seconds = city["tour_seconds"].as_f64().expect("citadel.tour_seconds"),
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(out.join("builtin_presets.rs"), constants).expect("write built-in preset constants");
}

struct ShaderJob<'a> {
    out_name: String,
    source: &'a str,
    stage: &'a str,
    defines: &'a [&'a str],
    per_primitive_locations: &'a [u32],
}

fn normalize_shader_path(path: &Path) -> String {
    let text = path.to_string_lossy().replace('\\', "/");
    let text = text.strip_prefix("./").unwrap_or(&text);
    if let Ok(cwd) = env::current_dir() {
        let cwd_norm = cwd.to_string_lossy().replace('\\', "/");
        let prefix = format!("{}/", cwd_norm.trim_end_matches('/'));
        if let Some(rel) = text.strip_prefix(&prefix) {
            return rel.to_owned();
        }
        if text.len() > prefix.len() && text[..prefix.len()].eq_ignore_ascii_case(&prefix) {
            return text[prefix.len()..].to_owned();
        }
    }
    text.to_owned()
}

fn collect_shader_files(dir: &Path, files: &mut HashMap<String, Vec<u8>>) {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut entries: Vec<_> = fs::read_dir(dir)
        .expect("read shader directory")
        .map(|entry| entry.expect("shader directory entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_shader_files(&path, files);
        } else {
            println!("cargo:rerun-if-changed={}", path.display());
            let key = normalize_shader_path(&path);
            let bytes = fs::read(&path).expect("read shader source file");
            files.insert(key, bytes);
        }
    }
}

fn digest_shader_job(
    compiler_id: &[u8],
    job: &ShaderJob<'_>,
    deps: &[String],
    files: &HashMap<String, Vec<u8>>,
) -> Option<String> {
    let mut hasher = Sha256::new();
    hasher.update(b"render-lab-slang-spv-v3\0");
    hasher.update((compiler_id.len() as u64).to_le_bytes());
    hasher.update(compiler_id);
    hasher.update(job.stage.as_bytes());
    hasher.update((job.per_primitive_locations.len() as u64).to_le_bytes());
    for &loc in job.per_primitive_locations {
        hasher.update(loc.to_le_bytes());
    }
    hasher.update((job.defines.len() as u64).to_le_bytes());
    for def in job.defines {
        hasher.update((def.len() as u64).to_le_bytes());
        hasher.update(def.as_bytes());
    }
    hasher.update((deps.len() as u64).to_le_bytes());
    for dep in deps {
        hasher.update((dep.len() as u64).to_le_bytes());
        hasher.update(dep.as_bytes());
        if let Some(bytes) = files.get(dep) {
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        } else {
            let bytes = fs::read(dep).ok()?;
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(&bytes);
        }
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Some(hex)
}

fn parse_depfile(raw: &str) -> Vec<String> {
    let joined = raw.replace("\\\r\n", " ").replace("\\\n", " ");
    let bytes = joined.as_bytes();
    let mut body_start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if bytes[i] == b':' {
            body_start = i + 1;
            break;
        }
        i += 1;
    }
    let body = &joined[body_start..];
    let mut deps = Vec::new();
    let mut token = String::new();
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(&next) = chars.peek()
                && matches!(next, ' ' | ':' | '\\')
            {
                token.push(chars.next().unwrap());
                continue;
            }
            token.push(c);
        } else if c.is_whitespace() {
            if !token.is_empty() {
                let norm = normalize_shader_path(Path::new(&token));
                if !deps.contains(&norm) {
                    deps.push(norm);
                }
                token.clear();
            }
        } else {
            token.push(c);
        }
    }
    if !token.is_empty() {
        let norm = normalize_shader_path(Path::new(&token));
        if !deps.contains(&norm) {
            deps.push(norm);
        }
    }
    deps
}

fn shader_cache_valid(
    out_dir: &Path,
    compiler_id: &[u8],
    job: &ShaderJob<'_>,
    files: &HashMap<String, Vec<u8>>,
) -> bool {
    let spv_path = out_dir.join(&job.out_name);
    let Ok(meta_stat) = fs::metadata(&spv_path) else {
        return false;
    };
    if meta_stat.len() < 20 || meta_stat.len() % 4 != 0 {
        return false;
    }
    let meta_path = out_dir.join(format!("{}.meta", job.out_name));
    let Ok(meta_text) = fs::read_to_string(meta_path) else {
        return false;
    };
    let mut lines = meta_text.lines();
    let Some(saved_hash) = lines.next() else {
        return false;
    };
    let deps: Vec<String> = lines.filter(|l| !l.is_empty()).map(str::to_owned).collect();
    if deps.is_empty() {
        return false;
    }
    digest_shader_job(compiler_id, job, &deps, files).as_deref() == Some(saved_hash)
}

/// Inject `OpCapability MeshShadingEXT`, `OpExtension "SPV_EXT_mesh_shader"`, and
/// `OpDecorate %inVar PerPrimitiveEXT` on fragment shader inputs whose `Location`
/// is listed in `locations` (required by Slang 2026.17 for mesh-paired fragment inputs).
fn inject_per_primitive_ext(bytes: &[u8], locations: &[u32]) -> Result<Vec<u8>, String> {
    if locations.is_empty() {
        return Ok(bytes.to_vec());
    }
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return Err("invalid SPIR-V byte length".into());
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if words[0] != 0x0723_0203 {
        return Err("invalid SPIR-V magic".into());
    }
    const OP_CAPABILITY: u16 = 17;
    const OP_EXTENSION: u16 = 10;
    const OP_EXT_INST_IMPORT: u16 = 11;
    const OP_MEMORY_MODEL: u16 = 14;
    const OP_DECORATE: u16 = 71;
    const OP_VARIABLE: u16 = 59;
    const CAP_MESH_SHADING_EXT: u32 = 5283;
    const DEC_LOCATION: u32 = 30;
    const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
    const STORAGE_INPUT: u32 = 1;

    let mut has_cap = false;
    let mut has_ext = false;
    let mut input_vars = HashSet::new();
    let mut var_location = HashMap::<u32, u32>::new();
    let mut already_per_prim = HashSet::new();

    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if wc == 0 || i + wc > words.len() {
            return Err("corrupt SPIR-V stream".into());
        }
        let args = &words[i + 1..i + wc];
        match op {
            OP_CAPABILITY if args.first() == Some(&CAP_MESH_SHADING_EXT) => has_cap = true,
            OP_EXTENSION => {
                let mut raw = Vec::new();
                'ext: for &w in args {
                    for b in w.to_le_bytes() {
                        if b == 0 {
                            break 'ext;
                        }
                        raw.push(b);
                    }
                }
                if raw == b"SPV_EXT_mesh_shader" {
                    has_ext = true;
                }
            }
            OP_VARIABLE if args.len() >= 3 && args[2] == STORAGE_INPUT => {
                input_vars.insert(args[1]);
            }
            OP_DECORATE if args.len() >= 3 && args[1] == DEC_LOCATION => {
                var_location.insert(args[0], args[2]);
            }
            OP_DECORATE if args.len() >= 2 && args[1] == DEC_PER_PRIMITIVE_EXT => {
                already_per_prim.insert(args[0]);
            }
            _ => {}
        }
        i += wc;
    }

    let mut targets: Vec<u32> = input_vars
        .into_iter()
        .filter(|id| {
            var_location
                .get(id)
                .is_some_and(|loc| locations.contains(loc))
                && !already_per_prim.contains(id)
        })
        .collect();
    targets.sort_unstable();
    if targets.is_empty() {
        return Ok(bytes.to_vec());
    }

    let mut out = Vec::with_capacity(words.len() + 16 + targets.len() * 3);
    out.extend_from_slice(&words[..5]);
    let mut cap_emitted = has_cap;
    let mut ext_emitted = has_ext;
    let mut dec_emitted = false;
    let emit_ext = |dst: &mut Vec<u32>| {
        let name = b"SPV_EXT_mesh_shader\0";
        let word_len = name.len().div_ceil(4);
        dst.push((((1 + word_len) as u32) << 16) | u32::from(OP_EXTENSION));
        for chunk in name.chunks(4) {
            let mut buf = [0u8; 4];
            buf[..chunk.len()].copy_from_slice(chunk);
            dst.push(u32::from_le_bytes(buf));
        }
    };

    i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = (words[i] & 0xFFFF) as u16;
        if !cap_emitted && op != OP_CAPABILITY {
            out.push((2u32 << 16) | u32::from(OP_CAPABILITY));
            out.push(CAP_MESH_SHADING_EXT);
            cap_emitted = true;
        }
        if !ext_emitted && matches!(op, OP_EXT_INST_IMPORT | OP_MEMORY_MODEL) {
            emit_ext(&mut out);
            ext_emitted = true;
        }
        if !dec_emitted && op == OP_DECORATE {
            for &id in &targets {
                out.push((3u32 << 16) | u32::from(OP_DECORATE));
                out.push(id);
                out.push(DEC_PER_PRIMITIVE_EXT);
            }
            dec_emitted = true;
        }
        out.extend_from_slice(&words[i..i + wc]);
        i += wc;
    }
    if !dec_emitted {
        return Err("SPIR-V missing OpDecorate section for PerPrimitiveEXT".into());
    }
    let mut patched = Vec::with_capacity(out.len() * 4);
    for w in out {
        patched.extend_from_slice(&w.to_le_bytes());
    }
    Ok(patched)
}

fn compile_shaders_parallel(
    compiler: &std::ffi::OsStr,
    compiler_id: &[u8],
    out_dir: &Path,
    files: &HashMap<String, Vec<u8>>,
    jobs: &[ShaderJob<'_>],
) {
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(jobs.len().max(1));
    let next = AtomicUsize::new(0);
    let errors: Mutex<Vec<String>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= jobs.len() {
                        break;
                    }
                    if !errors.lock().unwrap().is_empty() {
                        break;
                    }
                    let job = &jobs[idx];
                    if shader_cache_valid(out_dir, compiler_id, job, files) {
                        continue;
                    }
                    let spv_path = out_dir.join(&job.out_name);
                    let tmp_spv = out_dir.join(format!("{}.tmp.spv", job.out_name));
                    let dep_path = out_dir.join(format!("{}.d", job.out_name));
                    let meta_path = out_dir.join(format!("{}.meta", job.out_name));
                    let output = Command::new(compiler)
                        .arg(Path::new("shaders").join(job.source))
                        .args([
                            "-target",
                            "spirv",
                            "-profile",
                            "spirv_1_5",
                            "-entry",
                            "main",
                            "-stage",
                            job.stage,
                            "-fvk-use-entrypoint-name",
                            "-matrix-layout-column-major",
                            "-I",
                            "shaders",
                            "-O3",
                        ])
                        .args(job.defines)
                        .arg("-depfile")
                        .arg(&dep_path)
                        .arg("-o")
                        .arg(&tmp_spv)
                        .output();
                    match output {
                        Ok(out) if out.status.success() => {
                            let dep_raw = fs::read_to_string(&dep_path).unwrap_or_default();
                            let _ = fs::remove_file(&dep_path);
                            let mut deps = parse_depfile(&dep_raw);
                            if deps.is_empty() {
                                deps.push(normalize_shader_path(
                                    &Path::new("shaders").join(job.source),
                                ));
                            }
                            if !job.per_primitive_locations.is_empty() {
                                match fs::read(&tmp_spv).map_err(|e| e.to_string()).and_then(
                                    |raw| {
                                        inject_per_primitive_ext(&raw, job.per_primitive_locations)
                                    },
                                ) {
                                    Ok(patched) => {
                                        if let Err(err) = fs::write(&tmp_spv, patched) {
                                            errors.lock().unwrap().push(format!(
                                                "failed to write patched {}: {err}",
                                                job.out_name
                                            ));
                                            continue;
                                        }
                                    }
                                    Err(err) => {
                                        let _ = fs::remove_file(&tmp_spv);
                                        errors.lock().unwrap().push(format!(
                                            "failed to patch PerPrimitiveEXT for {}: {err}",
                                            job.out_name
                                        ));
                                        continue;
                                    }
                                }
                            }
                            if let Err(err) = fs::rename(&tmp_spv, &spv_path) {
                                errors
                                    .lock()
                                    .unwrap()
                                    .push(format!("failed to finalize {}: {err}", job.out_name));
                                continue;
                            }
                            if let Some(hash) = digest_shader_job(compiler_id, job, &deps, files) {
                                let mut meta = hash;
                                for d in &deps {
                                    meta.push('\n');
                                    meta.push_str(d);
                                }
                                let _ = fs::write(&meta_path, meta);
                            }
                        }
                        Ok(out) => {
                            let _ = fs::remove_file(&tmp_spv);
                            let _ = fs::remove_file(&dep_path);
                            errors.lock().unwrap().push(format!(
                                "Slang compilation failed for {}:\n{}{}",
                                job.out_name,
                                String::from_utf8_lossy(&out.stdout),
                                String::from_utf8_lossy(&out.stderr)
                            ));
                        }
                        Err(err) => {
                            errors.lock().unwrap().push(format!(
                                "failed to invoke slangc for {}: {err}",
                                job.out_name
                            ));
                        }
                    }
                }
            });
        }
    });
    let errs = errors.into_inner().unwrap();
    assert!(errs.is_empty(), "{}", errs.join("\n"));
}

fn build_ngx() {
    println!("cargo:rustc-check-cfg=cfg(render_lab_ngx)");
    println!("cargo:rerun-if-env-changed=RENDER_LAB_NGX_SDK");
    let Some(sdk) = env::var_os("RENDER_LAB_NGX_SDK").map(PathBuf::from) else {
        return;
    };
    assert_eq!(
        env::var("TARGET").as_deref(),
        Ok("x86_64-pc-windows-msvc"),
        "the NGX SDK bridge is built for x64 MSVC"
    );
    println!("cargo:rerun-if-env-changed=RENDER_LAB_VULKAN_INCLUDE");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    let vulkan_headers = env::var_os("RENDER_LAB_VULKAN_INCLUDE")
        .map(PathBuf::from)
        .or_else(|| env::var_os("VULKAN_SDK").map(|p| PathBuf::from(p).join("Include")))
        .expect("set VULKAN_SDK or RENDER_LAB_VULKAN_INCLUDE for the NGX bridge");
    let include = sdk.join("include");
    let libraries = sdk.join("lib/Windows_x86_64/x64");
    let bridge = "src/rhi/ngx_bridge.cpp";
    println!("cargo:rerun-if-changed={bridge}");
    println!("cargo:rerun-if-changed={}", include.display());
    println!(
        "cargo:rerun-if-changed={}",
        libraries.join("nvsdk_ngx_d.lib").display()
    );
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(include)
        .include(vulkan_headers)
        .file(bridge)
        .compile("render_lab_ngx");
    println!("cargo:rustc-link-search=native={}", libraries.display());
    println!("cargo:rustc-link-lib=static=nvsdk_ngx_d");
    println!("cargo:rustc-link-lib=advapi32");
    println!("cargo:rustc-link-lib=user32");
    println!("cargo:rustc-cfg=render_lab_ngx");
}

fn build_storage() {
    println!("cargo:rustc-check-cfg=cfg(lab_directstorage)");
    println!("cargo:rerun-if-env-changed=RENDER_LAB_DSTORAGE_SDK");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-changed=src/rhi/storage_bridge.cpp");
    let Some(root) = env::var_os("RENDER_LAB_DSTORAGE_SDK").map(PathBuf::from) else {
        return;
    };
    assert!(
        env::var("TARGET").is_ok_and(|s| s == "x86_64-pc-windows-msvc"),
        "DirectStorage bridge requires x64 MSVC"
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let profile = out.ancestors().nth(3).unwrap();
    for dir in [
        profile.to_owned(),
        profile.join("deps"),
        profile.join("examples"),
    ] {
        std::fs::create_dir_all(&dir).expect("create DirectStorage runtime directory");
        for name in ["dstorage.dll", "dstoragecore.dll"] {
            let source = root.join("bin/x64").join(name);
            println!("cargo:rerun-if-changed={}", source.display());
            // Windows locks a loaded DLL. Concurrent runs can safely share an identical SDK.
            let destination = dir.join(name);
            let bytes = std::fs::read(source).expect("read DirectStorage runtime");
            if std::fs::read(&destination).ok().as_deref() != Some(bytes.as_slice()) {
                std::fs::write(destination, bytes)
                    .expect("stage DirectStorage runtime beside executable");
            }
        }
    }
    let vk = PathBuf::from(env::var_os("VULKAN_SDK").expect("Vulkan SDK required"));
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file("src/rhi/storage_bridge.cpp")
        .include(root.join("include"))
        .include(vk.join("Include"))
        .compile("lab_storage");
    println!(
        "cargo:rustc-link-search=native={}",
        vk.join("Lib").display()
    );
    for lib in ["d3d12", "dxgi", "vulkan-1"] {
        println!("cargo:rustc-link-lib={lib}");
    }
    println!("cargo:rustc-cfg=lab_directstorage");
}
