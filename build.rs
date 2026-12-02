use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};
fn main() {
    export_builtin_presets();
    build_storage();
    build_ngx();
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
        println!("cargo:rerun-if-changed=windows.manifest");
        println!("cargo:rustc-link-arg-bins=/MANIFESTINPUT:windows.manifest");
    }
    println!("cargo:rerun-if-env-changed=GLSLC");
    let mut shader_sources = HashMap::new();
    collect_shader_files(Path::new("shaders"), &mut shader_sources);
    let shaders = [
        "forest_stream_sky.comp",
        "region_grass.mesh",
        "vsm_mark.comp",
        "vsm_allocate.comp",
        "vsm_clear.comp",
        "vsm_probe.comp",
        "vsm_raster.comp",
        "vsm_skin_bounds.comp",
        "vsm_skin_jobs.comp",
        "vsm_raster_skinned.comp",
        "city_vsm_resolve.comp",
        "regional_vsm_resolve.comp",
        "forest_stream_cut.comp",
        "forest_stream_bvh.comp",
        "forest_stream_requests.comp",
        "forest_stream_draws.comp",
        "forest_stream_ranges.comp",
        "forest_stream_depth.comp",
        "forest_stream_feedback.comp",
        "forest_stream.mesh",
        "forest_brick.mesh",
        "forest_brick.frag",
        "forest_stream.frag",
        "forest_stream_resolve.comp",
        "plain.mesh",
        "alpha_mask.frag",
        "raster_color.frag",
        "retained_buffer_probe.comp",
        "blend_bins.comp",
        "blend_resolve.comp",
        "ordinary_cull.comp",
        "ordinary_work.comp",
        "ordinary.mesh",
        "skin.comp",
        "hair_solve.comp",
        "hair_palette.comp",
        "outline_edges.comp",
        "visibility.frag",
        "classify.comp",
        "count_region_visibility.comp",
        "tone_map.comp",
        "taa.comp",
        "allocate.comp",
        "pbr.comp",
        "city.comp",
        "city_feedback.comp",
        "ibl_sky.comp",
        "mixed_material.comp",
        "restir_reproject.comp",
        "gi12_trace.comp",
        "gi12_cache.comp",
        "gi12_probe.comp",
        "gi12_uncached.comp",
        "gi12_resolve.comp",
        "gi12_store.comp",
        "restir_surface.comp",
        "restir_initial.comp",
        "restir_spatial.comp",
        "restir_light.comp",
        "restir_temporal_filter.comp",
        "restir_atrous.comp",
        "restir_commit.comp",
        "mega_clusters.comp",
        "mega_shadow.rgen",
        "mega_shadow.rahit",
        "mega_probe.rgen",
        "mega_budget_probe.rgen",
        "mega_budget_probe.rahit",
        "gi12_mega.rgen",
        "gi12_hit.rmiss",
        "gi12_hit.rchit",
        "mega_probe.rahit",
        "mega_shadow.rmiss",
        "opaque_shadow.rchit",
        "ray_preview.rgen",
        "ray_preview.rmiss",
        "ray_preview.rchit",
        "character.comp",
        "outline_hull.mesh",
        "outline_quad.mesh",
        "outline_image.comp",
        "motion_trajectory.comp",
        "toon.comp",
        "instances.comp",
        "cluster_tables.comp",
        "surface_tail.comp",
        "ordinary_slots.comp",
        "ray_gather.comp",
        "ray_indices.comp",
        "ray_inspect.comp",
        "ray_refit.comp",
        "plant_proxy.comp",
        "bvh.comp",
        "cluster_cull.comp",
        "occlusion.comp",
        "hiz.comp",
        "cluster.mesh",
        "brick.mesh",
        "brick.frag",
        "brick_seed.comp",
        "brick_raster.comp",
        "brick_resolve.comp",
        "brick_compare.comp",
        "brick_clas.comp",
        "shadow_cut_cost.comp",
        "shadow_cut_priority.comp",
        "shadow_cut_admit.comp",
        "plants.comp",
        "surface_motion.comp",
        "motion_view.comp",
        "vegetation_material.comp",
        "vegetation_sky.comp",
        "water_integrate.comp",
        "water_surface.comp",
        "river_surface.comp",
        "river_material.comp",
        "river_reflections.comp",
        "dissolve.frag",
    ];
    let variants: &[(&str, &str, &[&str])] = &[
        (
            "regional_surface_tail.comp",
            "surface_tail.comp",
            &["-DREGIONAL_SLOTS"],
        ),
        (
            "retained_buffer_append.comp",
            "retained_buffer_probe.comp",
            &["-DAPPEND_PROBE"],
        ),
        ("city_gi.comp", "city.comp", &["-DCITY_GI"]),
        (
            "character_gi.comp",
            "character.comp",
            &["-DMATERIAL_INDIRECT"],
        ),
        ("ordinary_placed.comp", "ordinary_slots.comp", &["-DPLACED"]),
        ("vsm_actor_mark.comp", "vsm_mark.comp", &["-DACTOR_DEPTH"]),
        (
            "vsm_raster_region.comp",
            "vsm_raster.comp",
            &["-DVSM_REGIONAL"],
        ),
        (
            "regional_vsm_resolve_hdr.comp",
            "regional_vsm_resolve.comp",
            &["-DHDR"],
        ),
        (
            "vsm_raster_triangles.comp",
            "vsm_raster.comp",
            &["-DVSM_TRIANGLES"],
        ),
        (
            "city_vsm_resolve_hdr.comp",
            "city_vsm_resolve.comp",
            &["-DHDR"],
        ),
        (
            "forest_actor_resolve.comp",
            "forest_stream_resolve.comp",
            &["-DACTOR_DEPTH"],
        ),
        (
            "plant_proxy_indexed.comp",
            "plant_proxy.comp",
            &["-DINDEXED"],
        ),
        (
            "plant_shadow_detail.comp",
            "plant_proxy.comp",
            &["-DINDEXED", "-DDETAIL"],
        ),
        ("gi12_clear.comp", "gi12_cache.comp", &["-DCLEAR_BATCH"]),
        (
            "gi_woodland_soil.comp",
            "vegetation_material.comp",
            &["-DGI_STUDY", "-DGROUND", "-DKARST_SOIL"],
        ),
        (
            "gi_limestone.comp",
            "vegetation_material.comp",
            &["-DGI_STUDY", "-DGROUND", "-DLIMESTONE"],
        ),
        (
            "gi_foliage.comp",
            "vegetation_material.comp",
            &["-DGI_STUDY"],
        ),
        (
            "gi_bark.comp",
            "vegetation_material.comp",
            &["-DGI_STUDY", "-DBARK"],
        ),
        (
            "gi_soil.comp",
            "vegetation_material.comp",
            &["-DGI_STUDY", "-DGROUND"],
        ),
        ("dissolve.mesh", "plain.mesh", &["-DDISSOLVE"]),
        ("alpha_mask.mesh", "plain.mesh", &["-DALPHA_MASK"]),
        ("district.mesh", "plain.mesh", &["-DDISTRICT_HLOD"]),
        (
            "blend_resolve_hdr.comp",
            "blend_resolve.comp",
            &["-DHDR_OUTPUT"],
        ),
        (
            "blend_resolve_motion.comp",
            "blend_resolve.comp",
            &["-DMOTION_OUTPUT"],
        ),
        (
            "blend_resolve_hdr_motion.comp",
            "blend_resolve.comp",
            &["-DHDR_OUTPUT", "-DMOTION_OUTPUT"],
        ),
        ("river_previous.comp", "river_surface.comp", &["-DPREVIOUS"]),
        (
            "river_ground.comp",
            "vegetation_material.comp",
            &["-DRIVER_GROUND", "-DGROUND"],
        ),
        (
            "river_ground_scene.comp",
            "vegetation_material.comp",
            &["-DRIVER_GROUND", "-DGROUND", "-DSCENE_LIGHTING"],
        ),
        ("water_material.comp", "effect_material.comp", &["-DWATER"]),
        ("ore_material.comp", "effect_material.comp", &[]),
        ("stone_material.comp", "effect_material.comp", &["-DSTONE"]),
        (
            "dissolve_material.comp",
            "effect_material.comp",
            &["-DDISSOLVE"],
        ),
        ("skin_previous.comp", "skin.comp", &["-DPOSITION_ONLY"]),
        ("visibility_plant.frag", "visibility.frag", &["-DPLANTS"]),
        (
            "brick_raster_measure.comp",
            "brick_raster.comp",
            &["-DMEASURE"],
        ),
        ("classify_hdr.comp", "classify.comp", &["-DHDR"]),
        ("taa_hdr.comp", "taa.comp", &["-DHDR"]),
        ("taa_debug_hdr.comp", "taa.comp", &["-DHDR", "-DVISUALIZE"]),
        ("taa_store.comp", "taa.comp", &["-DSTORE"]),
        ("taa_store_hdr.comp", "taa.comp", &["-DSTORE", "-DHDR"]),
        ("dlss_input.comp", "dlss.comp", &[]),
        ("dlss_input_hdr.comp", "dlss.comp", &["-DHDR"]),
        ("dlss_output.comp", "dlss.comp", &["-DOUTPUT"]),
        ("scatter.comp", "classify.comp", &["-DSCATTER"]),
        ("pbr_scene.comp", "pbr.comp", &["-DSCENE_LIGHTING"]),
        ("ibl_sky_hdr.comp", "ibl_sky.comp", &["-DHDR"]),
        ("vegetation_sky_hdr.comp", "vegetation_sky.comp", &["-DHDR"]),
        (
            "river_reflections_hdr.comp",
            "river_reflections.comp",
            &["-DHDR"],
        ),
        (
            "restir_reproject_stats.comp",
            "restir_reproject.comp",
            &["-DREPROJECTION_STATS"],
        ),
        (
            "mixed_material_ldr.comp",
            "mixed_material.comp",
            &["-DLDR_OUTPUT"],
        ),
        (
            "mixed_toon_ldr.comp",
            "mixed_material.comp",
            &["-DCEL", "-DLDR_OUTPUT"],
        ),
        ("mixed_toon.comp", "mixed_material.comp", &["-DCEL"]),
        ("texture_grid.comp", "pbr.comp", &["-DNEURAL_BASE_COLOR"]),
        ("gaussian_tile.comp", "pbr.comp", &["-DGAUSSIAN_BASE_COLOR"]),
        (
            "gaussian_scan.comp",
            "pbr.comp",
            &["-DGAUSSIAN_BASE_COLOR", "-DGAUSSIAN_SCAN"],
        ),
        (
            "gaussian_bvh.comp",
            "pbr.comp",
            &["-DGAUSSIAN_BASE_COLOR", "-DGAUSSIAN_BVH"],
        ),
        (
            "gaussian_compact_tile.comp",
            "pbr.comp",
            &["-DGAUSSIAN_BASE_COLOR", "-DGAUSSIAN_COMPACT"],
        ),
        (
            "gaussian_compact_bvh.comp",
            "pbr.comp",
            &[
                "-DGAUSSIAN_BASE_COLOR",
                "-DGAUSSIAN_COMPACT",
                "-DGAUSSIAN_BVH",
            ],
        ),
        (
            "gaussian_probe_tile.comp",
            "gaussian_probe.comp",
            &["-DGAUSSIAN_COMPACT"],
        ),
        ("gaussian_probe_fp32.comp", "gaussian_probe.comp", &[]),
        (
            "gaussian_probe_bvh.comp",
            "gaussian_probe.comp",
            &["-DGAUSSIAN_COMPACT", "-DGAUSSIAN_BVH"],
        ),
        ("toon_scene.comp", "toon.comp", &["-DSCENE_LIGHTING"]),
        ("mega_finalize.comp", "mega_clusters.comp", &["-DFINALIZE"]),
        ("shadow_cut_roots.comp", "brick_clas.comp", &["-DROOT_CUT"]),
        (
            "mega_barycentric.comp",
            "restir_surface.comp",
            &["-DPROBE_BARYCENTRIC"],
        ),
        ("mega_gi.rahit", "mega_shadow.rahit", &["-DGI_SHADOW"]),
        (
            "proxy_shadow.rgen",
            "mega_shadow.rgen",
            &["-DPROXY_SHADOWS"],
        ),
        (
            "inline_shadow.comp",
            "mega_shadow.rgen",
            &[
                "-fshader-stage=compute",
                "-DPROXY_SHADOWS",
                "-DSCENE_RAY_INLINE",
            ],
        ),
        (
            "gi12_inline.comp",
            "gi12_trace.comp",
            &["-DPROXY_SHADOWS", "-DSCENE_RAY_INLINE"],
        ),
        ("gi12_proxy.rgen", "gi12_mega.rgen", &["-DPROXY_SHADOWS"]),
        (
            "gi12_cluster.rchit",
            "gi12_hit.rchit",
            &["-DGI_CLUSTER_HIT"],
        ),
        ("bvh_last.comp", "bvh.comp", &["-DLAST_LEVEL"]),
        ("occlusion_post.comp", "occlusion.comp", &["-DPOST"]),
        (
            "forest_actor_depth.comp",
            "forest_stream_depth.comp",
            &["-DACTOR_DEPTH"],
        ),
        ("hiz_depth.comp", "hiz.comp", &["-DSOURCE_DEPTH"]),
        ("cluster_plant.mesh", "cluster.mesh", &["-DPLANTS"]),
        ("occlusion_bricks.comp", "occlusion.comp", &["-DBRICKS"]),
        (
            "occlusion_bricks_post.comp",
            "occlusion.comp",
            &["-DBRICKS", "-DPOST"],
        ),
        ("plants_previous.comp", "plants.comp", &["-DPREVIOUS"]),
        (
            "vegetation_scene.comp",
            "vegetation_material.comp",
            &["-DSCENE_LIGHTING"],
        ),
        (
            "vegetation_bark.comp",
            "vegetation_material.comp",
            &["-DBARK"],
        ),
        (
            "vegetation_bark_scene.comp",
            "vegetation_material.comp",
            &["-DBARK", "-DSCENE_LIGHTING"],
        ),
        (
            "vegetation_ground.comp",
            "vegetation_material.comp",
            &["-DGROUND"],
        ),
        (
            "vegetation_ground_scene.comp",
            "vegetation_material.comp",
            &["-DGROUND", "-DSCENE_LIGHTING"],
        ),
    ];
    let compiler = env::var_os("GLSLC").unwrap_or_else(|| "glslc".into());
    let compiler_id = Command::new(&compiler)
        .arg("--version")
        .output()
        .map(|out| {
            let mut id = out.stdout;
            id.extend_from_slice(&out.stderr);
            id
        })
        .expect("install Vulkan SDK glslc or set GLSLC");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut jobs = Vec::new();
    for (file, source, defines) in shaders
        .into_iter()
        .map(|name| (name, name, &[][..]))
        .chain(variants.iter().copied())
    {
        // Compile both frame color ABIs for geometry materials that participate in composition.
        let dual_output = matches!(
            source,
            "character.comp"
                | "city.comp"
                | "vegetation_material.comp"
                | "effect_material.comp"
                | "river_material.comp"
        ) || matches!(
            file,
            "pbr.comp" | "pbr_scene.comp" | "toon.comp" | "toon_scene.comp"
        );
        for linear in [false, true]
            .into_iter()
            .take(if dual_output { 2 } else { 1 })
        {
            let suffix = if linear { ".linear.spv" } else { ".spv" };
            jobs.push(ShaderJob {
                out_name: format!("{file}{suffix}"),
                source,
                defines,
                linear,
            });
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
    let streaming = module("streaming.json");
    let movement = module("movement.json");
    let animation = module("animation.json");
    let physics = module("physics.json");
    let forest = &streaming["woodland"];
    let constants = format!(
        "pub const CITADEL_NPCS: usize = {city_npcs};\n\
         pub const CITADEL_SECONDS: f32 = {seconds}f32;\n\
         pub const FOREST_NPCS: usize = {forest_npcs};\n\
         pub const FOREST_PIXEL_ERROR: f32 = {pixels}f32;\n\
         pub const WALKABLE_NORMAL_Y: f32 = {slope}f32;\n\
         pub const DEFAULT_DECAY_RATE: f32 = {decay}f32;\n\
         pub const DEFAULT_HORIZON_SECONDS: f32 = {horizon}f32;\n\
         pub const PLATE_MASS: f32 = {plate_mass}f32;\n",
        slope = movement["walkable_normal_y"]
            .as_f64()
            .expect("movement.walkable_normal_y"),
        decay = animation["inertial_decay_per_s"]
            .as_f64()
            .expect("animation.inertial_decay_per_s"),
        horizon = animation["inertial_horizon_s"]
            .as_f64()
            .expect("animation.inertial_horizon_s"),
        plate_mass = physics["spring"]["mass_kg"]
            .as_f64()
            .expect("physics.spring.mass_kg"),
        city_npcs = city["default_npcs"].as_u64().expect("citadel.default_npcs"),
        seconds = city["tour_seconds"].as_f64().expect("citadel.tour_seconds"),
        forest_npcs = forest["default_npcs"]
            .as_u64()
            .expect("woodland.default_npcs"),
        pixels = forest["pixel_error"]
            .as_f64()
            .expect("woodland.pixel_error"),
    );
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(out.join("builtin_presets.rs"), constants).expect("write built-in preset constants");
}

struct ShaderJob<'a> {
    out_name: String,
    source: &'a str,
    defines: &'a [&'a str],
    linear: bool,
}

fn normalize_shader_path(path: &Path) -> String {
    let text = path.to_string_lossy().replace('\\', "/");
    text.strip_prefix("./").unwrap_or(&text).to_owned()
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
    hasher.update(b"render-lab-spv-v1\0");
    hasher.update((compiler_id.len() as u64).to_le_bytes());
    hasher.update(compiler_id);
    hasher.update([u8::from(job.linear)]);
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
    let body = joined.strip_prefix("spv:").unwrap_or(&joined);
    let mut deps = Vec::new();
    let mut token = String::new();
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek().copied() == Some(' ') {
            token.push(chars.next().unwrap());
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
                        .args(job.linear.then_some("-DHDR_OUTPUT"))
                        .args(job.defines)
                        .args(["--target-env=vulkan1.2", "-O", "-MD", "-MF"])
                        .arg(&dep_path)
                        .args(["-MT", "spv"])
                        .arg(Path::new("shaders").join(job.source))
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
                                "shader compilation failed for {}:\n{}",
                                job.out_name,
                                String::from_utf8_lossy(&out.stderr)
                            ));
                        }
                        Err(err) => {
                            errors.lock().unwrap().push(format!(
                                "failed to invoke glslc for {}: {err}",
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
