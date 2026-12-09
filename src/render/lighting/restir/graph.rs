use super::geometry;
use super::*;
use crate::{
    rdg::{Access, Op, PassPhase},
    render::{
        FrameGraph, ResolveInputs,
        accel::{RayScene, RaySceneRequest},
        lighting::{Samples, SurfaceLighting, light_revision, pass, pixel_buffer},
    },
};
use Access::{ComputeRead as R, ComputeReadWrite as RW, ComputeWrite as W};
use bytemuck::{Pod, Zeroable};
use std::hash::{DefaultHasher, Hash, Hasher};

macro_rules! spirv {
    ($shader:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $shader, ".comp.spv"))
    };
}

const RESTIR_FLAG_HAS_UNBOUNDED: u32 = 1 << 0;
const RESTIR_FLAG_SEPARATE_SUN_SIGMA: u32 = 1 << 1;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Uniform {
    reprojection: [f32; 4],
    options: [u32; 4],
    viewport: [u32; 4],
    controls: [f32; 4],
    canopy_sky: [f32; 4],
    view_projection: [f32; 16],
    world_voxel_origin: [i32; 4],
    rebase_shift: [f32; 4],
    camera_eye: [f32; 4],
    grid_origin_cell: [f32; 4],
    grid_dims: [u32; 4],
    proj_params: [f32; 4],
}

#[cfg(test)]
pub(crate) fn build(s: &Snapshot, technique: &Restir, cfg: Settings) -> Result<FrameGraph> {
    let surfaces = crate::render::Forward::default().posed_surfaces(s, |_| true)?;
    let accel: Arc<dyn crate::render::accel::AccelAlgorithm> =
        Arc::from(crate::render::accel::accel_algorithm(
            cfg.selected_rays(s.ray_caps, s.scene.setting(VEGETATION_SETTING))?,
        ));
    let modules = crate::render::pipeline::PipelineModules::default()
        .with_accel(accel.clone())
        .with_direct_lighting(Arc::new(RestirDirectAlgorithm::new(cfg)))
        .with_denoiser(Arc::from(denoise::algorithm(cfg.denoise)))
        .with_global_illumination(Arc::from(diffuse_gi::algorithm(cfg.gi)));
    let layer = vec![technique.surfaces_stage_with(
        s,
        &surfaces,
        cfg,
        accel,
        cfg.indirect(),
        cfg.uses_history(),
    )?];
    crate::render::pipeline::build_lit_surfaces_with_pipeline(
        s,
        &modules,
        surfaces,
        layer,
        modules.uses_shadow_rays(s),
        |_, _, _, _| Ok(()),
    )
}

#[derive(Default)]
pub(crate) struct ShadowCache {
    rigid: geometry::Cache,
    visual: geometry::Cache,
}

#[derive(Default)]
pub(super) struct RigidInputs {
    occlusion: Option<Arc<geometry::Packed>>,
    visual: Option<Arc<geometry::Packed>>,
}

impl ShadowCache {
    pub(super) fn get(
        &self,
        scene: &crate::render::RenderScene,
        surfaces: &[crate::render::PosedSurface<'_>],
        indirect: bool,
    ) -> Result<RigidInputs> {
        let rigid = geometry::shadow_casters(surfaces)
            .filter(|s| s.instance.palette.is_none())
            .collect::<Vec<_>>();
        let custom = rigid.iter().any(|s| {
            scene
                .products_for(s.instance)
                .is_some_and(|a| a.occlusion_override().is_some())
        });
        if !custom {
            self.rigid.clear();
            // Keep one set of rigid triangle bytes when GI is toggled on and off.
            let scene = self
                .visual
                .get(scene, &rigid, geometry::Packing::SoftwareLighting)?;
            return Ok(RigidInputs {
                occlusion: Some(scene.clone()),
                visual: indirect.then_some(scene),
            });
        }
        let occlusion = self.rigid.get(scene, &rigid, geometry::Packing::Shadow)?;
        let visual = if indirect {
            Some(
                self.visual
                    .get(scene, &rigid, geometry::Packing::SoftwareLighting)?,
            )
        } else {
            self.visual.clear();
            None
        };
        Ok(RigidInputs {
            occlusion: Some(occlusion),
            visual,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn receivers(
    g: &mut FrameGraph,
    s: &Snapshot,
    technique: &Restir,
    cfg: Settings,
    accel: Arc<dyn crate::render::accel::AccelAlgorithm>,
    indirect: bool,
    uses_history: bool,
    ResolveInputs {
        ids,
        objects,
        addresses,
        camera,
        depth,
        motion,
    }: ResolveInputs,
    rigid: RigidInputs,
) -> Result<SurfaceLighting> {
    let [w, h] = s.extent;
    let backend = accel.resolve_traversal(s)?;
    let authored = cfg.scene_lights(s);
    let amount = if authored {
        u32::try_from(s.scene.lights().len())?
    } else {
        cfg.lights.min(technique.lights.count())
    };
    ensure!(
        amount <= LIGHT_MAX,
        "ReSTIR supports up to {LIGHT_MAX} active light instances"
    );
    let normalization = if authored || amount == 0 {
        1.
    } else {
        1. / amount as f32
    };
    let motion = motion.filter(|_| uses_history);
    let jitter = s.temporal.as_ref().map_or([0.; 2], |f| f.jitter_delta);
    let packed =
        |p: Option<Arc<geometry::Packed>>| p.map(|p| [p.acceleration.clone(), p.triangles.clone()]);
    let separate = g
        .ray_surfaces()
        .iter()
        .any(|surface| surface.shadow_proxy.is_some());
    let combined_hardware = separate && indirect && backend != Traversal::Software;
    let scene = accel.build_ray_scene_for(
        g,
        s,
        &RaySceneRequest {
            hit_attributes: !separate && indirect,
            occlusion_only: separate,
            combined_masked: combined_hardware,
            rigid_bvh: packed(rigid.occlusion),
        },
    )?;
    // Split authored infinite directional lights (dominant sun + optional zenith sky fill) out of
    // ReSTIR DI into deterministic evaluation so local lights receive 100% of the Alias Table mass
    // and never suffer extreme flux-ratio weight explosions against dim directional fills.
    let dir_split = if authored && matches!(cfg.sampling, Sampling::Ris | Sampling::Restir) {
        math::directional_split(s.scene.lights.bytes(), amount)
    } else {
        math::DirectionalSplit::default()
    };
    let primary_sun_i32 = dir_split.primary.map_or(-1i32, |idx| idx as i32);
    let secondary_dir_bits = dir_split.secondary.map_or(0u32, |idx| idx + 1);
    let has_sun_shadow_mask = g
        .blackboard
        .get::<crate::render::pipeline::ShadowMaskSlot>()
        .is_some();
    let mut canopy_sky = if authored {
        s.scene.lights.diffuse_sky
    } else {
        [0.; 4]
    };
    canopy_sky[3] = if has_sun_shadow_mask { 1.0 } else { 0.0 };
    let (lights, tables) = if authored {
        let tables = technique.alias_tables(
            true,
            s.scene.lights.signature,
            s.scene.lights.bytes(),
            amount,
            dir_split,
        );
        (s.scene.lights.bind(g), tables)
    } else {
        let tables = technique.alias_tables(
            false,
            technique.generation,
            technique.lights.bytes(),
            amount,
            math::DirectionalSplit::default(),
        );
        (technique.lights.bind(g), tables)
    };
    let grid_enabled =
        tables.cell_size > 0.0 && matches!(cfg.sampling, Sampling::Ris | Sampling::Restir);
    let cell_size = if grid_enabled { tables.cell_size } else { 0.0 };
    let eye = s.camera.eye();
    let grid_origin_cell = if grid_enabled {
        let dims = math::LIGHT_GRID_DIMS;
        let half = glam::Vec3::new(
            dims[0] as f32 * 0.5,
            dims[1] as f32 * 0.5,
            dims[2] as f32 * 0.5,
        );
        let snapped = (eye / cell_size).floor() * cell_size - half * cell_size;
        [snapped.x, snapped.y, snapped.z, cell_size]
    } else {
        [0.0; 4]
    };
    let mut restir_flags = 0u32;
    if grid_enabled && tables.has_unbounded {
        restir_flags |= RESTIR_FLAG_HAS_UNBOUNDED;
    }
    let separate_sun_sigma = dir_split.primary.is_some()
        && cfg.denoise == Denoise::Relax
        && matches!(cfg.sampling, Sampling::Ris | Sampling::Restir);
    if separate_sun_sigma {
        restir_flags |= RESTIR_FLAG_SEPARATE_SUN_SIGMA;
    }
    let cam_forward = s.camera.forward();
    let view_mat = glam::Mat4::look_at_rh(eye, s.camera.target, glam::Vec3::Y);
    let unjittered_proj = s.camera.view_projection(s.output_extent()) * view_mat.inverse();
    let focal_y = unjittered_proj.y_axis.y.abs().max(1e-3);
    let inv_focal_px = 2.0 / (h.max(1) as f32 * focal_y);

    let config = Uniform {
        reprojection: [
            jitter[0],
            jitter[1],
            1.2,
            f32::from_bits(secondary_dir_bits),
        ],
        options: [
            cfg.sampling as u32,
            amount,
            cfg.candidates,
            cfg.reference_samples,
        ],
        viewport: [
            w,
            h,
            match &scene {
                RayScene::Software { deformed, .. } => deformed.count,
                RayScene::Hardware(_) => 0,
            },
            u32::from(motion.is_some()),
        ],
        controls: [
            cfg.ev.exp2(),
            cfg.denoise as u32 as f32,
            normalization,
            cfg.gi as u32 as f32,
        ],
        canopy_sky,
        view_projection: s.view_projection().to_cols_array(),
        world_voxel_origin: [
            (s.region_origin[0].rem_euclid(1 << 20) as i32) * 200,
            0,
            (s.region_origin[1].rem_euclid(1 << 20) as i32) * 200,
            primary_sun_i32,
        ],
        rebase_shift: technique.region_rebase_shift(s.view_id, s.region_origin),
        camera_eye: eye.extend(1.0).to_array(),
        grid_origin_cell,
        grid_dims: [
            math::LIGHT_GRID_DIMS[0],
            math::LIGHT_GRID_DIMS[1],
            math::LIGHT_GRID_DIMS[2],
            restir_flags,
        ],
        proj_params: [inv_focal_px, cam_forward.x, cam_forward.y, cam_forward.z],
    };
    let config = g.input("ReSTIR controls", bytemuck::bytes_of(&config).to_vec());
    let alias_table = g.resident_input("ReSTIR power alias table", tables.global);
    let unbounded_alias_table =
        g.resident_input("ReSTIR unbounded power alias table", tables.unbounded);
    let current = pixel_buffer(g, "World normal, position and instance ID", 32);
    let surface_hits = pixel_buffer(g, "Visible surface UV and GI material", 16);
    let materials = pixel_buffer(g, "Visible surface PBR materials", 16);
    pass(
        g,
        PassPhase::Lighting,
        "Reconstruct visible surfaces",
        spirv!("restir_surface"),
        vec![
            (ids, Access::ComputeSample),
            (objects, R),
            (current, W),
            (addresses, R),
            (camera, R),
            (surface_hits, W),
            (
                g.material
                    .material_atlas
                    .context("missing material texels")?,
                R,
            ),
            (materials, W),
        ],
        vec![],
    );
    let mut key = DefaultHasher::new();
    (
        (
            technique.generation,
            s.scene.geometry_revision,
            light_revision(&s.scene, "restir"),
        ),
        motion.and(s.temporal.as_ref()).map(|f| f.generation_key()),
        cfg.sampling as u32,
        g.accel.cluster_shadow.is_some(),
        backend,
        authored,
        amount,
        dir_split,
        s.scene
            .setting(VEGETATION_SETTING)
            .and_then(|v| v.get("coarse_shadows"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false),
        cfg.reference_samples,
    )
        .hash(&mut key);
    let frame_clock = technique.next_clock(s.view_id);
    let clock = g.input(
        "Lighting frame clock",
        bytemuck::bytes_of(&[frame_clock, 0u32, 0, 0]).to_vec(),
    );
    let direct_history_key = key.finish();
    // std430 PreviousHistory occupies 96 bytes (6 x uint4). Stateless sampling only needs the seed counter.
    let history = g.history_buffer(
        "Previous reservoirs and radiance moments",
        direct_history_key,
        16 + if motion.is_some() {
            w as usize * h as usize * 96
        } else {
            0
        },
    );
    let indices = if let Some(samples) = motion {
        let indices = pixel_buffer(g, "Validated previous pixel indices", 4);
        let mut bindings = vec![
            (current, R),
            (config, R),
            (history, R),
            (samples, R),
            (indices, W),
        ];
        let stats = cfg
            .history_stats
            .then(|| g.input("Reprojection counters", vec![0; 16]));
        if let Some(stats) = stats {
            bindings.push((stats, RW));
        }
        pass(
            g,
            PassPhase::Motion,
            "Validate ReSTIR surface correspondence",
            if stats.is_some() {
                spirv!("restir_reproject_stats")
            } else {
                spirv!("restir_reproject")
            },
            bindings,
            vec![],
        );
        if let Some(stats) = stats {
            g.pass(
                "Inspect ReSTIR reprojection",
                Op::Counters {
                    buffer: stats,
                    first: 0,
                    labels: vec![
                        "ReSTIR surface pixels",
                        "ReSTIR history accepted",
                        "ReSTIR moving pixels",
                        "ReSTIR moving history accepted",
                    ],
                },
            );
        }
        indices
    } else {
        camera
    }; // Unread binding when viewport.w is zero.
    let mut gi_key = DefaultHasher::new();
    (
        technique.generation,
        s.scene.geometry_revision,
        light_revision(&s.scene, "restir"),
        motion.and(s.temporal.as_ref()).map(|f| f.generation_key()),
        cfg.gi_revision,
        backend,
        g.accel.cluster_shadow.is_some(),
        authored,
        amount,
    )
        .hash(&mut gi_key);
    let material_hits = (indirect && separate && !combined_hardware)
        .then(|| {
            accel.build_material_hits_for(
                g,
                s,
                &scene,
                &RaySceneRequest {
                    hit_attributes: true,
                    occlusion_only: false,
                    combined_masked: false,
                    rigid_bvh: packed(rigid.visual),
                },
            )
        })
        .transpose()?;
    Ok(SurfaceLighting {
        current,
        surface_hits,
        materials,
        config,
        lights,
        alias_table,
        unbounded_alias_table,
        light_grid_cell_size: cell_size,
        light_count: amount,
        separate_sun_sigma,
        clock,
        frame_clock,
        view_id: s.view_id,
        history,
        indices,
        motion: motion.unwrap_or(camera),
        depth,
        raster: [objects, addresses, camera],
        occluders: scene,
        material_hits,
        direct_history_key,
        history_key: gi_key.finish(),
    })
}

pub(super) fn sample_direct(
    g: &mut FrameGraph,
    lighting: &SurfaceLighting,
    cfg: Settings,
) -> Samples {
    let [w, h] = g.extent;
    let SurfaceLighting {
        current,
        materials,
        lights,
        alias_table,
        unbounded_alias_table,
        light_grid_cell_size,
        light_count,
        config,
        history,
        indices,
        ..
    } = *lighting;
    // Pass 0 + Pass 1: GPU 3D Local Light Grid (when bounded local lights exist) + Initial RIS (M = 1, 0 rays).
    let initial_candidates = if matches!(cfg.sampling, Sampling::Ris | Sampling::Restir) {
        let (grid_counts, grid_lists) = if light_grid_cell_size > 0.0 && light_count > 0 {
            let counts = g.local_buffer("ReSTIR 3D light grid counts", math::LIGHT_GRID_CELLS * 4);
            let lists = g.local_buffer(
                "ReSTIR 3D light grid lists",
                math::LIGHT_GRID_CELLS * math::LIGHT_GRID_MAX_PER_CELL as usize * 4,
            );
            g.pass_in(
                PassPhase::Lighting,
                "ReSTIR: clear 3D local light grid",
                Op::Compute {
                    program: crate::rdg::Dispatch {
                        shader: Shader::Compute(spirv!("restir_light_grid_clear")),
                        bindings: vec![(config, R), (lights, R), (counts, W)],
                        push: vec![],
                    },
                    groups: [(math::LIGHT_GRID_CELLS as u32).div_ceil(64), 1, 1],
                },
            );
            g.pass_in(
                PassPhase::Lighting,
                "ReSTIR: build 3D local light grid",
                Op::Compute {
                    program: crate::rdg::Dispatch {
                        shader: Shader::Compute(spirv!("restir_light_grid_build")),
                        bindings: vec![(config, R), (lights, R), (counts, RW), (lists, W)],
                        push: vec![],
                    },
                    groups: [light_count.div_ceil(64), 1, 1],
                },
            );
            (counts, lists)
        } else {
            (
                g.input("Empty 3D light grid counts", vec![0u8; 4]),
                g.input("Empty 3D light grid lists", vec![0u8; 4]),
            )
        };
        let candidates = pixel_buffer(g, "Initial RIS candidate reservoirs", 32);
        let name = if cfg.sampling == Sampling::Restir {
            "ReSTIR: initial candidate sampling"
        } else {
            "RIS: initial resampling"
        };
        pass(
            g,
            PassPhase::Lighting,
            name,
            spirv!("restir_initial"),
            vec![
                (current, R),
                (lights, R),
                (config, R),
                (history, R),
                (candidates, W),
                (alias_table, R),
                (materials, R),
                (grid_counts, R),
                (grid_lists, R),
                (unbounded_alias_table, R),
            ],
            vec![],
        );
        candidates
    } else {
        g.input("Empty reservoir", vec![0; 32])
    };
    // Pass 2 + Pass 3 + Pass 4 (Canonical NVIDIA RTXDI 2-Ray ReSTIR DI):
    //   Pass 2 (Ray #1): Initial visibility discard at M = 1 before temporal/spatial reuse.
    //   Pass 3 (0 rays): Temporal resampling against previous pre-spatial R_temp + Boiling Filter.
    //   Pass 4 (0 rays): Adaptive Pairwise MIS spatial resampling (output used ONLY for shading).
    let (temporal, selected) = if cfg.sampling == Sampling::Restir {
        let initial_vis = pixel_buffer(g, "Visibility-verified initial reservoirs", 32);
        match &lighting.occluders {
            RayScene::Hardware(n) => {
                let read = Access::RayRead;
                if n.inline_queries {
                    let op = n.inline(
                        [w.div_ceil(8), h.div_ceil(8), 1],
                        spirv!("inline_initial_vis"),
                        vec![
                            (current, R),
                            (lights, R),
                            (config, R),
                            (history, R),
                            (initial_candidates, R),
                            (initial_vis, W),
                            (materials, R),
                        ],
                    );
                    g.pass_in(
                        PassPhase::Lighting,
                        "ReSTIR: trace inline initial visibility rays",
                        op,
                    );
                } else {
                    super::ray_scene::initial_visibility(
                        n,
                        g,
                        vec![
                            (current, read),
                            (lights, read),
                            (config, read),
                            (history, read),
                            (initial_candidates, read),
                            (initial_vis, Access::RayWrite),
                            (materials, read),
                        ],
                    );
                }
            }
            RayScene::Software {
                nodes,
                triangles,
                deformed: dynamic,
            } => {
                pass(
                    g,
                    PassPhase::Lighting,
                    "ReSTIR: trace initial visibility rays",
                    spirv!("restir_initial_vis"),
                    vec![
                        (current, R),
                        (lights, R),
                        (config, R),
                        (history, R),
                        (initial_candidates, R),
                        (*nodes, R),
                        (*triangles, R),
                        (initial_vis, W),
                        (dynamic.nodes, R),
                        (dynamic.triangles, R),
                        (materials, R),
                    ],
                    vec![],
                );
            }
        }
        let temporal = pixel_buffer(g, "Temporally resampled reservoirs", 32);
        pass(
            g,
            PassPhase::Lighting,
            "ReSTIR: temporal resampling and boiling filter",
            spirv!("restir_temporal"),
            vec![
                (current, R),
                (lights, R),
                (config, R),
                (history, R),
                (initial_vis, R),
                (indices, R),
                (materials, R),
                (temporal, W),
            ],
            vec![],
        );
        let spatial = pixel_buffer(g, "Spatially resampled reservoirs", 32);
        pass(
            g,
            PassPhase::Lighting,
            "ReSTIR: spatial resampling",
            spirv!("restir_spatial"),
            vec![
                (current, R),
                (lights, R),
                (config, R),
                (history, R),
                (temporal, R),
                (spatial, W),
                (materials, R),
            ],
            vec![],
        );
        (temporal, spatial)
    } else {
        (initial_candidates, initial_candidates)
    };
    let raw = pixel_buffer(g, "Raw diffuse direct light", 32);
    let raw_sun_shadow = if lighting.separate_sun_sigma {
        pixel_buffer(g, "Raw SIGMA primary sun visibility and hit distance", 8)
    } else {
        g.local_buffer("Inactive SIGMA sun shadow buffer", 8)
    };
    let sun_mask = g
        .blackboard
        .get::<crate::render::pipeline::ShadowMaskSlot>()
        .copied()
        .unwrap_or_else(|| {
            g.input(
                "Empty directional shadow mask",
                1.0_f32.to_ne_bytes().to_vec(),
            )
        });
    let visibility = if cfg.sampling == Sampling::Reference {
        "Stratified direct-light reference"
    } else {
        "Trace one shadow ray per sampled pixel"
    };
    match &lighting.occluders {
        RayScene::Hardware(n) => {
            let read = Access::RayRead;
            if n.inline_queries {
                let op = n.inline(
                    [w.div_ceil(8), h.div_ceil(8), 1],
                    spirv!("inline_shadow"),
                    vec![
                        (current, R),
                        (lights, R),
                        (config, R),
                        (history, R),
                        (selected, R),
                        (raw, W),
                        (materials, R),
                        (sun_mask, R),
                        (raw_sun_shadow, W),
                    ],
                );
                g.pass_in(PassPhase::Lighting, "Trace inline proxy shadow rays", op);
            } else {
                super::ray_scene::shadows(
                    n,
                    g,
                    vec![
                        (current, read),
                        (lights, read),
                        (config, read),
                        (history, read),
                        (selected, read),
                        (raw, Access::RayWrite),
                        (materials, read),
                    ],
                    sun_mask,
                    raw_sun_shadow,
                );
            }
        }
        RayScene::Software {
            nodes,
            triangles,
            deformed: dynamic,
        } => {
            pass(
                g,
                PassPhase::Lighting,
                visibility,
                spirv!("restir_light"),
                vec![
                    (current, R),
                    (lights, R),
                    (config, R),
                    (history, R),
                    (selected, R),
                    (*nodes, R),
                    (*triangles, R),
                    (raw, W),
                    (dynamic.nodes, R),
                    (dynamic.triangles, R),
                    (materials, R),
                    (sun_mask, R),
                    (raw_sun_shadow, W),
                ],
                vec![],
            );
        }
    }
    // Commit pre-spatial temporal reservoirs (`temporal`) to history — never spatial output!
    Samples {
        raw,
        initial: temporal,
        sun_shadow: lighting.separate_sun_sigma.then_some(raw_sun_shadow),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires Vulkan descriptor heap"]
    fn backlit_leaf_transmits_both_point_sun_and_solar_disk() -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut gpu = crate::rhi::Backend::open()?;
        for disk_radius in [0.0f32, 0.02] {
            // Read the first two 32-byte Radiance records through a 16-pixel readback.
            let mut g = FrameGraph::new([16, 1]);
            let mut receivers = [0u32; 16 * 8];
            for (i, sky) in [1f32, -2.].into_iter().enumerate() {
                receivers[i * 8 + 6] = sky.to_bits(); // oct (0,0) faces +Z
                receivers[i * 8 + 7] = (i + 1) as u32;
            }
            let surface = g.input(
                "Two backlit receivers",
                bytemuck::cast_slice(&receivers).to_vec(),
            );
            let lamp = [
                f32::from_bits(1),
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                -1.,
                disk_radius,
                1.,
                1.,
                1.,
                0.,
            ];
            let lights = g.input(
                "Sun behind both surfaces",
                bytemuck::cast_slice(&lamp).to_vec(),
            );
            let config = g.input(
                "Reference lighting",
                bytemuck::bytes_of(&Uniform {
                    options: [Sampling::Reference as u32, 1, 1, 1],
                    viewport: [16, 1, 0, 0],
                    controls: [1., 0., 1., 0.],
                    camera_eye: [0., 0., 5., 1.],
                    ..Uniform::zeroed()
                })
                .to_vec(),
            );
            let clock = g.input("Light sampling clock", vec![0; 16]);
            let selected = g.input("Inactive reservoirs", vec![0; 16 * 32]);
            let one_h = half::f16::from_f32(1.0).to_bits() as u32;
            let rough_h = half::f16::from_f32(0.8).to_bits() as u32;
            let mut mats = vec![0u32; 16 * 4];
            for i in 0..2 {
                mats[i * 4] = one_h | (one_h << 16);
                mats[i * 4 + 1] = one_h | (rough_h << 16);
                mats[i * 4 + 2] = 0;
                mats[i * 4 + 3] = u32::from(i == 1); // pixel 1 is foliage leaf
            }
            let materials = g.input("Test materials", bytemuck::cast_slice(&mats).to_vec());
            let triangles = g.input("Rigid triangles", vec![0; 128]);
            let dynamic_triangles = g.input("Deformed triangles", vec![0; 128]);
            let empty_bounds = [1f32, 0., 0., f32::from_bits(1), -1., 0., 0., 0.];
            let nodes = g.input(
                "Empty BVH root",
                bytemuck::cast_slice(&empty_bounds).to_vec(),
            );
            let dynamic_nodes = g.input(
                "Empty deformed root",
                bytemuck::cast_slice(&empty_bounds).to_vec(),
            );
            let raw = pixel_buffer(&mut g, "Direct radiance", 32);
            let sun_mask = g.input(
                "Empty directional shadow mask",
                1.0_f32.to_ne_bytes().to_vec(),
            );
            let raw_sun_shadow = g.local_buffer("Inactive sun shadow", 8);
            pass(
                &mut g,
                PassPhase::Lighting,
                "Trace backlight",
                spirv!("restir_light"),
                vec![
                    (surface, R),
                    (lights, R),
                    (config, R),
                    (clock, R),
                    (selected, R),
                    (nodes, R),
                    (triangles, R),
                    (raw, W),
                    (dynamic_nodes, R),
                    (dynamic_triangles, R),
                    (materials, R),
                    (sun_mask, R),
                    (raw_sun_shadow, W),
                ],
                vec![],
            );
            g.set_output(raw);
            let frame = gpu.execute(g.compile()?, &pool)?;
            let component =
                |i: usize| f32::from_ne_bytes(frame.pixels[4 * i..4 * i + 4].try_into().unwrap());
            assert_eq!([component(0), component(1), component(2)], [0.; 3]);
            assert!(
                component(9) > 0.48 && component(9) > component(8) && component(8) > component(10)
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan descriptor heap"]
    fn sun_shadow_mask_occludes_split_sun_without_darkening_local_or_sky_light() -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut gpu = crate::rhi::Backend::open()?;
        let mut g = FrameGraph::new([16, 1]);
        // Two upward-facing ground pixels (+Z oct=(0,0)), identical except pixel 1 is VSM-occluded.
        let mut receivers = [0u32; 16 * 8];
        for i in 0..2 {
            receivers[i * 8 + 6] = 1.0_f32.to_bits();
            receivers[i * 8 + 7] = (i + 1) as u32;
        }
        let surface = g.input(
            "Ground receivers",
            bytemuck::cast_slice(&receivers).to_vec(),
        );
        // Light 0: dominant directional sun facing +Z (radiance = [10, 10, 10], sky_fraction = 0).
        // Light 1: local point light at (0, 0, 2) (radiance = [4, 0, 0], range = 10).
        let lamp: [f32; 36] = [
            f32::from_bits(2),
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            1.,
            0.,
            10.,
            10.,
            10.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            2.,
            1.,
            0.,
            0.,
            0.,
            10.,
            4.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
        ];
        let lights = g.input(
            "Sun + local point light",
            bytemuck::cast_slice(&lamp).to_vec(),
        );
        let config = g.input(
            "Split sun with VSM mask",
            bytemuck::bytes_of(&Uniform {
                options: [Sampling::Restir as u32, 2, 1, 1],
                viewport: [16, 1, 0, 0],
                controls: [1., 0., 1., 0.],
                // Sky fill = [0, 0, 0.5]; w = 1.0 activates sunShadowMask[] lookup.
                canopy_sky: [0., 0., 0.5, 1.0],
                // world_voxel_origin[3] = 0 splits light 0 as primary directional sun.
                world_voxel_origin: [0, 0, 0, 0],
                camera_eye: [0., 0., 5., 1.],
                ..Uniform::zeroed()
            })
            .to_vec(),
        );
        let clock = g.input("Light sampling clock", vec![0; 16]);
        // Both pixels have a valid reservoir selecting local light 1 with weightSum = 1.0.
        let mut reservoirs = vec![0u32; 16 * 8];
        for i in 0..2 {
            // lightData = RTXDI_LIGHT_VALID_BIT | lightIdx; weightSum = 1.0; targetPdf = 1.0; M = 1.0.
            reservoirs[i * 8] = 0x8000_0000 | 1;
            reservoirs[i * 8 + 2] = 1.0_f32.to_bits();
            reservoirs[i * 8 + 3] = 1.0_f32.to_bits();
            reservoirs[i * 8 + 4] = 1.0_f32.to_bits();
        }
        let selected = g.input(
            "Local reservoirs",
            bytemuck::cast_slice(&reservoirs).to_vec(),
        );
        let one_h = half::f16::from_f32(1.0).to_bits() as u32;
        let rough_h = half::f16::from_f32(0.8).to_bits() as u32;
        let mut mats = vec![0u32; 16 * 4];
        for i in 0..2 {
            mats[i * 4] = one_h | (one_h << 16);
            mats[i * 4 + 1] = one_h | (rough_h << 16);
        }
        let materials = g.input("Test materials", bytemuck::cast_slice(&mats).to_vec());
        let triangles = g.input("Rigid triangles", vec![0; 128]);
        let dynamic_triangles = g.input("Deformed triangles", vec![0; 128]);
        let empty_bounds = [1f32, 0., 0., f32::from_bits(1), -1., 0., 0., 0.];
        let nodes = g.input(
            "Empty BVH root",
            bytemuck::cast_slice(&empty_bounds).to_vec(),
        );
        let dynamic_nodes = g.input(
            "Empty deformed root",
            bytemuck::cast_slice(&empty_bounds).to_vec(),
        );
        let mut mask_vals = [1.0_f32; 16];
        mask_vals[1] = 0.0; // pixel 1 is occluded by VSM caster
        let sun_mask = g.input("Sun shadow mask", bytemuck::cast_slice(&mask_vals).to_vec());
        let raw = pixel_buffer(&mut g, "Direct radiance", 32);
        let raw_sun_shadow = g.local_buffer("Inactive sun shadow", 8);
        pass(
            &mut g,
            PassPhase::Lighting,
            "Trace split sun + VSM mask",
            spirv!("restir_light"),
            vec![
                (surface, R),
                (lights, R),
                (config, R),
                (clock, R),
                (selected, R),
                (nodes, R),
                (triangles, R),
                (raw, W),
                (dynamic_nodes, R),
                (dynamic_triangles, R),
                (materials, R),
                (sun_mask, R),
                (raw_sun_shadow, W),
            ],
            vec![],
        );
        g.set_output(raw);
        let frame = gpu.execute(g.compile()?, &pool)?;
        let comp = |px: usize, c: usize| {
            let idx = (px * 8 + c) * 4;
            f32::from_ne_bytes(frame.pixels[idx..idx + 4].try_into().unwrap())
        };
        let lit = [comp(0, 0), comp(0, 1), comp(0, 2)];
        let shadowed = [comp(1, 0), comp(1, 1), comp(1, 2)];
        // Pixel 0 receives sun + local red point + blue sky fill.
        // Pixel 1 loses ONLY sun (green channel drops to ~0), while local red and blue sky remain intact!
        assert!(
            lit[1] > 2.5,
            "unoccluded pixel must receive split sun irradiance, got {lit:?}"
        );
        assert!(
            shadowed[1] < 1e-4,
            "VSM-occluded pixel must zero out split sun irradiance, got {shadowed:?}"
        );
        assert!(
            shadowed[0] > 0.15,
            "VSM occlusion must NOT darken local point light, got {shadowed:?}"
        );
        assert!(
            shadowed[2] > 0.10,
            "VSM occlusion must NOT darken canopy sky fill, got {shadowed:?}"
        );
        assert!(
            (lit[0] - lit[1] - shadowed[0]).abs() < 1e-3,
            "local point contribution must be identical on lit vs VSM-shadowed pixel: lit={lit:?} shadowed={shadowed:?}"
        );
        assert!(
            (lit[2] - lit[1] - shadowed[2]).abs() < 1e-3,
            "sky fill contribution must be identical on lit vs VSM-shadowed pixel: lit={lit:?} shadowed={shadowed:?}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan descriptor heap"]
    fn reprojection_selects_the_previous_pixel_and_rejects_invalid_surfaces() -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut gpu = crate::rhi::Backend::open()?;
        let draw = |gpu: &mut crate::rhi::Backend, warm: bool| -> Result<Vec<u32>> {
            let mut g = FrameGraph::new([8, 1]);
            // Mirror std430 Surface, PreviousHistory (96 B = 24 words) and MotionSample.
            let mut surfaces = vec![0u32; 8 * 8];
            let mut previous = vec![0u32; 4 + 24 * 8];
            let mut samples = Vec::<u32>::new();
            previous[0] = u32::from(warm);
            let tags = [11, 33, 14, 15, 44, 55, 16, 17];
            for (i, &tag) in tags.iter().enumerate() {
                surfaces[i * 8 + 5] = 1f32.to_bits();
                surfaces[i * 8 + 7] = u32::from(i != 7);
                let base = 4 + i * 24;
                previous[base + 1] = (if i == 0 { -1f32 } else { 1f32 }).to_bits();
                previous[base + 3] = tag;
                previous[base + 23] = (if i == 4 { 0.2f32 } else { 0.5f32 }).to_bits();
                let (dx, expected_tag, depth): (f32, u32, f32) = [
                    (0.1, 33, 0.5),
                    (2.4, 44, 0.5),
                    (-2.6, 11, 0.5),
                    (-10., 15, 0.5),
                    (-0.6, 0, 0.5),
                    (-0.6, 55, 0.5),
                    (-0.6, 16, -1.),
                    (-0.6, 17, 0.5),
                ][i];
                samples.extend([dx.to_bits(), 0, depth.to_bits(), expected_tag, tag, 1]);
            }
            let current = g.input("Current", bytemuck::cast_slice(&surfaces).to_vec());
            let config = g.input(
                "View",
                bytemuck::bytes_of(&Uniform {
                    reprojection: [0.6, 0., 0., 0.],
                    viewport: [8, 1, 0, 1],
                    ..Uniform::zeroed()
                })
                .to_vec(),
            );
            let history = g.input("Previous", bytemuck::cast_slice(&previous).to_vec());
            let motion = g.input("Motion", bytemuck::cast_slice(&samples).to_vec());
            let indices = pixel_buffer(&mut g, "Indices", 4);
            pass(
                &mut g,
                PassPhase::Motion,
                "Check correspondence",
                spirv!("restir_reproject"),
                vec![
                    (current, R),
                    (config, R),
                    (history, R),
                    (motion, R),
                    (indices, W),
                ],
                vec![],
            );
            g.set_output(indices);
            let frame = gpu.execute(g.compile()?, &pool)?;
            Ok(frame
                .pixels
                .chunks_exact(4)
                .map(|b| u32::from_ne_bytes(b.try_into().unwrap()))
                .collect())
        };
        let invalid = u32::MAX;
        assert_eq!(draw(&mut gpu, false)?, [invalid; 8]);
        assert_eq!(
            draw(&mut gpu, true)?,
            [1, invalid, invalid, invalid, invalid, 5, invalid, invalid]
        );
        Ok(())
    }
}
