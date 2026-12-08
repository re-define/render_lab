//! Flagship boundary-probing test scene ("Astral Botanical Citadel"):
//! - Pre-cooked high-poly hard-surface Cluster LOD monuments (`assets/citadel/*.clod` + 831k-tri Dragons)
//! - Pre-cooked high-poly Cluster LOD + `4×4×4` sparse voxelized botanical groves with GPU wind
//! - 160 NPCs (configurable `0..=320`) across 4 simultaneous cohorts: Parkour (`jump`/`vault`/`duck` + Hand-IK),
//!   Spring-Bridge canal crossers, RVO Plaza Promenade, and UAF `upper-body.json` Overlay + Heterogeneous Rigs
//! - Full physics arena: 40 dynamic rigid bodies (`LinearBody` + `AngularBody`), 72 `Spring` plates, 6 `Turntable`s
//! - Unified virtual geometry streaming: CPU `WorldIndex` + `Residency` (`640m × 640m` tiles) + GPU 64 KiB `ScenePagePool`
//! - 6 simultaneous shading models lit by ReSTIR DI + SVGF + GI-1.2 radiance hash cache + Studio HDR IBL + GPU Skinned VSM
pub mod assets;
mod crowd;
pub mod day_night;
mod groves;
mod materials;
mod monuments;
mod physics_arena;
pub(crate) mod settings;
mod terrain;
pub mod tour;

pub use tour::{DURATION, camera};

use super::{
    assembly::Registration, cartoon, composition, effects,
    motion::silver::contact::citadel_population, restir, vegetation,
};
use crate::{
    render::{CameraRoute, clusters, ibl, post},
    scene::{Entity, World},
};
use anyhow::{Result, ensure};
use settings::{Settings, View};

use std::collections::BTreeSet;

pub const SETTING: &str = "lab.citadel";
/// Historical built-in preset constants (matching embedded `config/citadel.json`;
/// use `default_npcs` for the active runtime deployment override).
mod builtin_presets {
    pub const CITADEL_NPCS: usize = 160;
    pub const CITADEL_SECONDS: f32 = 30.0;
}
pub use builtin_presets::CITADEL_NPCS as DEFAULT_NPCS;
pub const MAX_NPCS: usize = 320;
/// Active module default, including a deployment override.
pub fn default_npcs() -> Result<usize> {
    Ok(Settings::load()?.default_npcs)
}

pub(super) const MODULE: Registration = Registration {
    key: SETTING,
    root_writers: &[],
    restore: None,
    install: |world, a| {
        let view = View::for_world(world)?;
        if world
            .first_raw_component(crate::render::lighting::shadows::SKINNED_VSM)
            .is_none()
        {
            let mut shadows = view.shadow()?;
            shadows.max_updates = crate::streaming::settings::Settings::load()?.vsm_updates;
            a.visibility
                .install_skinned_vsm(shadows, view.receiver_height_m)?;
        }
        a.schedule.add_frame_system(
            "citadel_day_night",
            std::sync::Arc::new(day_night::DayNightSystem),
        )?;
        a.camera = Some(camera(0.0));
        a.custom_camera = true;
        a.camera_route = Some(CameraRoute {
            seconds: view.tour_seconds,
            sample: camera,
        });
        Ok(())
    },
};

pub fn scene() -> Result<World> {
    let cfg = Settings::load()?;
    build(cfg.default_npcs, cfg)
}

pub fn scene_with_npcs(npcs: usize) -> Result<World> {
    build(npcs, Settings::load()?)
}

fn build(npcs: usize, cfg: Settings) -> Result<World> {
    crate::movement::validate_configuration()?;
    ensure!(
        npcs <= MAX_NPCS,
        "citadel supports up to {MAX_NPCS} NPCs (requested {npcs})"
    );
    let mut w = if npcs == 0 {
        World::default()
    } else {
        let roles = crowd::build_npc_roles(npcs);
        let mut w = citadel_population(&roles)?;
        cartoon::disable_image_outline(&mut w)?;
        w
    };

    let citadel_root = w.spawn(Entity {
        name: "Astral Botanical Citadel".into(),
        components: [(SETTING.into(), serde_json::json!({ "npcs": npcs }))].into(),
        ..Default::default()
    });

    let view = cfg.view();
    let mut vegetation = cfg.vegetation;
    if vegetation.sky_sun_dir.is_none() {
        vegetation.sky_sun_dir = Some(cfg.lighting.sun_toward_sky.normalize().to_array());
    }
    let day_state = day_night::DayCycleState::from_settings(&cfg);
    w.spawn(Entity {
        name: "Citadel composition & atmosphere".into(),
        components: [
            (
                composition::SETTING.into(),
                serde_json::to_value(cfg.layers)?,
            ),
            (
                vegetation::SETTING.into(),
                serde_json::to_value(vegetation)?,
            ),
            (clusters::SETTING.into(), cfg.cluster_pixel_error.into()),
            (post::POST_MODE.into(), "taa".into()),
            (ibl::SETTING.into(), serde_json::to_value(&cfg.ibl)?),
            (day_night::SETTING.into(), serde_json::to_value(day_state)?),
            (
                crate::render::lighting::shadows::SKINNED_VSM.into(),
                serde_json::to_value(view.skinned_vsm())?,
            ),
            (
                effects::SETTING.into(),
                serde_json::json!({
                    "kind": "water",
                    "time": 0.0,
                }),
            ),
        ]
        .into(),
        ..Default::default()
    });

    let mats = materials::spawn_materials(&mut w)?;
    let protos = monuments::load_prototypes(&mut w)?;
    let mut meshes_to_cluster = BTreeSet::new();

    monuments::spawn_monuments(&mut w, &protos, &mats, &mut meshes_to_cluster, cfg.lighting)?;
    terrain::spawn_terrain_and_water(&mut w, &mats, &mut meshes_to_cluster)?;
    groves::spawn_groves(&mut w, &protos, &mats, &mut meshes_to_cluster);

    let phys_mats = physics_arena::spawn_physics_materials(&mut w);
    physics_arena::build_physics_arena(&mut w, &phys_mats)?;
    terrain::spawn_lighting(&mut w, cfg.lighting)?;

    clusters::prepare_selected(&mut w, |id, _| meshes_to_cluster.contains(&id))?;
    let region_placements = monuments::attach_streaming(&mut w, npcs, &protos, &mats, &cfg)?;

    let mut total_source_tris = 0u64;
    for ent in w.entities.values() {
        if let Some(inst) = &ent.instance
            && let Some(mesh) = w.entities.get(&inst.mesh).and_then(|e| e.mesh.as_ref())
        {
            total_source_tris += (mesh.indices.len() / 3) as u64;
        }
    }
    w.entities
        .get_mut(&citadel_root)
        .unwrap()
        .components
        .insert(
            SETTING.into(),
            serde_json::json!({
                "npcs": npcs,
                "source_triangles": total_source_tris,
                "view": cfg.view(),
                "region_placements": region_placements,
            }),
        );

    w.spawn(Entity {
        name: "Citadel ReSTIR DI + GI-1.2 radiance cache".into(),
        components: [(restir::SETTING.into(), serde_json::to_value(cfg.restir)?)].into(),
        ..Default::default()
    });
    w.validate()?;
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cpu_probe, experiments::assembly::SceneConfiguration};
    use std::sync::Arc;

    #[test]
    fn legacy_view_uses_the_world_sun_including_parent_rotation() -> Result<()> {
        use crate::scene::Light;
        use glam::{Mat4, Vec3};
        let mut w = World::default();
        let rotation = Mat4::from_rotation_y(0.82);
        let parent = w.spawn(Entity {
            local: rotation,
            ..Default::default()
        });
        w.spawn(Entity {
            name: crate::experiments::citadel::settings::SUN_NAME.into(),
            parent: Some(parent),
            local: Light::aiming(-Vec3::X)?,
            light: Some(Box::new(Light::directional([1.; 3], 2.))),
            ..Default::default()
        });
        let old = View::for_world(&w)?;
        assert_eq!(old.tour_seconds, DURATION);
        assert!(
            old.shadow()?
                .sun_direction
                .abs_diff_eq(rotation.transform_vector3(Vec3::X), 1e-5)
        );
        Ok(())
    }

    #[test]
    fn custom_preset_reaches_the_generated_world_and_saved_view() -> Result<()> {
        let mut cfg = Settings::load()?;
        cfg.cluster_pixel_error = 0.81;
        cfg.vegetation.wind = 0.43;
        cfg.visual_radius = 130.;
        cfg.prefetch_margin = 21.;
        cfg.actor_vsm_base_metres = 2.75;
        cfg.tour_seconds = 17.;
        cfg.cluster_pages.pool_pages = 256;
        cfg.lighting.sun.intensity = 0.66;
        let w = build(0, cfg.clone())?;
        let component = |key| w.first_raw_component(key).unwrap().1;
        assert_eq!(
            component(clusters::SETTING),
            &serde_json::json!(cfg.cluster_pixel_error)
        );
        assert_eq!(
            vegetation::Settings::decode(component(vegetation::SETTING))?.wind,
            cfg.vegetation.wind
        );
        assert_eq!(
            component(clusters::STREAM_BUDGET_SETTING)["pool_pages"],
            256
        );
        let index = w.regions.as_ref().unwrap();
        assert_eq!((index.visual_radius, index.prefetch_margin), (130., 21.));
        let view: View = serde_json::from_value(component(SETTING)["view"].clone())?;
        assert_eq!((view.shadow()?.base_metres, view.tour_seconds), (2.75, 17.));
        assert!(
            w.entities
                .values()
                .any(|ent| ent.name == "Citadel golden sun"
                    && ent.light == Some(Box::new(cfg.lighting.sun)))
        );
        Ok(())
    }

    #[test]
    fn citadel_scene_validates_and_prepares_across_npc_scales() -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        for npcs in [0, 12] {
            let mut w = scene_with_npcs(npcs)?;
            w.validate()?;
            SceneConfiguration::restore(&mut w)?;
            let cfg = SceneConfiguration::prepare(&w, &pool, Default::default())?;
            let mut w_arc = Arc::new(w);
            let mut schedule = cfg.schedule;
            schedule.tick(&mut w_arc, 1.0 / 60.0, &pool)?;
            let queries = w_arc
                .simulation_resources
                .get(crate::physics::LINEAR_COLLISION)
                .and_then(|q| q.downcast_ref::<crate::physics::CollisionWorld>())
                .expect("linear collision publisher");
            for name in [
                "Central spire pedestal collider",
                "Kinetic chute 0 ramp 0",
                "Kinetic chute 0 curb",
                "Kinetic catch basin 0",
                "Kinetic basin bumper 0",
            ] {
                let (&id, e) = w_arc.entities.iter().find(|(_, e)| e.name == name).unwrap();
                let hits = queries.overlap_capsule(
                    crate::physics::Capsule::default(),
                    e.local.w_axis.truncate() - glam::Vec3::Y * 0.2,
                    Default::default(),
                );
                assert!(
                    hits.iter().any(|h| h.entity == id),
                    "missing contact for {name}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "CPU-only Citadel schedule profile with the opening tour camera"]
    fn citadel_cpu_simulation_profile() -> Result<()> {
        use crate::animation::{SIM_LOD_CONFIG, SimLodConfig};
        use std::{
            collections::BTreeMap,
            time::{Duration, Instant},
        };
        let detail = std::env::var_os("CITADEL_CPU_DETAIL").is_some();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let cases = if detail {
            vec![
                (16, "camera"),
                (DEFAULT_NPCS, "camera"),
                (DEFAULT_NPCS, "full"),
                (DEFAULT_NPCS, "coarse"),
            ]
        } else {
            vec![(0, "camera"), (16, "camera"), (DEFAULT_NPCS, "camera")]
        };
        for (npcs, mode) in cases {
            let mut world = scene_with_npcs(npcs)?;
            SceneConfiguration::restore(&mut world)?;
            let cfg = SceneConfiguration::prepare(&world, &pool, Default::default())?;
            let mut lod = SimLodConfig {
                camera_eye: cfg.camera.eye(),
                focused_actor: cfg.movement.target(&world),
                ..Default::default()
            };
            match mode {
                "full" => lod.enabled = false,
                "coarse" => {
                    lod.focused_actor = None;
                    lod.full_distance = 0.;
                    lod.medium_distance = 0.;
                }
                _ => {}
            }
            world
                .simulation_resources
                .insert(SIM_LOD_CONFIG, Arc::new(lod));
            let mut world = Arc::new(world);
            let mut schedule = cfg.schedule;
            for _ in 0..30 {
                schedule.tick(&mut world, 1. / 60., &pool)?;
            }
            schedule.set_profiling(true);
            if detail {
                cpu_probe::enable();
            }
            let mut wall = Vec::new();
            let mut totals = BTreeMap::<Arc<str>, Duration>::new();
            for _ in 0..120 {
                let start = Instant::now();
                schedule.tick(&mut world, 1. / 60., &pool)?;
                wall.push(start.elapsed());
                for (name, &time) in schedule.system_profile().unwrap() {
                    *totals.entry(name.clone()).or_default() += time;
                }
                let tp = schedule.tick_profile().unwrap();
                *totals.entry(Arc::from("transaction commit")).or_default() += tp.commit;
                if detail {
                    *totals.entry(Arc::from("tick binding")).or_default() += tp.binding;
                    *totals.entry(Arc::from("tick evaluate")).or_default() += tp.evaluate;
                    *totals.entry(Arc::from("tick undo capture")).or_default() += tp.capture_undo;
                }
            }
            wall.sort_unstable();
            let ms = |duration: Duration| duration.as_secs_f64() * 1e3;
            eprintln!(
                "Citadel {npcs} NPC, {mode}, {} entities, 4 workers: mean {:.3} ms p95 {:.3} ms",
                world.entities.len(),
                ms(wall.iter().sum()) / wall.len() as f64,
                ms(wall[wall.len() * 95 / 100])
            );
            for (name, total) in totals {
                eprintln!("  {name}: {:.3} ms", ms(total) / wall.len() as f64);
            }
            if detail {
                cpu_probe::report(&pool, wall.len());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires VK_NV_cluster_acceleration_structure and Vulkan 1.4"]
    fn citadel_pools_skinned_buffers_and_builds_mega_geometry_clas() -> Result<()> {
        let mut gpu = crate::rhi::Backend::open()?;
        let caps = gpu.ray_capabilities();
        let mut engine = crate::experiments::open(scene_with_npcs(16)?)?;
        engine.ray_caps = caps;
        let mut extractor =
            crate::render::SceneExtractor::from_registry(crate::experiments::snapshot_registry());
        let mut sequence = crate::render::post::Sequence::default();
        for step in 0..3 {
            let mut view = extractor.snapshot(
                &engine.world,
                engine.camera,
                [320, 180],
                engine.materials.clone(),
            )?;
            view.buffer_atomic64 = gpu.buffer_atomic64();
            view.ray_caps = caps;
            sequence.assign(Default::default(), &engine.technique, &mut view);
            let graph = engine.technique.build(&view)?;
            let vertices = |g: &crate::render::FrameGraph| {
                g.geometry
                    .skinned_surfaces
                    .values()
                    .map(|surface| u64::from(surface.vertex_count))
                    .sum::<u64>()
            };
            if step == 0 {
                let actual = vertices(&graph);
                let full: u64 = view
                    .scene
                    .instances()
                    .iter()
                    .filter(|i| i.is_skinned())
                    .map(|i| view.scene.meshes()[&i.mesh].mesh.positions.len() as u64)
                    .sum();
                eprintln!("Citadel 16 NPCs at 320x180: {actual}/{full} current skinned vertices");
                assert!(actual > 0 && actual < full);
            }
            let plan = graph.compile()?;
            let skin_buffers = plan
                .commands
                .graph()
                .resources
                .iter()
                .filter(|(n, _)| {
                    n == "GPU-skinned vertices" || n == "Previous GPU-skinned positions"
                })
                .count();
            assert!(
                skin_buffers <= 2,
                "expected at most 2 pooled skinned RDG buffers, got {skin_buffers}"
            );
            assert!(
                !plan
                    .commands
                    .graph()
                    .passes
                    .iter()
                    .any(|p| p.name == "Deform detailed vegetation shadow triangles"),
                "MegaGeometry must bypass detailed vegetation proxy expansion"
            );
            let frame = gpu.execute(plan, &engine.tasks)?;
            assert!(
                frame
                    .passes
                    .iter()
                    .any(|p| p.name == "Build selected triangle CLAS")
                    && frame
                        .passes
                        .iter()
                        .any(|p| p.name == "Build forest cluster BLAS")
                    && frame
                        .passes
                        .iter()
                        .any(|p| p.name == "Trace Mega Geometry shadow rays")
                    && frame
                        .passes
                        .iter()
                        .any(|p| p.name == "GI-1.2 trace hardware cluster probe paths")
            );
            if step == 2 {
                assert!(
                    frame.counters["Reused CLAS"] > 0,
                    "expected cross-frame CLAS reuse in pooled Citadel scene"
                );
            }
            engine
                .schedule
                .tick(&mut engine.world, 0.0, &engine.tasks)?;
        }
        Ok(())
    }

    #[test]
    fn citadel_inherits_configured_character_and_spring_defaults() -> Result<()> {
        let world = scene_with_npcs(5)?;
        let bodies = world
            .entities
            .component_owners(crate::movement::character::CHARACTER_BODY);
        assert_eq!(bodies.len(), 5);
        let defaults = crate::movement::character::CharacterBody::new(glam::Vec3::ZERO);
        for &id in bodies {
            let b = world
                .typed_component::<crate::movement::character::CharacterBody>(
                    id,
                    crate::movement::character::CHARACTER_BODY,
                )?
                .unwrap();
            assert_eq!(
                (b.particle.mass, b.gravity, b.jump_impulse),
                (
                    defaults.particle.mass,
                    defaults.gravity,
                    defaults.jump_impulse
                )
            );
        }
        let mut springs = Vec::new();
        for &id in world.entities.component_owners(crate::physics::SPRING) {
            springs.push(
                world
                    .typed_component::<crate::physics::Spring>(id, crate::physics::SPRING)?
                    .unwrap()
                    .stiffness,
            );
        }
        assert!(springs.contains(&crate::physics::Spring::new(0.).stiffness));
        assert!(springs.contains(&11500.));
        assert_eq!(springs.iter().filter(|s| **s == 9400.).count(), 8);
        Ok(())
    }
}
