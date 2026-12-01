//! Flagship boundary-probing test scene ("Astral Botanical Citadel"):
//! - Pre-cooked high-poly hard-surface Cluster LOD monuments (`assets/citadel/*.clod` + 831k-tri Dragons)
//! - Pre-cooked high-poly Cluster LOD + `4×4×4` sparse voxelized botanical groves with GPU wind
//! - 160 NPCs (configurable `0..=320`) across 4 simultaneous cohorts: Parkour (`jump`/`vault`/`duck` + Hand-IK),
//!   Spring-Bridge canal crossers, RVO Plaza Promenade, and UAF `upper-body.json` Overlay + Heterogeneous Rigs
//! - Full physics arena: 40 dynamic rigid bodies (`LinearBody` + `AngularBody`), 72 `Spring` plates, 6 `Turntable`s
//! - Unified virtual geometry streaming: CPU `WorldIndex` + `Residency` (`640m × 640m` tiles) + GPU 64 KiB `ScenePagePool`
//! - 6 simultaneous shading models lit by ReSTIR DI + SVGF + GI-1.2 radiance hash cache + Studio HDR IBL + GPU Skinned VSM
mod crowd;
mod groves;
mod materials;
mod monuments;
mod physics_arena;
mod terrain;
pub mod tour;

pub use tour::{DURATION, camera};

use super::{
    assembly::{Primary, Registration},
    cartoon, composition, effects, ibl,
    motion::silver::contact::citadel_population,
    restir, vegetation,
};
use crate::{
    render::{CameraRoute, clusters, vsm},
    scene::{Entity, World},
};
use anyhow::{Result, ensure};
use glam::Vec3;
use std::collections::BTreeSet;

pub const SETTING: &str = "lab.citadel";
pub const DEFAULT_NPCS: usize = 160;
pub const MAX_NPCS: usize = 320;
const SUN_TOWARD_SKY: Vec3 = Vec3::new(-0.52, 0.76, 0.39);

pub(super) const MODULE: Registration = Registration {
    key: SETTING,
    root_writers: &[],
    primary: Primary::Visibility,
    restore: None,
    install: |_world, a| {
        composition::install_skinned_vsm(
            a,
            vsm::VsmConfig {
                sun_direction: SUN_TOWARD_SKY.normalize(),
                base_metres: 1.4,
                history_seed: 0x5653_4d43_4954_4144,
            },
        );
        a.camera = Some(camera(0.0));
        a.camera_route = Some(CameraRoute {
            seconds: DURATION,
            sample: camera,
        });
        Ok(())
    },
};

pub fn scene() -> Result<World> {
    scene_with_npcs(DEFAULT_NPCS)
}

pub fn scene_with_npcs(npcs: usize) -> Result<World> {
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

    w.spawn(Entity {
        name: "Citadel composition & atmosphere".into(),
        components: [
            (
                composition::SETTING.into(),
                serde_json::json!({
                    "forest": true,
                    "water": true,
                    "actor": true,
                    "ibl": true,
                    "restir": true,
                }),
            ),
            (
                vegetation::SETTING.into(),
                serde_json::to_value(vegetation::Settings {
                    preset: vegetation::Preset::Citadel,
                    wind: 1.15,
                    pixels: 0.55,
                    coarse_shadows: false,
                    prefer_mega_shadows: true,
                    ..Default::default()
                })?,
            ),
            (clusters::SETTING.into(), 0.35.into()),
            (
                ibl::SETTING.into(),
                serde_json::to_value(ibl::Settings {
                    exposure: -0.35,
                    yaw: 26.0,
                    sky: false,
                    ..Default::default()
                })?,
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

    monuments::spawn_monuments(&mut w, &protos, &mats, &mut meshes_to_cluster)?;
    terrain::spawn_terrain_and_water(&mut w, &mats, &mut meshes_to_cluster)?;
    groves::spawn_groves(&mut w, &protos, &mats, &mut meshes_to_cluster);

    let phys_mats = physics_arena::spawn_physics_materials(&mut w);
    physics_arena::build_physics_arena(&mut w, &phys_mats)?;
    terrain::spawn_lighting(&mut w, SUN_TOWARD_SKY)?;

    clusters::prepare_selected(&mut w, |id, _| meshes_to_cluster.contains(&id))?;
    let region_placements = monuments::attach_streaming(&mut w, npcs, &protos, &mats)?;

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
                "region_placements": region_placements,
            }),
        );

    restir::studies::enable_citadel(&mut w)?;
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiments::assembly::SceneConfiguration;
    use std::sync::Arc;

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
        let mut extractor = crate::render::SceneExtractor::default();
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
            let plan = engine.technique.build(&view)?.compile()?;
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
}
