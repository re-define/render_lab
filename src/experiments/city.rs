//! Clustered city blocks and vegetation, streamed facade detail and independently posed pedestrians.
use super::{
    assembly::{Primary, Registration},
    motion::silver,
};
use crate::{
    render::{CameraRoute, material_code},
    scene::{Entity, Instance, Material, Mesh, Shading, World},
};
use anyhow::Result;
use glam::{Mat4, Vec3};
use std::sync::Arc;

mod architecture;
mod gi;
pub use gi::scene as gi_scene;
mod blocks;
mod pages;
mod planting;
mod shadow;
mod tour;
pub use tour::{DURATION, camera};

pub const SETTING: &str = "lab.city";
const PROGRAM: &str = "City surfaces";
pub const BLOCK: f32 = 48.;
pub const BLOCKS_PER_SIDE: i32 = 14;
pub const WALKERS: usize = 32;

pub(super) const MODULE: Registration = Registration {
    key: SETTING,
    root_writers: &[],
    primary: Primary::Visibility,
    restore: None,
    install: |world, a| {
        let detail = pages::FacadePages::open(world)?;
        a.visibility
            .layers
            .geometry
            .push(Box::new(move |g, t, s| detail.draw(g, t, s)));
        if world.first_raw_component(super::restir::SETTING).is_some() {
            a.materials.register_lighting(
                PROGRAM,
                material_code!("city_gi.comp"),
                crate::render::LightingInput::INDIRECT,
            )?;
        } else {
            a.materials.register(PROGRAM, material_code!("city.comp"))?;
        }
        {
            use crate::rdg::{Access, Dispatch, Op, PassPhase, Shader};
            use crate::render::{post::ColorEncoding, spirv, vsm};
            static NEXT_CITY_VSM: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(1);
            let generation = NEXT_CITY_VSM.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let casters = std::sync::Mutex::new(vsm::TriangleCasters::new(vsm::VsmConfig {
                sun_direction: Vec3::new(-0.68, 1.0, 0.41).normalize(),
                base_metres: 1.5,
                history_seed: 0x5653_4d43_4954_5900,
            }));
            a.visibility.layers.scene.push((
                super::composition::SceneStage::Shadows,
                Box::new(move |g, s, layers, _| {
                    if !s.scene.instances.iter().any(|inst| inst.is_skinned()) {
                        return Ok(());
                    }
                    let map = casters.lock().unwrap().install(
                        g,
                        s,
                        generation,
                        |inst| inst.is_skinned(),
                        (layers.depth, None),
                        None,
                    )?;
                    let shader: &'static [u8] =
                        if layers.color.encoding == ColorEncoding::LinearRgba32 {
                            spirv!("city_vsm_resolve_hdr.comp")
                        } else {
                            spirv!("city_vsm_resolve.comp")
                        };
                    g.pass_in(
                        PassPhase::Shade,
                        "Apply dynamic VSM sun shadows",
                        Op::Compute {
                            program: Dispatch {
                                shader: Shader::Compute(shader),
                                bindings: vec![
                                    (layers.ids, Access::ComputeSample),
                                    (layers.depth, Access::ComputeSample),
                                    (layers.color.resource, Access::ComputeReadWrite),
                                    (map.frame, Access::ComputeRead),
                                    (map.table, Access::ComputeRead),
                                    (map.pool, Access::ComputeRead),
                                ],
                                push: vec![],
                            },
                            groups: [s.extent[0].div_ceil(8), s.extent[1].div_ceil(8), 1],
                        },
                    );
                    Ok(())
                }),
            ));
        }
        a.camera = Some(camera(0.));
        a.camera_route = Some(CameraRoute {
            seconds: DURATION,
            sample: camera,
        });
        Ok(())
    },
};

// Patrol clips use a lane-local longitudinal axis; the same rig can walk any sidewalk.
fn sidewalk_lane(i: usize) -> Mat4 {
    let segment = (i % 8) / 2;
    let side = if i.is_multiple_of(2) { 1. } else { -1. };
    let (x, z, angle) = match i / 8 {
        0 => (side * 9.35, [168., 120., 72., 24.][segment], 0.),
        1 => (
            [-24., 24., 72., 120.][segment],
            48. + side * 9.35,
            std::f32::consts::FRAC_PI_2,
        ),
        2 => (96. - side * 9.35, [72., 24., -24., -72.][segment], 0.),
        _ => (
            [72., 24., -24., -72.][segment],
            -48. - side * 9.35,
            std::f32::consts::FRAC_PI_2,
        ),
    };
    let turn = if side < 0. { std::f32::consts::PI } else { 0. };
    Mat4::from_translation(Vec3::new(x, 0.20, z)) * Mat4::from_rotation_y(angle + turn)
}

fn add_mesh(w: &mut World, name: String, mesh: Mesh, mat: u64) -> u64 {
    let id = w.spawn(Entity {
        name: format!("{name} geometry"),
        mesh: Some(Arc::new(mesh)),
        ..Default::default()
    });
    w.spawn(Entity {
        name,
        instance: Some(Instance::new(id, Some(mat))),
        ..Default::default()
    })
}

pub fn scene() -> Result<World> {
    let mut w = silver::contact::patrol_world(WALKERS, sidewalk_lane)?;
    super::cartoon::disable_image_outline(&mut w)?;
    silver::contact::patrol::sidewalks(&mut w, 13.)?;
    let city = w.spawn(Entity {
        name: "City tour".into(),
        components: [(SETTING.into(), serde_json::json!({}))].into(),
        ..Default::default()
    });
    let shadow_id = w.spawn(Entity {
        name: "City static sun depth".into(),
        ..Default::default()
    });
    let palette = gi::palette(&mut w);
    let mat = w.spawn(Entity {
        name: PROGRAM.into(),
        material: Some(Material {
            shading: Shading::Custom(PROGRAM.into()),
            texture: Some(shadow_id),
            base_color: [1.; 4],
            metallic: 1.,
            roughness: 1.,
            pbr_map: Some(crate::scene::PbrMap::SurfacePalette(palette)),
            gi_hit: crate::scene::GiHitMaterial {
                texture: crate::scene::GiTexture::Constant,
                ..Default::default()
            },
        }),
        ..Default::default()
    });
    let plants = super::vegetation::library::StreetPlants::install(&mut w)?;
    let mut planting = planting::Planting::default();
    let parts = blocks::Primitives::new();
    let mut sun = shadow::SunDepth::new();
    let half = BLOCKS_PER_SIDE / 2;
    let mut blocks = std::collections::BTreeSet::new();
    let mut facade_counts = [0u64; architecture::STYLES];
    for row in -half..half {
        for col in -half..half {
            let (block, parcels) = blocks::build(&parts, col, row, &mut planting);
            sun.raster(&block);
            let id = add_mesh(&mut w, format!("Block {col}, {row}"), block, mat);
            blocks.insert(w.entities[&id].instance.as_ref().unwrap().mesh);
            let mut bays = Vec::new();
            for parcel in &parcels {
                parcel.bays(&mut bays);
            }
            for bay in bays {
                facade_counts[bay.style] += 1;
            }
            w.entities
                .get_mut(&id)
                .unwrap()
                .components
                .insert(architecture::PARCELS.into(), serde_json::to_value(parcels)?);
        }
    }
    planting.install(&mut w, &plants, &mut sun);
    w.entities.get_mut(&shadow_id).unwrap().texture = Some(Arc::new(sun.finish()));
    let [road, sky] = blocks::surroundings(&parts);
    add_mesh(&mut w, "Road network".into(), road, mat);
    let sky_id = add_mesh(&mut w, "City sky".into(), sky, mat);
    // The enclosing sky is visible to the camera but cannot occlude a sun or diffuse ray.
    w.entities
        .get_mut(&sky_id)
        .unwrap()
        .components
        .insert(crate::scene::EMITTER.into(), true.into());
    let mut terrain = std::collections::BTreeSet::new();
    for row in -4..4 {
        for col in -4..4 {
            let id = add_mesh(
                &mut w,
                format!("Hills {col}, {row}"),
                blocks::terrain(&parts, col, row),
                mat,
            );
            terrain.insert(w.entities[&id].instance.as_ref().unwrap().mesh);
        }
    }
    let mut faces = [0u64; 5]; // blocks, plants, skin, ground/sky, terrain before adding DAG parents
    for entity in w.entities.values() {
        let Some(i) = &entity.instance else {
            continue;
        };
        let asset = &w.entities[&i.mesh];
        let Some(mesh) = &asset.mesh else {
            continue;
        };
        let category = if blocks.contains(&i.mesh) {
            0
        } else if terrain.contains(&i.mesh) {
            4
        } else if asset.plant.is_some() {
            1
        } else if entity.skin_binding.is_some() {
            2
        } else {
            3
        };
        faces[category] += (mesh.indices.len() / 3) as u64;
    }
    let facade_faces: u64 = facade_counts
        .iter()
        .enumerate()
        .map(|(i, n)| n * (architecture::ornament(i, &parts).indices.len() / 3) as u64)
        .sum();
    w.entities.get_mut(&city).unwrap().components.insert(SETTING.into(),serde_json::json!({
        "block_faces":faces[0],"plant_faces":faces[1],"skin_faces":faces[2],"background_faces":faces[3],"terrain_faces":faces[4],
        "facade_faces":facade_faces,"facade_bays":facade_counts.iter().sum::<u64>()
    }));
    super::clusters::prepare_selected(&mut w, |id, e| {
        e.plant.is_some() || blocks.contains(&id) || terrain.contains(&id)
    })?;
    Ok(w)
}
