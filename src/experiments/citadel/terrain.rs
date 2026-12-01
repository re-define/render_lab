//! Citadel carved stone plaza, recessed moats & Parkour courts, outer Sanctuary hills,
//! GPU wave-simulated cascade waterfalls, and sun/sky/uplight rig.
use super::{materials::CitadelMaterials, monuments::spawn_static_box};
use crate::{
    assets::{citadel::streaming_assets::estate_ground_height, primitives},
    experiments::effects::water,
    scene::{Entity, Id, Instance, Light, Material, Mesh, ORDINARY, Shading, World},
};
use anyhow::Result;
use glam::{Mat4, Quat, Vec3};
use std::{collections::BTreeSet, f32::consts::TAU, sync::Arc};

pub(super) fn spawn_terrain_and_water(
    w: &mut World,
    mats: &CitadelMaterials,
    meshes_to_cluster: &mut BTreeSet<Id>,
) -> Result<()> {
    let plaza_mesh = w.spawn(Entity {
        name: "Citadel plaza & moat masonry".into(),
        mesh: Some(Arc::new(build_plaza_mesh())),
        ..Default::default()
    });
    meshes_to_cluster.insert(plaza_mesh);
    w.spawn(Entity {
        name: "Citadel plaza terrace".into(),
        instance: Some(Instance::new(plaza_mesh, Some(mats.plaza_stone))),
        ..Default::default()
    });
    spawn_static_box(
        w,
        "Citadel plaza main floor collider",
        Vec3::new(0.0, -0.5, 0.0),
        Vec3::new(64.0, 0.5, 64.0),
    )?;

    for tz in -2..2 {
        for tx in -2..2 {
            let hill = build_outer_terrain_tile(tx, tz);
            let hill_id = w.spawn(Entity {
                name: format!("Citadel sanctuary hills ({tx},{tz})"),
                mesh: Some(Arc::new(hill)),
                ..Default::default()
            });
            meshes_to_cluster.insert(hill_id);
            w.spawn(Entity {
                name: format!("Sanctuary terrain tile ({tx},{tz})"),
                instance: Some(Instance::new(hill_id, Some(mats.terrain_soil))),
                ..Default::default()
            });
        }
    }

    spawn_cascade_waterfalls(w, mats.monument_pbr)
}

pub(super) fn spawn_lighting(w: &mut World, sun_toward_sky: Vec3) -> Result<()> {
    w.spawn(Entity {
        name: "Citadel golden sun".into(),
        local: Light::aiming(-sun_toward_sky.normalize())?,
        light: Some(Light {
            angular_radius_degrees: 0.30,
            ..Light::directional([1.0, 0.88, 0.68], 2.15)
        }),
        ..Default::default()
    });
    w.spawn(Entity {
        name: "Citadel zenith sky fill".into(),
        local: Light::aiming(Vec3::new(0.35, -0.86, -0.28))?,
        light: Some(Light {
            sky_fraction: 0.80,
            ..Light::directional([0.52, 0.70, 1.0], 0.44)
        }),
        ..Default::default()
    });
    for k in 0..4 {
        let a = TAU * k as f32 / 4.0 + std::f32::consts::FRAC_PI_4;
        w.spawn(Entity {
            name: format!("Central spire uplight {k}"),
            local: Mat4::from_translation(Vec3::new(a.cos() * 4.8, 3.8, a.sin() * 4.8)),
            light: Some(Light::point([1.0, 0.76, 0.36], 34.0, 26.0)),
            ..Default::default()
        });
    }
    Ok(())
}

fn build_heightfield(
    origin: [f32; 2],
    span: f32,
    subdiv: u32,
    uv_scale: f32,
    normal_step: f32,
    height_at: impl Fn(f32, f32) -> f32,
    normal_height: impl Fn(f32, f32) -> f32,
) -> Mesh {
    let verts = ((subdiv + 1) * (subdiv + 1)) as usize;
    let mut mesh = Mesh {
        positions: Vec::with_capacity(verts),
        normals: Vec::with_capacity(verts),
        uv: Vec::with_capacity(verts),
        indices: Vec::with_capacity((subdiv * subdiv * 6) as usize),
        joints: Vec::new(),
        weights: Vec::new(),
    };
    let ny = 2.0 * normal_step;
    for iz in 0..=subdiv {
        let z = origin[1] + span * iz as f32 / subdiv as f32;
        for ix in 0..=subdiv {
            let x = origin[0] + span * ix as f32 / subdiv as f32;
            let y = height_at(x, z);
            let hx = normal_height(x + normal_step, z) - normal_height(x - normal_step, z);
            let hz = normal_height(x, z + normal_step) - normal_height(x, z - normal_step);
            let n = Vec3::new(-hx, ny, -hz).normalize();
            mesh.positions.push([x, y, z]);
            mesh.normals.push(n.into());
            mesh.uv.push([x * uv_scale, z * uv_scale]);
        }
    }
    let stride = subdiv + 1;
    for iz in 0..subdiv {
        for ix in 0..subdiv {
            let a = iz * stride + ix;
            let b = a + 1;
            let c = a + stride + 1;
            let d = a + stride;
            mesh.indices.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }
    mesh
}

fn build_plaza_mesh() -> Mesh {
    let smooth = |u: f32| {
        let t = u.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let height_at = |x: f32, z: f32| -> f32 {
        let r = (x * x + z * z).sqrt();
        if r > 58.5 {
            return -0.75 * smooth((r - 58.5) / 1.5);
        }
        if r < 6.2 {
            return 0.36 * (1.0 - (r - 5.2).max(0.0));
        }
        for moat_r in [9.8f32, 15.4f32] {
            let dist = (r - moat_r).abs();
            if dist < 1.45 {
                return -0.40 * smooth(1.0 - dist / 1.45);
            }
        }
        let ax = x.abs();
        let az = z.abs();
        if (23.6..34.5).contains(&ax) && az < 32.3 {
            let wx = smooth((ax - 23.6) / 0.65) * smooth((34.5 - ax) / 0.65);
            let wz = smooth((32.3 - az) / 0.65);
            return -1.12 * wx * wz;
        }
        0.0
    };
    build_heightfield([-60.0, -60.0], 120.0, 176, 0.14, 0.35, height_at, height_at)
}

fn build_outer_terrain_tile(tx: i32, tz: i32) -> Mesh {
    let tile_size = 90.0f32;
    let origin = [tx as f32 * tile_size, tz as f32 * tile_size];
    let height_at = |x: f32, z: f32| {
        let r = (x * x + z * z).sqrt();
        if r < 57.5 {
            -0.65 * (1.0 - ((r - 53.0) / 4.5).clamp(0.0, 1.0))
        } else {
            estate_ground_height(x, z)
        }
    };
    build_heightfield(
        origin,
        tile_size,
        56,
        0.08,
        0.6,
        height_at,
        estate_ground_height,
    )
}

fn spawn_cascade_waterfalls(w: &mut World, stone_mat: Id) -> Result<()> {
    let water_mesh = w.spawn(Entity {
        name: "Citadel cascade water grid".into(),
        mesh: Some(Arc::new(water::cascade_grid())),
        components: [(ORDINARY.into(), true.into())].into(),
        ..Default::default()
    });
    let water_mat = w.spawn(Entity {
        name: "Citadel aerated cascade water".into(),
        material: Some(Material {
            shading: Shading::Custom("Cascade water".into()),
            base_color: [0.025, 0.26, 0.30, 1.0],
            ..Default::default()
        }),
        ..Default::default()
    });
    let cube = w.spawn(Entity {
        name: "Aqueduct stone block".into(),
        mesh: Some(Arc::new(primitives::cube())),
        components: [(ORDINARY.into(), true.into())].into(),
        ..Default::default()
    });

    for (idx, (z_pos, yaw)) in [(-15.2f32, 0.0f32), (15.2f32, std::f32::consts::PI)]
        .into_iter()
        .enumerate()
    {
        let root_xf = Mat4::from_rotation_translation(
            Quat::from_rotation_y(yaw),
            Vec3::new(0.0, -0.18, z_pos),
        );
        w.spawn(Entity {
            name: format!("Citadel cascade waterfall {idx}"),
            local: root_xf,
            instance: Some(Instance::new(water_mesh, Some(water_mat))),
            ..Default::default()
        });
        for i in 0..water::STEPS {
            let top = water::FLOOR + (water::STEPS - i) as f32 * water::RISE;
            let z_local = water::START + (i as f32 + 0.5) * water::TREAD;
            let step_xf = root_xf
                * Mat4::from_translation(Vec3::new(0.0, top * 0.5, z_local))
                * Mat4::from_scale(Vec3::new(3.1, top, water::TREAD));
            w.spawn(Entity {
                name: format!("Cascade aqueduct step {idx}-{i}"),
                local: step_xf,
                instance: Some(Instance::new(cube, Some(stone_mat))),
                ..Default::default()
            });
        }
    }
    Ok(())
}
