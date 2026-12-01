//! Voxelized botanical groves (Sacred Banyan, Imperial Pine, Blossom Fern, and Woodland Grass).
use super::{
    materials::{CitadelMaterials, gi_plant_material},
    monuments::CitadelPrototypes,
};
use crate::{
    assets::{
        citadel::streaming_assets::estate_ground_height,
        foliage::{self, Random},
    },
    scene::{Entity, Id, Instance, World},
};
use glam::{Mat4, Quat, Vec3};
use std::{collections::BTreeSet, f32::consts::TAU, sync::Arc};

fn is_arena_structure(x: f32, z: f32) -> bool {
    let in_parkour = x.abs() > 22.0 && x.abs() < 38.0 && z.abs() < 34.0;
    let in_ne_chute = x > 13.0 && x < 22.5 && z > -35.5 && z < -12.5;
    let in_sw_chute = x > -22.5 && x < -13.0 && z > 12.5 && z < 35.5;
    let in_waterfall = x.abs() < 5.8 && z.abs() > 10.0 && z.abs() < 36.5;
    in_parkour || in_ne_chute || in_sw_chute || in_waterfall
}

pub(super) fn spawn_groves(
    w: &mut World,
    protos: &CitadelPrototypes,
    mats: &CitadelMaterials,
    meshes_to_cluster: &mut BTreeSet<Id>,
) {
    let grass_parts: Vec<_> = (0..3)
        .map(|variant| {
            let seed = 0xc78a + variant as u32 * 79;
            let (blades, bones) = foliage::river_grass(seed, variant);
            let rig = foliage::rig(&blades, &bones, Some(0.16));
            let m_id = w.spawn(Entity {
                name: format!("Citadel grass prototype {variant}"),
                mesh: Some(Arc::new(blades)),
                plant: Some(Arc::new(rig)),
                ..Default::default()
            });
            let tint = [[0.14, 0.28, 0.08], [0.22, 0.34, 0.10], [0.11, 0.25, 0.11]][variant];
            let g_mat = gi_plant_material(w, "Citadel grass blades", tint, true);
            meshes_to_cluster.insert(m_id);
            (m_id, g_mat)
        })
        .collect();

    let mut rng = Random::new(0xc17a_de10);
    let spawn_tree =
        |w: &mut World, name: &str, wood: Id, bark: Id, leaf: Id, fol: Id, xf: Mat4| {
            for (mesh, mat) in [(wood, bark), (leaf, fol)] {
                w.spawn(Entity {
                    name: name.into(),
                    local: xf,
                    instance: Some(Instance::new(mesh, Some(mat))),
                    ..Default::default()
                });
            }
        };

    let mut banyans = 0usize;
    let mut pines = 0usize;
    for ring in 0..6 {
        let base_r = [33.5f32, 44.5, 56.0, 68.0, 80.0, 94.0][ring];
        let slots = [16usize, 24, 28, 30, 32, 34][ring];
        for k in 0..slots {
            let a = TAU * (k as f32 + rng.signed() * 0.22) / slots as f32;
            let r = base_r + rng.signed() * 2.4;
            let (s, c) = a.sin_cos();
            let (x, z) = (c * r, s * r);
            // Keep Parkour galleries, Kinetic Cascade Chutes, Waterfalls, and the Shot 1->2 camera descent corridor clear.
            let in_camera_corridor = x > 11.0 && x < 31.5 && z > 18.0 && z < 54.0;
            if is_arena_structure(x, z) || in_camera_corridor {
                continue;
            }
            let y = estate_ground_height(x, z) - 0.05;
            let scale = 0.84 + 0.36 * rng.next();
            let xf = Mat4::from_scale_rotation_translation(
                Vec3::splat(scale),
                Quat::from_rotation_y(TAU * rng.next()),
                Vec3::new(x, y, z),
            );
            if (k + ring).is_multiple_of(2) && banyans < 72 {
                spawn_tree(
                    w,
                    "Sacred Banyan",
                    protos.banyan_wood,
                    mats.banyan_bark,
                    protos.banyan_canopy,
                    mats.banyan_foliage,
                    xf,
                );
                banyans += 1;
            } else if pines < 84 {
                spawn_tree(
                    w,
                    "Imperial Pine",
                    protos.pine_wood,
                    mats.pine_bark,
                    protos.pine_canopy,
                    mats.pine_foliage,
                    xf,
                );
                pines += 1;
            }
        }
    }

    for i in 0..480u32 {
        let (r, a) = if i < 120 {
            let bank = if i.is_multiple_of(2) { 7.85 } else { 11.45 };
            (bank + rng.signed() * 0.35, TAU * i as f32 / 120.0)
        } else {
            (31.0 + 58.0 * rng.next(), TAU * rng.next())
        };
        let (s, c) = a.sin_cos();
        let (x, z) = (c * r, s * r);
        if is_arena_structure(x, z) {
            continue;
        }
        let y = estate_ground_height(x, z) - 0.02;
        let scale = 0.78 + 0.54 * rng.next();
        w.spawn(Entity {
            name: "Blossom Fern".into(),
            local: Mat4::from_scale_rotation_translation(
                Vec3::splat(scale),
                Quat::from_rotation_y(TAU * rng.next()),
                Vec3::new(x, y, z),
            ),
            instance: Some(Instance::new(protos.fern, Some(mats.fern_foliage))),
            ..Default::default()
        });
    }

    for i in 0..1440 {
        let r = if i < 240 {
            30.8 + rng.next() * 6.5
        } else {
            42.0 + rng.next() * 56.0
        };
        let a = TAU * rng.next();
        let (s, c) = a.sin_cos();
        let (x, z) = (c * r, s * r);
        if is_arena_structure(x, z) {
            continue;
        }
        let y = estate_ground_height(x, z) - 0.03;
        let scale = 0.72 + 0.68 * rng.next();
        let (g_mesh, g_mat) = grass_parts[i % grass_parts.len()];
        w.spawn(Entity {
            name: "Citadel woodland grass".into(),
            local: Mat4::from_scale_rotation_translation(
                Vec3::splat(scale),
                Quat::from_rotation_y(TAU * rng.next()),
                Vec3::new(x, y, z),
            ),
            instance: Some(Instance::new(g_mesh, Some(g_mat))),
            ..Default::default()
        });
    }
}
