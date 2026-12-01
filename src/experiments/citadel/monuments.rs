//! Monument placement, Dragon guardians, static colliders, and unified virtual-geometry streaming setup.
use super::materials::CitadelMaterials;
use crate::{
    assets::{
        citadel::{
            ASTRAL_SPIRE_CLOD, BLOSSOM_FERN_CLOD, CORINTHIAN_ARCH_CLOD, IMPERIAL_PINE_CANOPY_CLOD,
            IMPERIAL_PINE_WOOD_CLOD, RELIEF_MEDALLION_CLOD, RUNIC_OBELISK_CLOD,
            SACRED_BANYAN_CANOPY_CLOD, SACRED_BANYAN_WOOD_CLOD, SANCTUARY_SHRINE_CLOD,
            build_stepped_pedestal, load_or_cook,
            streaming_assets::{
                REGIONS_DIR, STREAM_MESH_TAG_BASE, estate_ground_height, open_or_cook_regions,
            },
        },
        library::dragon_mesh,
        primitives,
    },
    experiments::motion::silver::contact,
    physics::BoxCollider,
    render::clusters::{self, RegionClusterBinding, StreamBudgetConfig},
    scene::{EMITTER, Entity, Id, Instance, Light, MotionPolicy, ORDINARY, World},
};
use anyhow::Result;
use glam::{Mat4, Quat, Vec3};
use std::{collections::BTreeSet, f32::consts::TAU, path::Path, sync::Arc};

pub(super) struct CitadelPrototypes {
    pub spire: Id,
    pub arch: Id,
    pub obelisk: Id,
    pub shrine: Id,
    pub medallion: Id,
    pub banyan_wood: Id,
    pub banyan_canopy: Id,
    pub pine_wood: Id,
    pub pine_canopy: Id,
    pub fern: Id,
}

pub(super) fn load_prototypes(w: &mut World) -> Result<CitadelPrototypes> {
    Ok(CitadelPrototypes {
        spire: load_or_cook(ASTRAL_SPIRE_CLOD)?.spawn_into(w, "Astral Armillary Spire"),
        arch: load_or_cook(CORINTHIAN_ARCH_CLOD)?.spawn_into(w, "Corinthian Colonnade Arch"),
        obelisk: load_or_cook(RUNIC_OBELISK_CLOD)?.spawn_into(w, "Helical Runic Obelisk"),
        shrine: load_or_cook(SANCTUARY_SHRINE_CLOD)?.spawn_into(w, "Sanctuary Sundial Shrine"),
        medallion: load_or_cook(RELIEF_MEDALLION_CLOD)?
            .spawn_into(w, "Corinthian Relief Medallion"),
        banyan_wood: load_or_cook(SACRED_BANYAN_WOOD_CLOD)?.spawn_into(w, "Sacred Banyan Wood"),
        banyan_canopy: load_or_cook(SACRED_BANYAN_CANOPY_CLOD)?
            .spawn_into(w, "Sacred Banyan Canopy"),
        pine_wood: load_or_cook(IMPERIAL_PINE_WOOD_CLOD)?.spawn_into(w, "Imperial Pine Wood"),
        pine_canopy: load_or_cook(IMPERIAL_PINE_CANOPY_CLOD)?.spawn_into(w, "Imperial Pine Canopy"),
        fern: load_or_cook(BLOSSOM_FERN_CLOD)?.spawn_into(w, "Multi-Pinnate Blossom Fern"),
    })
}

pub(super) fn spawn_monuments(
    w: &mut World,
    protos: &CitadelPrototypes,
    mats: &CitadelMaterials,
    meshes_to_cluster: &mut BTreeSet<Id>,
) -> Result<()> {
    w.spawn(Entity {
        name: "Central Astral Armillary Spire".into(),
        local: Mat4::from_scale_rotation_translation(
            Vec3::splat(1.25),
            Quat::IDENTITY,
            Vec3::new(0.0, 0.35, 0.0),
        ),
        instance: Some(Instance::new(protos.spire, Some(mats.monument_pbr))),
        ..Default::default()
    });
    spawn_static_box(
        w,
        "Central spire pedestal collider",
        Vec3::new(0.0, 1.4, 0.0),
        Vec3::new(4.2, 1.4, 4.2),
    )?;

    for k in 0..8 {
        let a = TAU * k as f32 / 8.0;
        let m = Mat4::from_rotation_y(a)
            * Mat4::from_translation(Vec3::new(0.0, 2.05, 4.45))
            * Mat4::from_scale(Vec3::splat(0.75));
        w.spawn(Entity {
            name: format!("Central spire relief medallion {k}"),
            local: m,
            instance: Some(Instance::new(
                protos.medallion,
                Some(if k % 4 == 3 {
                    mats.monument_toon
                } else {
                    mats.monument_pbr
                }),
            )),
            ..Default::default()
        });
    }

    for (idx, &(sx, sz)) in [
        (-44.0f32, -44.0f32),
        (44.0, -44.0),
        (44.0, 44.0),
        (-44.0, 44.0),
    ]
    .iter()
    .enumerate()
    {
        w.spawn(Entity {
            name: format!("Corner Astral Observatory Spire {idx}"),
            local: Mat4::from_scale_rotation_translation(
                Vec3::splat(0.88),
                Quat::from_rotation_y(idx as f32 * 0.8),
                Vec3::new(sx, estate_ground_height(sx, sz), sz),
            ),
            instance: Some(Instance::new(protos.spire, Some(mats.monument_pbr))),
            ..Default::default()
        });
    }

    for i in 0..12 {
        let angle = TAU * i as f32 / 12.0 + TAU / 24.0;
        let (s, c) = angle.sin_cos();
        let pos = Vec3::new(c * 39.5, 0.0, s * 39.5);
        let rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 - angle);
        let arch_xf = Mat4::from_rotation_translation(rot, pos);
        w.spawn(Entity {
            name: format!("Corinthian Colonnade Arch {i}"),
            local: arch_xf,
            instance: Some(Instance::new(protos.arch, Some(mats.monument_pbr))),
            ..Default::default()
        });
        for col_x in [-3.1f32, 3.1f32] {
            let col_world = arch_xf.transform_point3(Vec3::new(col_x, 2.5, 0.0));
            spawn_static_box(
                w,
                "Arch column collider",
                col_world,
                Vec3::new(0.85, 2.5, 0.85),
            )?;
        }
        for (face_z, yaw_add) in [(0.92f32, 0.0f32), (-0.92f32, std::f32::consts::PI)] {
            for side_x in [-2.6f32, 2.6f32] {
                let om = arch_xf
                    * Mat4::from_translation(Vec3::new(side_x, 8.65, face_z))
                    * Mat4::from_rotation_y(yaw_add)
                    * Mat4::from_scale(Vec3::splat(0.72));
                w.spawn(Entity {
                    name: format!("Arch {i} tympanum medallion"),
                    local: om,
                    instance: Some(Instance::new(protos.medallion, Some(mats.monument_pbr))),
                    ..Default::default()
                });
            }
        }
    }

    let orb_mesh = w.spawn(Entity {
        name: "Beacon crystal orb".into(),
        mesh: Some(Arc::new(primitives::sphere(24, 16))),
        components: [(ORDINARY.into(), true.into())].into(),
        ..Default::default()
    });
    for (ring, radius, count) in [(0usize, 18.2f32, 8usize), (1, 51.5, 8)] {
        for k in 0..count {
            let angle = TAU * (k as f32 + 0.5 * ring as f32) / count as f32;
            let (s, c) = angle.sin_cos();
            let pos = Vec3::new(c * radius, 0.0, s * radius);
            let is_toon = ring == 0 && !k.is_multiple_of(2);
            let mat = if is_toon {
                mats.monument_toon
            } else {
                mats.monument_pbr
            };
            let ob_xf = Mat4::from_rotation_translation(Quat::from_rotation_y(-angle), pos);
            w.spawn(Entity {
                name: format!("Helical Runic Obelisk {ring}-{k}"),
                local: ob_xf,
                instance: Some(Instance::new(protos.obelisk, Some(mat))),
                ..Default::default()
            });
            spawn_static_box(
                w,
                "Obelisk plinth collider",
                pos + Vec3::Y * 1.4,
                Vec3::new(1.1, 1.4, 1.1),
            )?;
            let plaque_xf = ob_xf
                * Mat4::from_translation(Vec3::new(0.0, 0.85, 1.32))
                * Mat4::from_scale(Vec3::splat(0.52));
            w.spawn(Entity {
                name: format!("Obelisk {ring}-{k} pedestal plaque"),
                local: plaque_xf,
                instance: Some(Instance::new(protos.medallion, Some(mat))),
                ..Default::default()
            });

            let tip = pos + Vec3::Y * 7.78;
            let warm = (k + ring).is_multiple_of(2);
            let (emit_mat, light_rgb, intensity) = if warm {
                (mats.emitter_amber, [1.0, 0.64, 0.22], 26.0)
            } else {
                (mats.emitter_cyan, [0.24, 0.82, 1.0], 24.0)
            };
            w.spawn(Entity {
                name: format!("Obelisk beacon crystal {ring}-{k}"),
                local: Mat4::from_scale_rotation_translation(
                    Vec3::splat(0.52),
                    Quat::IDENTITY,
                    tip,
                ),
                instance: Some(Instance::new(orb_mesh, Some(emit_mat))),
                components: [(EMITTER.into(), true.into())].into(),
                ..Default::default()
            });
            w.spawn(Entity {
                name: format!("Obelisk point light {ring}-{k}"),
                local: Mat4::from_translation(tip + Vec3::Y * 0.35),
                light: Some(Light::point(light_rgb, intensity, 22.0)),
                ..Default::default()
            });
        }
    }

    let dragon_raw = dragon_mesh()?;
    let (d_min, d_max) = dragon_raw.positions.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), &p| (lo.min(Vec3::from(p)), hi.max(Vec3::from(p))),
    );
    let dragon_scale = 4.2 / (d_max.y - d_min.y).max(0.01);
    let dragon_base_pivot = Vec3::new(
        (d_min.x + d_max.x) * 0.5,
        d_min.y,
        (d_min.z + d_max.z) * 0.5,
    );
    let dragon_id = w.spawn(Entity {
        name: "Stanford Dragon Guardian geometry".into(),
        mesh: Some(Arc::new(dragon_raw)),
        ..Default::default()
    });
    meshes_to_cluster.insert(dragon_id);

    let pedestal_mesh = w.spawn(Entity {
        name: "Dragon guardian pedestal mesh".into(),
        mesh: Some(Arc::new(build_stepped_pedestal())),
        ..Default::default()
    });
    meshes_to_cluster.insert(pedestal_mesh);

    for i in 0..8usize {
        let angle = TAU * i as f32 / 8.0 + TAU / 16.0;
        let (s, c) = angle.sin_cos();
        let pos = Vec3::new(c * 24.5, 0.0, s * 24.5);
        w.spawn(Entity {
            name: format!("Dragon guardian pedestal {i}"),
            local: Mat4::from_rotation_translation(Quat::from_rotation_y(-angle), pos),
            instance: Some(Instance::new(pedestal_mesh, Some(mats.monument_pbr))),
            ..Default::default()
        });
        spawn_static_box(
            w,
            "Dragon pedestal collider",
            pos + Vec3::Y * 0.85,
            Vec3::new(1.5, 0.85, 1.5),
        )?;

        let dragon_rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 - angle);
        let dragon_pos = pos + Vec3::Y * 1.68 - dragon_rot * (dragon_base_pivot * dragon_scale);
        w.spawn(Entity {
            name: format!("Citadel Dragon Guardian {i}"),
            local: Mat4::from_scale_rotation_translation(
                Vec3::splat(dragon_scale),
                dragon_rot,
                dragon_pos,
            ),
            instance: Some(Instance::new(
                dragon_id,
                Some(if !i.is_multiple_of(2) {
                    mats.dragon_jade
                } else {
                    mats.dragon_bronze
                }),
            )),
            ..Default::default()
        });
    }
    Ok(())
}

pub(super) fn attach_streaming(
    w: &mut World,
    npcs: usize,
    protos: &CitadelPrototypes,
    mats: &CitadelMaterials,
) -> Result<usize> {
    let mut regions = open_or_cook_regions(Path::new(REGIONS_DIR))?;
    if npcs > 0 {
        regions
            .contact_clocks
            .push(contact::character_clock().name.into());
    }
    let region_placements = regions.placements();
    w.regions = Some(Arc::new(regions));

    for (idx, &(sx, sz, is_toon)) in [(-7.2f32, -7.2f32, false), (7.2, 7.2, true)]
        .iter()
        .enumerate()
    {
        w.spawn(Entity {
            name: format!("Inner Sanctuary Reliquary Shrine {idx}"),
            local: Mat4::from_translation(Vec3::new(sx, 0.0, sz)),
            instance: Some(Instance::new(
                protos.shrine,
                Some(if is_toon {
                    mats.monument_toon
                } else {
                    mats.monument_pbr
                }),
            )),
            ..Default::default()
        });
        spawn_static_box(
            w,
            "Inner shrine collider",
            Vec3::new(sx, 1.4, sz),
            Vec3::new(0.75, 1.4, 0.75),
        )?;
    }

    clusters::set_region_bindings(
        w,
        &[
            RegionClusterBinding {
                tag: STREAM_MESH_TAG_BASE,
                mesh: protos.shrine,
                material: mats.monument_pbr,
            },
            RegionClusterBinding {
                tag: STREAM_MESH_TAG_BASE + 1,
                mesh: protos.obelisk,
                material: mats.monument_pbr,
            },
            RegionClusterBinding {
                tag: STREAM_MESH_TAG_BASE + 2,
                mesh: protos.shrine,
                material: mats.monument_toon,
            },
            RegionClusterBinding {
                tag: STREAM_MESH_TAG_BASE + 3,
                mesh: protos.obelisk,
                material: mats.monument_toon,
            },
            RegionClusterBinding {
                tag: STREAM_MESH_TAG_BASE + 4,
                mesh: protos.spire,
                material: mats.monument_pbr,
            },
            RegionClusterBinding {
                tag: STREAM_MESH_TAG_BASE + 5,
                mesh: protos.banyan_canopy,
                material: mats.banyan_foliage,
            },
            RegionClusterBinding {
                tag: STREAM_MESH_TAG_BASE + 6,
                mesh: protos.pine_canopy,
                material: mats.pine_foliage,
            },
            RegionClusterBinding {
                tag: STREAM_MESH_TAG_BASE + 7,
                mesh: protos.fern,
                material: mats.fern_foliage,
            },
        ],
    )?;
    clusters::set_stream_budget(
        w,
        StreamBudgetConfig {
            requests: 64,
            upload_pages: 48,
            in_flight: 64,
            pool_pages: 1024,
            cache_frames: 30,
        },
    )?;
    Ok(region_placements)
}

pub(super) fn spawn_static_box(
    w: &mut World,
    name: &str,
    center: Vec3,
    half_extents: Vec3,
) -> Result<Id> {
    let id = w.spawn(Entity {
        name: name.into(),
        local: Mat4::from_translation(center),
        ..Default::default()
    });
    w.set_motion_policy(id, MotionPolicy::STATIC)?;
    w.set_box_collider(
        id,
        BoxCollider {
            half_extents,
            ..Default::default()
        },
    )?;
    Ok(id)
}
