//! Monument placement, Dragon guardians, static colliders, and unified virtual-geometry streaming setup.
use super::materials::CitadelMaterials;
use crate::{
    assets::primitives,
    experiments::citadel::assets::{
        ASTRAL_SPIRE_CLOD, BLOSSOM_FERN_CLOD, CORINTHIAN_ARCH_CLOD, IMPERIAL_PINE_CANOPY_CLOD,
        IMPERIAL_PINE_WOOD_CLOD, RELIEF_MEDALLION_CLOD, RUNIC_OBELISK_CLOD,
        SACRED_BANYAN_CANOPY_CLOD, SACRED_BANYAN_WOOD_CLOD, SANCTUARY_SHRINE_CLOD,
        build_stepped_pedestal, load_or_cook,
        streaming_assets::{
            REGIONS_DIR, STREAM_MESH_TAG_BASE, estate_ground_height, regions_with_range,
        },
    },
    experiments::motion::silver::contact,
    physics::BoxCollider,
    render::clusters::{self, RegionClusterBinding},
    scene::{EMITTER, Entity, Id, Instance, MotionPolicy, ORDINARY, World},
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
        spire: load_or_cook(ASTRAL_SPIRE_CLOD)?.spawn_archived(
            w,
            "Astral Armillary Spire",
            ASTRAL_SPIRE_CLOD,
        ),
        arch: load_or_cook(CORINTHIAN_ARCH_CLOD)?.spawn_archived(
            w,
            "Corinthian Colonnade Arch",
            CORINTHIAN_ARCH_CLOD,
        ),
        obelisk: load_or_cook(RUNIC_OBELISK_CLOD)?.spawn_archived(
            w,
            "Helical Runic Obelisk",
            RUNIC_OBELISK_CLOD,
        ),
        shrine: load_or_cook(SANCTUARY_SHRINE_CLOD)?.spawn_archived(
            w,
            "Sanctuary Sundial Shrine",
            SANCTUARY_SHRINE_CLOD,
        ),
        medallion: load_or_cook(RELIEF_MEDALLION_CLOD)?.spawn_archived(
            w,
            "Corinthian Relief Medallion",
            RELIEF_MEDALLION_CLOD,
        ),
        banyan_wood: load_or_cook(SACRED_BANYAN_WOOD_CLOD)?.spawn_archived(
            w,
            "Sacred Banyan Wood",
            SACRED_BANYAN_WOOD_CLOD,
        ),
        banyan_canopy: load_or_cook(SACRED_BANYAN_CANOPY_CLOD)?.spawn_archived(
            w,
            "Sacred Banyan Canopy",
            SACRED_BANYAN_CANOPY_CLOD,
        ),
        pine_wood: load_or_cook(IMPERIAL_PINE_WOOD_CLOD)?.spawn_archived(
            w,
            "Imperial Pine Wood",
            IMPERIAL_PINE_WOOD_CLOD,
        ),
        pine_canopy: load_or_cook(IMPERIAL_PINE_CANOPY_CLOD)?.spawn_archived(
            w,
            "Imperial Pine Canopy",
            IMPERIAL_PINE_CANOPY_CLOD,
        ),
        fern: load_or_cook(BLOSSOM_FERN_CLOD)?.spawn_archived(
            w,
            "Multi-Pinnate Blossom Fern",
            BLOSSOM_FERN_CLOD,
        ),
    })
}

pub(super) fn spawn_monuments(
    w: &mut World,
    protos: &CitadelPrototypes,
    mats: &CitadelMaterials,
    meshes_to_cluster: &mut BTreeSet<Id>,
    lights: crate::experiments::citadel::settings::Lights,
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
            let (emit_mat, light) = if warm {
                (mats.emitter_amber, lights.beacon_amber)
            } else {
                (mats.emitter_cyan, lights.beacon_cyan)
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
                light: Some(Box::new(light)),
                ..Default::default()
            });
        }
    }

    let (dragon_id, dragon_scale, dragon_base_pivot) =
        crate::experiments::shared_assets::spawn_dragon_clod(
            w,
            "Stanford Dragon Guardian geometry",
        )?;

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
    cfg: &crate::experiments::citadel::settings::Settings,
) -> Result<usize> {
    let mut regions = regions_with_range(
        Path::new(REGIONS_DIR),
        cfg.visual_radius,
        cfg.prefetch_margin,
    )?;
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

    // Prototype indices are stored in the regional directory and form the tag order on disk.
    let prototypes = [
        (protos.shrine, mats.monument_pbr),
        (protos.obelisk, mats.monument_pbr),
        (protos.shrine, mats.monument_toon),
        (protos.obelisk, mats.monument_toon),
        (protos.spire, mats.monument_pbr),
        (protos.banyan_canopy, mats.banyan_foliage),
        (protos.pine_canopy, mats.pine_foliage),
        (protos.fern, mats.fern_foliage),
    ];
    let bindings: Vec<_> = prototypes
        .into_iter()
        .enumerate()
        .map(|(index, (mesh, material))| {
            RegionClusterBinding::new(STREAM_MESH_TAG_BASE + index as u64, mesh, material)
        })
        .collect();
    clusters::set_region_bindings(w, &bindings)?;
    clusters::set_stream_budget(w, cfg.cluster_pages)?;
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
    w.set_motion_policy(id, MotionPolicy::FIXED_COLLIDER)?;
    w.set_box_collider(
        id,
        BoxCollider {
            half_extents,
            ..Default::default()
        },
    )?;
    Ok(id)
}
