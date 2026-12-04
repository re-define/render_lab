//! Perpetual kinetic cascade plazas (`LinearBody` + `AngularBody` + `Spring` + `Turntable`
//! plus automatic crest recycler), 871k-tri Cluster-LOD Stanford Dragon Guardians, 11-bone
//! GPU-skinned Shrine Wardens, and 24 keyframe-animated highland windmills.
use super::{Settings, terrain};
use crate::{
    assets::{
        citadel::build_stepped_pedestal,
        primitives::{self, model, spawn_dragon_clod, spawn_material, spawn_mesh, taper},
    },
    engine::{
        Schedule,
        SimulationData::{Component, LocalTransformsById},
        SimulationSystem, SystemAccess, SystemContext, SystemOrder, TransformBindings,
        TransformTargets,
    },
    experiments::windward::residents::worker_rig,
    movement::linear::{CLOCK as LINEAR_CLOCK, LINEAR_BODY, LinearBody},
    physics::{ANGULAR_BODY, AngularBody, BoxCollider, Capsule, Spring},
    scene::{
        Entity, GiHitMaterial, GiTexture, Id, Instance, Interpolation, Light, LightKind, Material,
        MotionPolicy, ORDINARY, Shading, Track, TrackValues, World,
        regions::{CELL, LOCAL_SIMULATION},
    },
};
use anyhow::{Context, Result};
use glam::{EulerRot, Mat4, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::{f32::consts::TAU, sync::Arc};

pub(super) const CASCADE_SPAWN: &str = "lab.highlands.cascade_spawn";
pub(super) const WARDEN: &str = "lab.highlands.warden";

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(super) struct CascadeSpawn {
    origin: Vec3,
    floor_y: f32,
    initial_velocity: Vec3,
    initial_angular_momentum: Vec3,
    calm_s: f32,
}

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(super) struct Warden {
    travelled: f32,
    limit_m: f32,
    direction: f32,
    speed_m_s: f32,
    stride_m: f32,
    phase: f32,
    palette: Id,
}

pub(super) fn rebase_cascade(w: &mut World, id: Id, shift: Vec3) -> Result<()> {
    if let Some(spawn) = w.typed_component::<CascadeSpawn>(id, CASCADE_SPAWN)? {
        let mut s = *spawn;
        s.origin -= shift;
        s.floor_y -= shift.y;
        w.set_typed_component(id, CASCADE_SPAWN, s);
    }
    Ok(())
}

pub(super) fn restore_components(w: &mut World) -> Result<()> {
    w.hydrate_components::<CascadeSpawn>(CASCADE_SPAWN)?;
    w.hydrate_components::<Warden>(WARDEN)?;
    w.register_region_rebase(rebase_cascade);
    Ok(())
}

pub(super) fn install(schedule: &mut Schedule) -> Result<()> {
    let linear_domain = crate::config::simulation::movement().clock(LINEAR_CLOCK);
    schedule.add_fixed_system(linear_domain, Arc::new(CascadeRecycler))?;
    schedule.add_fixed_system(
        crate::movement::character::control::clock(),
        Arc::new(WardenGait),
    )
}

struct CascadeRecycler;
impl SimulationSystem for CascadeRecycler {
    fn order(&self) -> SystemOrder {
        SystemOrder {
            key: Some(CASCADE_SPAWN),
            after: &[LINEAR_BODY],
        }
    }
    fn access(&self) -> SystemAccess {
        SystemAccess {
            name: "Recycle highland kinetic cascades",
            reads: &[
                Component(CASCADE_SPAWN),
                Component(LINEAR_BODY),
                Component(ANGULAR_BODY),
                LocalTransformsById,
            ],
            writes: &[
                Component(CASCADE_SPAWN),
                Component(LINEAR_BODY),
                Component(ANGULAR_BODY),
                LocalTransformsById,
            ],
        }
    }
    fn transform_targets(&self, b: &TransformBindings<'_>) -> Result<TransformTargets> {
        let ids = b.component_owners(CASCADE_SPAWN)?.to_vec();
        Ok(TransformTargets {
            reads: ids.clone(),
            writes: ids,
        })
    }
    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        if dt <= 0. {
            return Ok(());
        }
        for &id in cx.component_owners(CASCADE_SPAWN)? {
            let mut spawn = *cx
                .component::<CascadeSpawn>(id, CASCADE_SPAWN)?
                .context("missing cascade spawn")?;
            let local = cx.local(id)?.context("missing cascade transform")?;
            let mut body = *cx
                .component::<LinearBody>(id, LINEAR_BODY)?
                .context("missing cascade linear body")?;
            let pos = local.w_axis.truncate();
            let speed = (body.momentum / body.mass.max(1e-3)).length();
            let prev_calm = spawn.calm_s;
            if speed < 0.42 {
                spawn.calm_s += dt;
            } else {
                spawn.calm_s = 0.;
            }
            let escaped =
                pos.y < spawn.floor_y - 2.5 || (pos - spawn.origin).length_squared() > 28. * 28.;
            if spawn.calm_s >= 1.35 || escaped {
                spawn.calm_s = 0.;
                body.momentum = body.mass * spawn.initial_velocity;
                body.support = None;
                let (scale, rot, _) = local.to_scale_rotation_translation();
                cx.set_pose([(
                    id,
                    Mat4::from_scale_rotation_translation(scale, rot, spawn.origin),
                )])?;
                cx.set_bound_state(id, LINEAR_BODY, body)?;
                if let Some(ang) = cx.component::<AngularBody>(id, ANGULAR_BODY)? {
                    let mut next_ang = *ang;
                    next_ang.momentum = spawn.initial_angular_momentum;
                    cx.set_bound_state(id, ANGULAR_BODY, next_ang)?;
                }
                cx.set_bound_state(id, CASCADE_SPAWN, spawn)?;
            } else if (spawn.calm_s - prev_calm).abs() > 1e-6 {
                cx.set_bound_state(id, CASCADE_SPAWN, spawn)?;
            }
        }
        Ok(())
    }
}

struct WardenGait;
impl SimulationSystem for WardenGait {
    fn order(&self) -> SystemOrder {
        SystemOrder {
            key: Some(WARDEN),
            after: &[],
        }
    }
    fn access(&self) -> SystemAccess {
        SystemAccess {
            name: "Highland shrine warden gait",
            reads: &[
                Component(WARDEN),
                Component(worker_rig::RIG),
                LocalTransformsById,
            ],
            writes: &[Component(WARDEN), LocalTransformsById],
        }
    }
    fn transform_targets(&self, b: &TransformBindings<'_>) -> Result<TransformTargets> {
        let wardens = b.component_owners(WARDEN)?.to_vec();
        let mut writes = wardens.clone();
        for &rig in b.component_owners(worker_rig::RIG)? {
            writes.push(rig);
            let joints = b
                .world()
                .typed_component::<Vec<Id>>(rig, worker_rig::RIG)?
                .context("missing warden rig")?;
            writes.extend(joints.iter().copied());
        }
        Ok(TransformTargets {
            reads: wardens,
            writes,
        })
    }
    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        for &id in cx.component_owners(WARDEN)? {
            let mut w = *cx
                .component::<Warden>(id, WARDEN)?
                .context("missing warden state")?;
            let joints = cx
                .component::<Vec<Id>>(w.palette, worker_rig::RIG)?
                .context("missing warden bones")?;
            let root = cx.local(id)?.context("missing warden transform")?;
            let dx = w.direction * w.speed_m_s * dt;
            w.travelled += dx;
            if w.travelled >= w.limit_m {
                w.direction = -1.;
            } else if w.travelled <= -w.limit_m {
                w.direction = 1.;
            }
            w.phase = (w.phase + dx.abs() / w.stride_m).fract();
            let mut pos = root.w_axis.truncate();
            pos.x += dx;
            pos.y = terrain::height(pos.x, pos.z).max(0.0) + 0.02;
            let yaw = if w.direction > 0. {
                0.
            } else {
                std::f32::consts::PI
            };
            let next_root = Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), pos);
            cx.set_pose([(id, next_root)])?;
            worker_rig::pose(
                cx,
                w.palette,
                &joints,
                next_root,
                w.phase,
                if dt > 0. { 1. } else { 0. },
            )?;
            cx.set_bound_state(id, WARDEN, w)?;
        }
        Ok(())
    }
}

struct KineticMats {
    gold: Id,
    chrome: Id,
    porphyry: Id,
    bronze: Id,
    jade: Id,
    sapphire: Id,
    sail: Id,
}

fn spawn_kinetic_materials(w: &mut World) -> KineticMats {
    let mut make = |name: &str, shading: Shading, rgb: [f32; 3], metallic: f32, roughness: f32| {
        w.spawn(Entity {
            name: name.into(),
            material: Some(Material {
                shading,
                base_color: [rgb[0], rgb[1], rgb[2], 1.],
                metallic,
                roughness,
                gi_hit: GiHitMaterial {
                    reflectance: Some(rgb),
                    texture: GiTexture::Constant,
                    ..Default::default()
                },
                ..Default::default()
            }),
            ..Default::default()
        })
    };
    KineticMats {
        gold: make(
            "Highland gilded sphere",
            Shading::Pbr,
            [0.95, 0.75, 0.28],
            0.92,
            0.16,
        ),
        chrome: make(
            "Highland mirror steel",
            Shading::Pbr,
            [0.85, 0.88, 0.93],
            0.95,
            0.13,
        ),
        porphyry: make(
            "Highland porphyry chute",
            Shading::Pbr,
            [0.46, 0.19, 0.17],
            0.06,
            0.56,
        ),
        bronze: make(
            "Highland antique bronze",
            Shading::Pbr,
            [0.44, 0.30, 0.16],
            0.88,
            0.28,
        ),
        jade: make(
            "Highland imperial jade",
            Shading::Toon,
            [0.14, 0.68, 0.48],
            0.08,
            0.26,
        ),
        sapphire: make(
            "Highland cobalt sapphire",
            Shading::Toon,
            [0.18, 0.44, 0.89],
            0.12,
            0.24,
        ),
        sail: spawn_material(w, "Windmill linen canvas", [0.93, 0.86, 0.70], 0.02, 0.72),
    }
}

pub(super) fn spawn_all(
    w: &mut World,
    cfg: &Settings,
    plaza_stone: Id,
    monument_pbr: Id,
) -> Result<Vec<Id>> {
    w.register_region_rebase(rebase_cascade);
    let mats = spawn_kinetic_materials(w);
    let mut ordinary_to_cluster = Vec::new();

    let cube_raw = primitives::cube();
    let cube_edges = cube_raw.edges();
    let unit_box = w.spawn(Entity {
        name: "Highland kinetic box".into(),
        mesh: Some(Arc::new(cube_raw)),
        topology: Some(Arc::new(cube_edges)),
        components: [(ORDINARY.into(), true.into())].into(),
        ..Default::default()
    });
    let unit_sphere = w.spawn(Entity {
        name: "Highland kinetic sphere".into(),
        mesh: Some(Arc::new(primitives::sphere(26, 16))),
        components: [(ORDINARY.into(), true.into())].into(),
        ..Default::default()
    });

    // 1. Cooked 871k-triangle Cluster-LOD Stanford Dragon Guardians on stepped pedestals.
    let (dragon_mesh_id, dragon_scale, dragon_pivot) =
        spawn_dragon_clod(w, "Highland Dragon Guardian")?;
    let pedestal_mesh = spawn_mesh(w, "Highland Dragon pedestal", build_stepped_pedestal());
    ordinary_to_cluster.push(pedestal_mesh);

    let spawn_dragon_pair =
        |w: &mut World, center: Vec2, base_y: f32, z_offset: f32, face_north: bool| -> Result<()> {
            for (side_i, sx) in [-6.8f32, 6.8].into_iter().enumerate() {
                let pos = Vec3::new(center.x + sx, base_y, center.y + z_offset);
                let yaw = if face_north { 0. } else { std::f32::consts::PI };
                w.spawn(Entity {
                    name: "Dragon guardian pedestal".into(),
                    local: Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), pos),
                    instance: Some(Instance::new(pedestal_mesh, Some(monument_pbr))),
                    ..Default::default()
                });
                let col = w.spawn(Entity {
                    name: "Dragon pedestal collider".into(),
                    local: Mat4::from_translation(pos + Vec3::Y * 0.85),
                    ..Default::default()
                });
                w.set_motion_policy(col, MotionPolicy::FIXED_COLLIDER)?;
                w.set_box_collider(
                    col,
                    BoxCollider {
                        half_extents: Vec3::new(1.5, 0.85, 1.5),
                        ..Default::default()
                    },
                )?;
                let d_rot = Quat::from_rotation_y(yaw + if side_i == 0 { 0.32 } else { -0.32 });
                let d_pos = pos + Vec3::Y * 1.68 - d_rot * (dragon_pivot * dragon_scale);
                w.spawn(Entity {
                    name: "Stanford Dragon Guardian".into(),
                    local: Mat4::from_scale_rotation_translation(
                        Vec3::splat(dragon_scale),
                        d_rot,
                        d_pos,
                    ),
                    instance: Some(Instance::new(
                        dragon_mesh_id,
                        Some(if side_i == 0 { mats.bronze } else { mats.jade }),
                    )),
                    ..Default::default()
                });
            }
            Ok(())
        };

    // Flanking every Foothill Sanctuary Temple entrance + the two Roadside Grand Plazas.
    let max_x = cfg.length_cells as f32 * CELL - 64.;
    let temple_count = ((max_x - 320.) / 640.).floor() as i32 + 1;
    for k in 0..temple_count.max(0) {
        let site = terrain::temple_site(k);
        if site.x < max_x {
            spawn_dragon_pair(w, site, terrain::TEMPLE_HEIGHT, 24.5, true)?;
            // Warm sanctuary braziers illuminating the temple spires and dragons.
            w.spawn(Entity {
                name: format!("Sanctuary amber light {k}"),
                local: Mat4::from_translation(Vec3::new(
                    site.x,
                    terrain::TEMPLE_HEIGHT + 5.5,
                    site.y + 8.,
                )),
                light: Some(Light {
                    kind: LightKind::Point { range: 28. },
                    color: [1.0, 0.68, 0.28],
                    intensity: 32.0,
                    ..Light::directional([1., 1., 1.], 1.)
                }),
                ..Default::default()
            });
        }
    }

    // 2. Kinetic Cascade Plazas (northern meadow sites + 2 roadside showcase plazas).
    let mut plazas = vec![
        (Vec2::new(780., 42.), -1.0f32),
        (Vec2::new(3960., 42.), -1.0),
    ];
    let plaza_count = ((max_x - 600.) / 1150.).floor() as i32 + 1;
    for k in 0..plaza_count.max(0) {
        let p = terrain::plaza_site(k);
        if p.x < max_x {
            plazas.push((p, -1.0));
        }
    }
    for (p_idx, &(center, dir_z)) in plazas.iter().enumerate() {
        let base_y = terrain::height(center.x, center.y).max(-0.15);
        spawn_kinetic_plaza(
            w,
            p_idx,
            center,
            base_y,
            dir_z,
            unit_box,
            unit_sphere,
            plaza_stone,
            &mats,
        )?;
        if p_idx < 2 {
            spawn_dragon_pair(w, center, base_y + 0.15, -14.5, false)?;
        }
    }

    // 3. Eight 11-bone GPU-skinned Shrine Wardens patrolling key highway plazas & gates.
    let warden_mesh =
        crate::render::clusters::archive::load(std::path::Path::new(super::scans::WARDEN))?
            .spawn_archived(w, "Shrine warden clustered skin", super::scans::WARDEN);
    let warden_mat = worker_rig::workwear_material(w);
    for (w_idx, &(wx, wz, limit_m)) in [
        (615.0f32, 11.2f32, 16.0f32),
        (775.0, 20.8, 18.0),
        (1410.0, 11.2, 16.0),
        (2050.0, 20.8, 16.0),
        (2875.0, 11.2, 18.0),
        (3440.0, 20.8, 16.0),
        (3955.0, 11.2, 18.0),
        (4035.0, 20.8, 16.0),
    ]
    .iter()
    .enumerate()
    {
        if wx >= max_x {
            continue;
        }
        let skin = worker_rig::skeleton(w);
        let start_pos = Vec3::new(wx, 0.04, wz);
        let dir = if w_idx % 2 == 0 { 1.0 } else { -1.0 };
        let speed = 1.85;
        let warden = Warden {
            travelled: 0.,
            limit_m,
            direction: dir,
            speed_m_s: speed,
            stride_m: 1.36,
            phase: (w_idx as f32 * 0.23).fract(),
            palette: skin,
        };
        let yaw = if dir > 0. { 0. } else { std::f32::consts::PI };
        let entity_id = w.spawn(Entity {
            name: format!("Highland shrine warden {w_idx}"),
            local: Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), start_pos),
            instance: Some(Instance::new(warden_mesh, Some(warden_mat))),
            skin_binding: Some(skin),
            ..Default::default()
        });
        w.set_motion_policy(entity_id, MotionPolicy::KINEMATIC)?;
        w.set_typed_component(entity_id, WARDEN, warden);
    }

    // 4. Twenty-four Keyframe-Animated Highland Windmills along breezy ridges & village overlooks.
    let tower_mesh = spawn_mesh(w, "Highland windmill masonry tower", taper(0.56));
    let cap_mesh = spawn_mesh(w, "Highland windmill conical cap", taper(0.08));
    ordinary_to_cluster.extend([tower_mesh, cap_mesh]);
    for m_idx in 0..24u32 {
        let wx = 340.0 + m_idx as f32 * 315.0;
        if wx >= max_x {
            break;
        }
        let north = m_idx % 2 == 0;
        let mut wz = if north {
            68.0 + (m_idx % 3) as f32 * 28.0
        } else {
            -52.0 - (m_idx % 3) as f32 * 26.0
        };
        while terrain::in_lake(wx, wz, 34.) || terrain::height(wx, wz) < terrain::WATER_Y + 3.0 {
            wz += if north { 42.0 } else { -42.0 };
        }
        let wy = terrain::height(wx, wz);
        let yaw = if north {
            -0.25
        } else {
            std::f32::consts::PI + 0.25
        };
        let base_rot = Quat::from_rotation_y(yaw);
        w.spawn(Entity {
            name: format!("Highland windmill tower {m_idx}"),
            local: Mat4::from_scale_rotation_translation(
                Vec3::new(5.2, 11.5, 5.2),
                base_rot,
                Vec3::new(wx, wy + 5.4, wz),
            ),
            instance: Some(Instance::new(tower_mesh, Some(monument_pbr))),
            ..Default::default()
        });
        w.spawn(Entity {
            name: format!("Highland windmill cap {m_idx}"),
            local: Mat4::from_scale_rotation_translation(
                Vec3::new(5.8, 2.8, 5.8),
                base_rot,
                Vec3::new(wx, wy + 12.4, wz),
            ),
            instance: Some(Instance::new(cap_mesh, Some(mats.porphyry))),
            ..Default::default()
        });
        let hub_offset = base_rot * Vec3::new(0., 10.6, 2.95);
        let hub = w.spawn(Entity {
            name: format!("Highland windmill hub {m_idx}"),
            local: Mat4::from_rotation_translation(base_rot, Vec3::new(wx, wy, wz) + hub_offset),
            ..Default::default()
        });
        for blade in 0..4u32 {
            let a = blade as f32 * std::f32::consts::FRAC_PI_2;
            let b_rot = Mat4::from_quat(Quat::from_rotation_z(a));
            w.spawn(Entity {
                name: "Windmill spar".into(),
                parent: Some(hub),
                local: b_rot * model(Vec3::new(0., 3.6, 0.), Vec3::new(0.22, 7.2, 0.18)),
                instance: Some(Instance::new(unit_box, Some(mats.bronze))),
                ..Default::default()
            });
            w.spawn(Entity {
                name: "Windmill canvas sail".into(),
                parent: Some(hub),
                local: b_rot
                    * Mat4::from_scale_rotation_translation(
                        Vec3::new(1.35, 5.6, 0.08),
                        Quat::from_rotation_y(0.18),
                        Vec3::new(0.72, 4.1, 0.06),
                    ),
                instance: Some(Instance::new(unit_box, Some(mats.sail))),
                ..Default::default()
            });
        }
        let period = 5.2 + (m_idx % 5) as f32 * 0.85;
        let phase0 = (m_idx as f32 * 0.37) * TAU;
        let times = (0..=4).map(|i| period * i as f32 / 4.).collect();
        let values = (0..=4)
            .map(|i| {
                (base_rot * Quat::from_rotation_z(phase0 + i as f32 * std::f32::consts::FRAC_PI_2))
                    .to_array()
            })
            .collect();
        let clip = w.spawn(Entity {
            name: format!("Highland windmill spin {m_idx}"),
            animation: Some(Arc::new(vec![Track {
                target: hub,
                times,
                values: TrackValues::Rotation(values),
                interpolation: Interpolation::Linear,
            }])),
            ..Default::default()
        });
        crate::animation::playback::attach(w, &[clip])?;
    }

    Ok(ordinary_to_cluster)
}

#[allow(clippy::too_many_arguments)]
fn spawn_kinetic_plaza(
    w: &mut World,
    idx: usize,
    center: Vec2,
    base_y: f32,
    dir_z: f32,
    unit_box: Id,
    unit_sphere: Id,
    plaza_stone: Id,
    mats: &KineticMats,
) -> Result<()> {
    // Flat carved stone terrace pad.
    let deck = w.spawn(Entity {
        name: format!("Kinetic plaza terrace {idx}"),
        local: model(
            Vec3::new(center.x, base_y - 0.35, center.y),
            Vec3::new(30., 1.0, 30.),
        ),
        instance: Some(Instance::new(unit_box, Some(plaza_stone))),
        components: [(
            crate::render::lighting::shadows::RECEIVER_ONLY.into(),
            true.into(),
        )]
        .into(),
        ..Default::default()
    });
    w.set_motion_policy(deck, MotionPolicy::FIXED_COLLIDER)?;
    w.set_box_collider(deck, BoxCollider::default())?;

    let floor_y = base_y + 0.15;

    // Two rotating Gilded-Bronze Turntable Astrolabe Carousels flanking the chute!
    for (side_i, sx) in [-9.2f32, 9.2].into_iter().enumerate() {
        let omega = if (idx + side_i).is_multiple_of(2) {
            0.55
        } else {
            -0.55
        };
        let disc = w.spawn(Entity {
            name: format!("Kinetic plaza carousel {idx}-{side_i}"),
            local: Mat4::from_scale_rotation_translation(
                Vec3::new(5.8, 0.36, 5.8),
                Quat::from_rotation_y(idx as f32 * 0.5),
                Vec3::new(center.x + sx, floor_y - 0.08, center.y - dir_z * 2.5),
            ),
            instance: Some(Instance::new(unit_box, Some(mats.bronze))),
            ..Default::default()
        });
        w.set_motion_policy(disc, MotionPolicy::MOVING_COLLIDER)?;
        w.set_box_collider(disc, BoxCollider::default())?;
        w.set_turntable(disc, omega)?;

        // Overhead spinning armillary ring above each carousel.
        let ring = w.spawn(Entity {
            name: format!("Kinetic armillary bar {idx}-{side_i}"),
            local: Mat4::from_scale_rotation_translation(
                Vec3::new(4.6, 0.22, 0.42),
                Quat::from_rotation_y(side_i as f32),
                Vec3::new(center.x + sx, floor_y + 4.4, center.y - dir_z * 2.5),
            ),
            instance: Some(Instance::new(unit_box, Some(mats.gold))),
            ..Default::default()
        });
        w.set_motion_policy(ring, MotionPolicy::MOVING_COLLIDER)?;
        w.set_box_collider(ring, BoxCollider::default())?;
        w.set_turntable(ring, -omega * 1.6)?;
    }

    // Four-step porphyry cascade chute + curbs + catch basin + 4 reactive Spring trampolines.
    let start_z = center.y - dir_z * 9.8;
    for step in 0..4 {
        let z = start_z + dir_z * (step as f32 * 3.0);
        let y = floor_y + 4.5 - step as f32 * 1.02;
        let tilt = Quat::from_rotation_x(dir_z * 0.22);
        let ramp = w.spawn(Entity {
            name: format!("Highland chute {idx} ramp {step}"),
            local: Mat4::from_scale_rotation_translation(
                Vec3::new(4.0, 0.34, 3.1),
                tilt,
                Vec3::new(center.x, y, z),
            ),
            instance: Some(Instance::new(unit_box, Some(mats.porphyry))),
            ..Default::default()
        });
        w.set_motion_policy(ramp, MotionPolicy::FIXED_COLLIDER)?;
        w.set_box_collider(ramp, BoxCollider::default())?;
        for side in [-1.0f32, 1.0] {
            let curb = w.spawn(Entity {
                name: format!("Highland chute {idx} curb"),
                local: Mat4::from_scale_rotation_translation(
                    Vec3::new(0.28, 0.95, 3.1),
                    tilt,
                    Vec3::new(center.x + side * 2.1, y + 0.42, z),
                ),
                instance: Some(Instance::new(unit_box, Some(mats.bronze))),
                ..Default::default()
            });
            w.set_motion_policy(curb, MotionPolicy::FIXED_COLLIDER)?;
            w.set_box_collider(curb, BoxCollider::default())?;
        }
    }

    let basin_z = start_z + dir_z * 13.8;
    let basin = w.spawn(Entity {
        name: format!("Highland catch basin {idx}"),
        local: model(
            Vec3::new(center.x, floor_y + 0.06, basin_z),
            Vec3::new(5.6, 0.24, 6.2),
        ),
        instance: Some(Instance::new(unit_box, Some(mats.porphyry))),
        ..Default::default()
    });
    w.set_motion_policy(basin, MotionPolicy::FIXED_COLLIDER)?;
    w.set_box_collider(basin, BoxCollider::default())?;

    let bumper = w.spawn(Entity {
        name: format!("Highland basin bumper {idx}"),
        local: model(
            Vec3::new(center.x, floor_y + 0.78, basin_z + dir_z * 3.1),
            Vec3::new(5.6, 1.45, 0.38),
        ),
        instance: Some(Instance::new(unit_box, Some(mats.bronze))),
        ..Default::default()
    });
    w.set_motion_policy(bumper, MotionPolicy::FIXED_COLLIDER)?;
    w.set_box_collider(bumper, BoxCollider::default())?;

    for pad in 0..4 {
        let px = center.x + ((pad % 2) as f32 - 0.5) * 2.3;
        let pz = basin_z + ((pad / 2) as f32 - 0.5) * 2.4;
        let rest_y = floor_y + 0.34;
        let plate = w.spawn(Entity {
            name: format!("Highland spring pad {idx}-{pad}"),
            local: model(Vec3::new(px, rest_y, pz), Vec3::new(2.0, 0.14, 2.15)),
            instance: Some(Instance::new(
                unit_box,
                Some(if pad % 2 == 0 { mats.gold } else { mats.jade }),
            )),
            ..Default::default()
        });
        w.set_motion_policy(plate, MotionPolicy::DYNAMIC)?;
        w.set_box_collider(plate, BoxCollider::default())?;
        w.set_spring(
            plate,
            Spring {
                rest_y,
                velocity: 0.,
                mass: 18.,
                stiffness: 9400.,
                damping: 410.,
                min_travel: -0.09,
                max_travel: 0.05,
            },
        )?;
    }

    // 18 Dynamic Rigid Bodies per plaza (162 total!) staggered along the chute crest with auto-recycling.
    let gravity = crate::config::simulation::physics().gravity_m_s2;
    for k in 0..18u32 {
        let lane_x = center.x + ((k % 3) as f32 - 1.0) * 1.02;
        let drop_z = start_z + dir_z * ((k % 3) as f32 * 0.75 - 0.35);
        let drop_y = floor_y + 6.0 + k as f32 * 1.22;
        let origin = Vec3::new(lane_x, drop_y, drop_z);
        let radius = 0.30 + 0.04 * (k % 3) as f32;
        let is_sphere = k % 2 == 0;
        let is_toon = k % 4 >= 2;
        let mat = match (is_sphere, is_toon) {
            (true, false) => mats.gold,
            (false, false) => mats.chrome,
            (true, true) => mats.jade,
            (false, true) => mats.sapphire,
        };
        let scale = if is_sphere {
            Vec3::splat(radius * 2.0)
        } else {
            Vec3::new(radius * 2.2, radius * 1.4, radius * 1.8)
        };
        let rot = Quat::from_euler(
            EulerRot::XYZ,
            k as f32 * 0.41,
            k as f32 * 0.67,
            k as f32 * 0.29,
        )
        .normalize();
        let mass = 6.5 + (k % 5) as f32 * 4.5;
        let v0 = Vec3::new(0.32 * (k as f32 * TAU * 0.19).sin(), 0., dir_z * 1.55);
        let inertia = if is_sphere {
            Vec3::splat(0.4 * mass * radius * radius)
        } else {
            (mass / 12.0)
                * Vec3::new(
                    scale.y * scale.y + scale.z * scale.z,
                    scale.x * scale.x + scale.z * scale.z,
                    scale.x * scale.x + scale.y * scale.y,
                )
        };
        let omega = Vec3::new(3.2 * dir_z, 1.9, 2.4 * (k as f32 * 0.8).cos());
        let ang_momentum = rot * (inertia * (rot.conjugate() * omega));

        let body_id = w.spawn(Entity {
            name: format!("Highland cascade body {idx}-{k}"),
            local: Mat4::from_scale_rotation_translation(scale, rot, origin),
            instance: Some(Instance::new(
                if is_sphere { unit_sphere } else { unit_box },
                Some(mat),
            )),
            components: [(LOCAL_SIMULATION.into(), true.into())].into(),
            ..Default::default()
        });
        w.set_motion_policy(body_id, MotionPolicy::DYNAMIC)?;
        w.set_capsule_collider(
            body_id,
            Capsule {
                radius,
                height: 2.0 * radius + 0.02,
                mask: u32::MAX,
            },
        )?;
        w.set_linear_body(
            body_id,
            LinearBody {
                mass,
                momentum: mass * v0,
                target_velocity: Vec3::ZERO,
                acceleration: Vec3::NEG_Y * gravity,
                restitution: 0.74 + 0.03 * (k % 3) as f32,
                support: None,
            },
        )?;
        w.set_angular_body(
            body_id,
            AngularBody {
                inertia,
                momentum: ang_momentum,
                torque: Vec3::ZERO,
            },
        )?;
        w.set_typed_component(
            body_id,
            CASCADE_SPAWN,
            CascadeSpawn {
                origin,
                floor_y,
                initial_velocity: v0,
                initial_angular_momentum: ang_momentum,
                calm_s: 0.,
            },
        );
    }
    Ok(())
}
