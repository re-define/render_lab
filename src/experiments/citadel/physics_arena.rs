//! Dynamic rigid bodies (`LinearBody` + `AngularBody`), reactive `Spring` trampolines,
//! and kinematic `Turntable` carousels / astrolabe rings inside the Citadel arena.
use crate::{
    assets::primitives,
    movement::linear::LinearBody,
    physics::{AngularBody, BoxCollider, Capsule, Spring},
    scene::{
        Entity, GiHitMaterial, GiTexture, Id, Instance, Material, MotionPolicy, Shading, World,
    },
};
use anyhow::Result;
use glam::{Mat4, Quat, Vec3};
use std::{f32::consts::TAU, sync::Arc};

pub(super) struct PhysicsMaterials {
    pub pbr_gold: Id,
    pub pbr_chrome: Id,
    pub pbr_porphyry: Id,
    pub pbr_bronze: Id,
    pub toon_jade: Id,
    pub toon_sapphire: Id,
}

pub(super) fn spawn_physics_materials(w: &mut World) -> PhysicsMaterials {
    let mut make = |name: &str, shading: Shading, rgb: [f32; 3], metallic: f32, roughness: f32| {
        w.spawn(Entity {
            name: name.into(),
            material: Some(Material {
                shading,
                base_color: [rgb[0], rgb[1], rgb[2], 1.0],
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
    PhysicsMaterials {
        pbr_gold: make(
            "Kinetic gilded sphere",
            Shading::Pbr,
            [0.94, 0.74, 0.28],
            0.94,
            0.16,
        ),
        pbr_chrome: make(
            "Kinetic mirror steel",
            Shading::Pbr,
            [0.84, 0.87, 0.92],
            0.96,
            0.12,
        ),
        pbr_porphyry: make(
            "Chute porphyry stone",
            Shading::Pbr,
            [0.44, 0.18, 0.16],
            0.05,
            0.58,
        ),
        pbr_bronze: make(
            "Carousel antique bronze",
            Shading::Pbr,
            [0.42, 0.29, 0.16],
            0.88,
            0.30,
        ),
        toon_jade: make(
            "Toon kinetic jade",
            Shading::Toon,
            [0.15, 0.66, 0.46],
            0.08,
            0.28,
        ),
        toon_sapphire: make(
            "Toon kinetic sapphire",
            Shading::Toon,
            [0.18, 0.42, 0.88],
            0.12,
            0.24,
        ),
    }
}

/// Spawn rotating `Turntable` carousels along the plaza avenues, spinning Spire rings,
/// two stepped rigid-body cascade chutes with `Spring` trampoline pads, and 40 dynamic rigid bodies.
pub(super) fn build_physics_arena(w: &mut World, mats: &PhysicsMaterials) -> Result<()> {
    let cube_mesh = primitives::cube();
    let cube_edges = cube_mesh.edges();
    let cube = w.spawn(Entity {
        name: "Physics unit box".into(),
        mesh: Some(Arc::new(cube_mesh)),
        topology: Some(Arc::new(cube_edges)),
        components: [(crate::scene::ORDINARY.into(), true.into())].into(),
        ..Default::default()
    });
    let sphere = w.spawn(Entity {
        name: "Physics sphere".into(),
        mesh: Some(Arc::new(primitives::sphere(28, 18))),
        components: [(crate::scene::ORDINARY.into(), true.into())].into(),
        ..Default::default()
    });

    // 1. Four flush rotating Gilded-Bronze Turntable Carousels along Promenade avenues!
    // Top face at y = 0.08 m (< max_step = 0.16 m) so walking NPCs step smoothly onto spinning platforms.
    let carousel_centers = [
        (Vec3::new(13.5, -0.12, 13.5), 0.38f32),
        (Vec3::new(-13.5, -0.12, 13.5), -0.38),
        (Vec3::new(-13.5, -0.12, -13.5), 0.42),
        (Vec3::new(13.5, -0.12, -13.5), -0.42),
    ];
    for (idx, (center, omega)) in carousel_centers.into_iter().enumerate() {
        let id = w.spawn(Entity {
            name: format!("Rotating astrolabe carousel {idx}"),
            local: Mat4::from_scale_rotation_translation(
                Vec3::new(5.6, 0.40, 5.6),
                Quat::from_rotation_y(idx as f32 * 0.4),
                center,
            ),
            instance: Some(Instance::new(cube, Some(mats.pbr_bronze))),
            ..Default::default()
        });
        w.set_motion_policy(id, MotionPolicy::MOVING_COLLIDER)?;
        w.set_box_collider(
            id,
            BoxCollider {
                half_extents: Vec3::splat(0.5),
                ..Default::default()
            },
        )?;
        w.set_turntable(id, omega)?;
    }

    // 2. Two Giant Rotating Celestial Rings high on the Central Spire (`y = 9.2 m`)
    for (idx, (y, scale, omega, mat)) in [
        (9.15f32, Vec3::new(6.8, 0.18, 0.36), 0.62f32, mats.pbr_gold),
        (
            9.55f32,
            Vec3::new(0.36, 0.18, 5.4),
            -0.84f32,
            mats.toon_sapphire,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let bar = w.spawn(Entity {
            name: format!("Spire celestial turntable {idx}"),
            local: Mat4::from_scale_rotation_translation(scale, Quat::IDENTITY, Vec3::Y * y),
            instance: Some(Instance {
                outline: idx == 1,
                ..Instance::new(cube, Some(mat))
            }),
            ..Default::default()
        });
        w.set_motion_policy(bar, MotionPolicy::MOVING_COLLIDER)?;
        w.set_turntable(bar, omega)?;
    }

    // 3. Two Stepped Stone & Bronze Kinetic Cascade Chutes + 8 Reactive `Spring` Trampoline Pads
    // Placed in the NE `(x = 17.5, z = -31.8..-14.5)` and SW `(x = -17.5, z = 14.5..31.8)` quadrants,
    // cleanly separated from Dragon Guardian pedestals (`r = 24.5`), Obelisks (`r = 18.2`), and Parkour galleries.
    for (chute_idx, (base_x, dir_z)) in [(17.5f32, 1.0f32), (-17.5f32, -1.0f32)]
        .into_iter()
        .enumerate()
    {
        let start_z = -dir_z * 31.8;
        for step in 0..4 {
            let z = start_z + dir_z * (step as f32 * 3.1);
            let y = 4.6 - step as f32 * 1.05;
            let tilt = Quat::from_rotation_x(dir_z * 0.22);
            let ramp = w.spawn(Entity {
                name: format!("Kinetic chute {chute_idx} ramp {step}"),
                local: Mat4::from_scale_rotation_translation(
                    Vec3::new(3.8, 0.34, 3.2),
                    tilt,
                    Vec3::new(base_x, y, z),
                ),
                instance: Some(Instance::new(cube, Some(mats.pbr_porphyry))),
                ..Default::default()
            });
            w.set_motion_policy(ramp, MotionPolicy::FIXED_COLLIDER)?;
            w.set_box_collider(ramp, BoxCollider::default())?;

            for side in [-1.0f32, 1.0f32] {
                let wall = w.spawn(Entity {
                    name: format!("Kinetic chute {chute_idx} curb"),
                    local: Mat4::from_scale_rotation_translation(
                        Vec3::new(0.28, 0.95, 3.2),
                        tilt,
                        Vec3::new(base_x + side * 2.0, y + 0.42, z),
                    ),
                    instance: Some(Instance::new(cube, Some(mats.pbr_bronze))),
                    ..Default::default()
                });
                w.set_motion_policy(wall, MotionPolicy::FIXED_COLLIDER)?;
                w.set_box_collider(wall, BoxCollider::default())?;
            }
        }

        // Catch basin floor (`top = +0.18 m`, cleanly above `y = 0.0` plaza) + end bumper + 4 Reactive `Spring` Trampoline Pads!
        let basin_z = start_z + dir_z * 14.2;
        let basin = w.spawn(Entity {
            name: format!("Kinetic catch basin {chute_idx}"),
            local: Mat4::from_scale_rotation_translation(
                Vec3::new(5.4, 0.24, 6.2),
                Quat::IDENTITY,
                Vec3::new(base_x, 0.06, basin_z),
            ),
            instance: Some(Instance::new(cube, Some(mats.pbr_porphyry))),
            ..Default::default()
        });
        w.set_motion_policy(basin, MotionPolicy::FIXED_COLLIDER)?;
        w.set_box_collider(basin, BoxCollider::default())?;

        let end_wall = w.spawn(Entity {
            name: format!("Kinetic basin bumper {chute_idx}"),
            local: Mat4::from_scale_rotation_translation(
                Vec3::new(5.4, 1.4, 0.38),
                Quat::IDENTITY,
                Vec3::new(base_x, 0.76, basin_z + dir_z * 3.1),
            ),
            instance: Some(Instance::new(cube, Some(mats.pbr_bronze))),
            ..Default::default()
        });
        w.set_motion_policy(end_wall, MotionPolicy::FIXED_COLLIDER)?;
        w.set_box_collider(end_wall, BoxCollider::default())?;

        for pad in 0..4 {
            let px = base_x + ((pad % 2) as f32 - 0.5) * 2.2;
            let pz = basin_z + ((pad / 2) as f32 - 0.5) * 2.4;
            let rest_y = 0.34;
            let plate = w.spawn(Entity {
                name: format!("Kinetic spring pad {chute_idx}-{pad}"),
                local: Mat4::from_scale_rotation_translation(
                    Vec3::new(1.95, 0.14, 2.15),
                    Quat::IDENTITY,
                    Vec3::new(px, rest_y, pz),
                ),
                instance: Some(Instance::new(
                    cube,
                    Some(if pad % 2 == 0 {
                        mats.pbr_gold
                    } else {
                        mats.toon_jade
                    }),
                )),
                ..Default::default()
            });
            w.set_motion_policy(plate, MotionPolicy::DYNAMIC)?;
            w.set_box_collider(plate, BoxCollider::default())?;
            w.set_spring(
                plate,
                Spring {
                    rest_y,
                    velocity: 0.0,
                    mass: 18.0,
                    stiffness: 9400.0,
                    damping: 420.0,
                    min_travel: -0.08,
                    max_travel: 0.04,
                },
            )?;
        }

        // 20 Dynamic Rigid Bodies per chute (= 40 total!) staggered in height (6.2m .. 29m)
        for k in 0..20 {
            let lane_x = base_x + ((k % 3) as f32 - 1.0) * 0.95;
            let drop_z = start_z + dir_z * ((k % 4) as f32 * 0.85 - 0.4);
            let drop_y = 6.2 + k as f32 * 1.15;
            let radius = 0.28 + 0.04 * (k % 3) as f32;
            let is_sphere = k % 2 == 0;
            let is_toon = k % 4 >= 2;
            let mat = match (is_sphere, is_toon) {
                (true, false) => mats.pbr_gold,
                (false, false) => mats.pbr_chrome,
                (true, true) => mats.toon_jade,
                (false, true) => mats.toon_sapphire,
            };
            let scale = if is_sphere {
                Vec3::splat(radius * 2.0)
            } else {
                // Asymmetric cuboid so torque-free RK4 Euler integration exhibits Dzhanibekov precession!
                Vec3::new(radius * 2.2, radius * 1.4, radius * 1.8)
            };
            let rot = Quat::from_euler(
                glam::EulerRot::XYZ,
                k as f32 * 0.37,
                k as f32 * 0.61,
                k as f32 * 0.23,
            )
            .normalize();
            let mass = 6.0 + (k % 6) as f32 * 5.5;
            let body_id = w.spawn(Entity {
                name: format!("Citadel dynamic rigid body {chute_idx}-{k}"),
                local: Mat4::from_scale_rotation_translation(
                    scale,
                    rot,
                    Vec3::new(lane_x, drop_y, drop_z),
                ),
                instance: Some(Instance {
                    outline: is_toon && !is_sphere,
                    ..Instance::new(if is_sphere { sphere } else { cube }, Some(mat))
                }),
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
            let v0 = Vec3::new(0.35 * (k as f32 * TAU * 0.17).sin(), 0.0, dir_z * 1.45);
            w.set_linear_body(
                body_id,
                LinearBody {
                    mass,
                    momentum: mass * v0,
                    target_velocity: Vec3::ZERO,
                    acceleration: Vec3::NEG_Y * crate::config::simulation::physics().gravity_m_s2,
                    restitution: 0.72 + 0.03 * (k % 4) as f32,
                    support: None,
                },
            )?;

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
            let omega = Vec3::new(
                3.4 * dir_z,
                1.8 * ((k as f32) - 9.0).signum(),
                2.5 * (k as f32 * 0.9).cos(),
            );
            let ang_momentum = rot * (inertia * (rot.conjugate() * omega));
            w.set_angular_body(
                body_id,
                AngularBody {
                    inertia,
                    momentum: ang_momentum,
                    torque: Vec3::ZERO,
                },
            )?;
        }
    }

    Ok(())
}
