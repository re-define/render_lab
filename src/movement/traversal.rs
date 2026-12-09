//! Universal geometry-driven obstacle scanner classifying Vault vs Mantle opportunities
//! against any static or moving collider in `CollisionWorld`, with zero hardcoded scene coordinates.

use crate::{
    physics::{Capsule, PhysicsBackend, QueryFilter},
    scene::Id,
};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Traversal action resolved by [`scan_obstacle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraversalKind {
    /// Vault cleanly over a narrow barrier (`0.40 m .. 1.35 m` tall, finite depth, safe far landing).
    Vault,
    /// Mantle up onto an elevated ledge or platform (`0.40 m .. 2.35 m` tall, safe top headroom).
    Mantle,
}

/// Configurable geometric tolerances for [`scan_obstacle`] (all SI metres / cosines).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TraversalProbeConfig {
    pub max_reach_m: f32,
    pub min_obstacle_height_m: f32,
    pub max_vault_height_m: f32,
    pub max_vault_depth_m: f32,
    pub max_mantle_height_m: f32,
    pub vault_landing_clear_m: f32,
    pub mantle_inset_m: f32,
    pub min_facing_dot: f32,
    pub walkable_normal_y: f32,
}

impl Default for TraversalProbeConfig {
    fn default() -> Self {
        Self {
            max_reach_m: 1.45,
            min_obstacle_height_m: 0.40,
            max_vault_height_m: 1.35,
            max_vault_depth_m: 1.25,
            max_mantle_height_m: 2.35,
            vault_landing_clear_m: 0.65,
            mantle_inset_m: 0.45,
            min_facing_dot: 0.45,
            walkable_normal_y: 0.65,
        }
    }
}

/// Geometric ray sample recorded for optional 3D debug visualization.
#[derive(Clone, Copy, Debug)]
pub struct ProbeRay {
    pub origin: Vec3,
    pub end: Vec3,
    pub hit: bool,
}

/// Resolved obstacle geometry & spatial warp targets returned by [`scan_obstacle`].
#[derive(Clone, Debug)]
pub struct TraversalPlan {
    pub kind: TraversalKind,
    pub obstacle_entity: Id,
    pub obstacle_height: f32,
    pub obstacle_depth: f32,
    pub wall_hit: Vec3,
    pub wall_normal: Vec3,
    /// First warp target: obstacle top hand-plant apex (Vault) or ledge lip (Mantle).
    pub apex_target: Vec3,
    /// Final warp target: far-side landing ground (Vault) or top standing point (Mantle).
    pub land_target: Vec3,
    /// Facing rotation perpendicular into the obstacle wall (`-Z` forward convention).
    pub facing_rotation: Quat,
    /// Probe rays used to produce this decision (for 3D gizmo overlay).
    pub probe_rays: Vec<ProbeRay>,
}

/// Scan forward from `origin` (character sole in world space) along `forward` to classify
/// a valid Vault or Mantle trajectory against any [`PhysicsBackend`] (either the dedicated
/// cell-partitioned spatial acceleration or legacy `CollisionWorld`).
pub fn scan_obstacle(
    query: &(impl PhysicsBackend + ?Sized),
    actor: Id,
    capsule: Capsule,
    origin: Vec3,
    forward: Vec3,
    cfg: TraversalProbeConfig,
) -> Option<TraversalPlan> {
    let fwd = Vec3::new(forward.x, 0.0, forward.z).try_normalize()?;
    let solid_filter = QueryFilter {
        layers: capsule.mask,
        exclude: Some(actor),
        sensors: false,
        solids: true,
    };

    let mut rays = Vec::with_capacity(10);

    // 1. Probe forward at knee (0.45 m) and chest (1.05 m) heights for a blocking obstacle face.
    let mut wall = None;
    for probe_h in [0.45f32, 1.05f32] {
        let ro = origin + Vec3::Y * probe_h;
        let ray_end = ro + fwd * cfg.max_reach_m;
        let hit = query.ray_cast(ro, ray_end, solid_filter);
        let end = hit.map_or(ray_end, |h| h.point);
        rays.push(ProbeRay {
            origin: ro,
            end,
            hit: hit.is_some(),
        });
        if let Some(h) = hit
            && h.normal.y < cfg.walkable_normal_y
            && (-h.normal).dot(fwd) >= cfg.min_facing_dot
            && wall.is_none_or(|prev: crate::physics::Hit| h.fraction < prev.fraction)
        {
            wall = Some(h);
        }
    }
    let wall = wall?;

    // Align travel axis cleanly into the struck obstacle wall.
    let into_wall = Vec3::new(-wall.normal.x, 0.0, -wall.normal.z).try_normalize()?;
    let wall_xz = Vec3::new(wall.point.x, origin.y, wall.point.z);
    let yaw = (-into_wall.x).atan2(-into_wall.z);
    let facing_rotation = Quat::from_rotation_y(yaw);

    // 2. Scan downward across the obstacle top surface to measure height & thickness.
    let scan_ceiling = origin.y + cfg.max_mantle_height_m + 0.6;
    let scan_dist = cfg.max_mantle_height_m + 1.2;
    let offsets = [0.12f32, 0.32, 0.55, 0.80, 1.05, 1.32];
    let mut top_y: Option<f32> = None;
    let mut back_edge_d: Option<f32> = None;
    let mut last_top_d: f32 = 0.0;

    for &d in &offsets {
        let ro = wall_xz + into_wall * d + Vec3::Y * (scan_ceiling - origin.y);
        let ray_end = ro + Vec3::NEG_Y * scan_dist;
        let hit = query.ray_cast(ro, ray_end, solid_filter);
        let end = hit.map_or(ray_end, |h| h.point);
        rays.push(ProbeRay {
            origin: ro,
            end,
            hit: hit.is_some(),
        });
        if let Some(h) = hit
            && h.normal.y >= cfg.walkable_normal_y
        {
            let rel_h = h.point.y - origin.y;
            match top_y {
                None => {
                    if rel_h >= cfg.min_obstacle_height_m && rel_h <= cfg.max_mantle_height_m {
                        top_y = Some(h.point.y);
                        last_top_d = d;
                    } else {
                        return None;
                    }
                }
                Some(ty) => {
                    if (h.point.y - ty).abs() <= 0.22 {
                        last_top_d = d;
                    } else if h.point.y < ty - 0.25 {
                        // Crossed the back edge of the barrier!
                        back_edge_d = Some(last_top_d);
                        break;
                    }
                }
            }
        } else if top_y.is_some() {
            // Drop-off behind the obstacle.
            back_edge_d = Some(last_top_d);
            break;
        }
    }

    let top_y = top_y?;
    let obstacle_height = top_y - origin.y;
    if obstacle_height < cfg.min_obstacle_height_m || obstacle_height > cfg.max_mantle_height_m {
        return None;
    }

    // 3. Prefer Vault when height & depth fit a barrier and the far side has safe landing ground.
    if obstacle_height <= cfg.max_vault_height_m
        && let Some(depth) = back_edge_d
        && depth <= cfg.max_vault_depth_m
    {
        let land_d = depth + cfg.vault_landing_clear_m;
        let land_probe_origin = wall_xz + into_wall * land_d + Vec3::Y * (obstacle_height + 0.6);
        let land_ray_len = obstacle_height + 2.4;
        let land_ray_end = land_probe_origin + Vec3::NEG_Y * land_ray_len;
        let land_hit = query.ray_cast(land_probe_origin, land_ray_end, solid_filter);
        rays.push(ProbeRay {
            origin: land_probe_origin,
            end: land_hit.map_or(land_ray_end, |h| h.point),
            hit: land_hit.is_some(),
        });
        if let Some(lh) = land_hit
            && lh.normal.y >= cfg.walkable_normal_y
        {
            let apex_pos = Vec3::new(
                wall_xz.x + into_wall.x * (depth * 0.5).max(0.15),
                top_y,
                wall_xz.z + into_wall.z * (depth * 0.5).max(0.15),
            );
            let land_pos = Vec3::new(lh.point.x, lh.point.y, lh.point.z);

            // Verify pass-through clearance above apex AND standing clearance at landing.
            let apex_clearance_capsule = Capsule {
                radius: capsule.radius * 0.9,
                height: (capsule.height * 0.65).max(capsule.radius * 2.0),
                mask: capsule.mask,
            };
            let apex_clear = query
                .overlap_capsule(
                    apex_clearance_capsule,
                    apex_pos + Vec3::Y * 0.12,
                    solid_filter,
                )
                .is_empty();
            let land_clear = query
                .overlap_capsule(capsule, land_pos + Vec3::Y * 0.06, solid_filter)
                .is_empty();

            if apex_clear && land_clear {
                return Some(TraversalPlan {
                    kind: TraversalKind::Vault,
                    obstacle_entity: wall.entity,
                    obstacle_height,
                    obstacle_depth: depth,
                    wall_hit: wall.point,
                    wall_normal: wall.normal,
                    apex_target: apex_pos,
                    land_target: land_pos,
                    facing_rotation,
                    probe_rays: rays,
                });
            }
        }
    }

    // 4. Otherwise attempt Mantle onto the top surface if standing headroom is unobstructed.
    let stand_pos = Vec3::new(
        wall_xz.x + into_wall.x * cfg.mantle_inset_m,
        top_y,
        wall_xz.z + into_wall.z * cfg.mantle_inset_m,
    );
    let headroom_clear = query
        .overlap_capsule(capsule, stand_pos + Vec3::Y * 0.06, solid_filter)
        .is_empty();
    if !headroom_clear {
        return None;
    }

    let lip_pos = Vec3::new(
        wall_xz.x + into_wall.x * 0.10,
        top_y,
        wall_xz.z + into_wall.z * 0.10,
    );
    Some(TraversalPlan {
        kind: TraversalKind::Mantle,
        obstacle_entity: wall.entity,
        obstacle_height,
        obstacle_depth: last_top_d,
        wall_hit: wall.point,
        wall_normal: wall.normal,
        apex_target: lip_pos,
        land_target: stand_pos,
        facing_rotation,
        probe_rays: rays,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        assets::primitives,
        physics::{BoxCollider, CHARACTER_COLLISION, CollisionWorld},
        scene::{Entity, MotionPolicy, World},
        sim::Schedule,
    };
    use anyhow::Result;
    use glam::Mat4;
    use rayon::ThreadPoolBuilder;
    use std::sync::Arc;

    fn build_collision_world(world: World, _actor: Id) -> Result<Arc<CollisionWorld>> {
        let mut schedule = Schedule::default();
        let domain = crate::movement::character::control::clock();
        schedule.add_fixed_system(domain, Arc::new(crate::physics::Turntables))?;
        crate::movement::character::register_collision(
            &world,
            &mut schedule,
            domain,
            crate::movement::character::CHARACTER_BODY,
        )?;
        let mut arc = Arc::new(world);
        let pool = ThreadPoolBuilder::new().num_threads(1).build()?;
        schedule.tick(&mut arc, 1.0 / 60.0, &pool)?;
        arc.simulation_resources
            .get(CHARACTER_COLLISION)
            .and_then(|r| r.clone().downcast::<CollisionWorld>().ok())
            .ok_or_else(|| anyhow::anyhow!("missing CollisionWorld"))
    }

    fn spawn_box(world: &mut World, name: &str, center: Vec3, size: Vec3, rot: Quat) -> Result<Id> {
        let id = world.spawn(Entity {
            name: name.into(),
            local: Mat4::from_scale_rotation_translation(size, rot, center),
            ..Default::default()
        });
        world.set_motion_policy(id, MotionPolicy::FIXED_COLLIDER)?;
        world.set_box_collider(id, BoxCollider::default())?;
        Ok(id)
    }

    fn make_base_world() -> Result<(World, Id)> {
        let mut world = World::default();
        let _cube = primitives::spawn_mesh(&mut world, "cube", primitives::cube());
        spawn_box(
            &mut world,
            "floor",
            Vec3::new(0.0, -0.5, 0.0),
            Vec3::new(30.0, 1.0, 30.0),
            Quat::IDENTITY,
        )?;
        let actor = world.spawn(Entity {
            name: "actor".into(),
            local: Mat4::IDENTITY,
            ..Default::default()
        });
        world.set_motion_policy(actor, MotionPolicy::DYNAMIC)?;
        world.set_character_body(
            actor,
            crate::movement::character::CharacterBody::new(Vec3::ZERO),
        )?;
        Ok((world, actor))
    }

    #[test]
    fn scanner_classifies_thin_low_barrier_as_vault() -> Result<()> {
        let (mut world, actor) = make_base_world()?;
        spawn_box(
            &mut world,
            "vault_wall",
            Vec3::new(0.0, 0.45, -1.0),
            Vec3::new(3.0, 0.90, 0.35),
            Quat::IDENTITY,
        )?;
        let col = build_collision_world(world, actor)?;
        let plan = scan_obstacle(
            &col,
            actor,
            Capsule::default(),
            Vec3::ZERO,
            Vec3::NEG_Z,
            TraversalProbeConfig::default(),
        )
        .expect("expected Vault plan");
        assert_eq!(plan.kind, TraversalKind::Vault);
        assert!((plan.obstacle_height - 0.90).abs() < 0.05);
        assert!(
            plan.land_target.z < -1.35,
            "landing should be past barrier: {:?}",
            plan.land_target
        );
        assert!(plan.land_target.y.abs() < 0.05);
        Ok(())
    }

    #[test]
    fn scanner_classifies_tall_ledge_as_mantle() -> Result<()> {
        let (mut world, actor) = make_base_world()?;
        spawn_box(
            &mut world,
            "mantle_platform",
            Vec3::new(0.0, 0.90, -2.5),
            Vec3::new(4.0, 1.80, 3.0),
            Quat::IDENTITY,
        )?;
        let col = build_collision_world(world, actor)?;
        let plan = scan_obstacle(
            &col,
            actor,
            Capsule::default(),
            Vec3::ZERO,
            Vec3::NEG_Z,
            TraversalProbeConfig::default(),
        )
        .expect("expected Mantle plan");
        assert_eq!(plan.kind, TraversalKind::Mantle);
        assert!((plan.obstacle_height - 1.80).abs() < 0.05);
        assert!((plan.land_target.y - 1.80).abs() < 0.05);
        Ok(())
    }

    #[test]
    fn scanner_rejects_mantle_when_low_ceiling_blocks_headroom() -> Result<()> {
        let (mut world, actor) = make_base_world()?;
        spawn_box(
            &mut world,
            "ledge",
            Vec3::new(0.0, 0.80, -2.5),
            Vec3::new(4.0, 1.60, 3.0),
            Quat::IDENTITY,
        )?;
        // Ceiling only 0.8 m above the 1.6 m ledge (less than 1.45 m capsule height).
        spawn_box(
            &mut world,
            "low_ceiling",
            Vec3::new(0.0, 2.70, -2.5),
            Vec3::new(4.0, 0.60, 3.0),
            Quat::IDENTITY,
        )?;
        let col = build_collision_world(world, actor)?;
        let plan = scan_obstacle(
            &col,
            actor,
            Capsule::default(),
            Vec3::ZERO,
            Vec3::NEG_Z,
            TraversalProbeConfig::default(),
        );
        assert!(plan.is_none(), "low ceiling should reject mantle: {plan:?}");
        Ok(())
    }

    #[test]
    fn scanner_rejects_walkable_ramp() -> Result<()> {
        let (mut world, actor) = make_base_world()?;
        spawn_box(
            &mut world,
            "gentle_ramp",
            Vec3::new(0.0, 0.25, -1.5),
            Vec3::new(3.0, 0.20, 3.0),
            Quat::from_rotation_x(20f32.to_radians()),
        )?;
        let col = build_collision_world(world, actor)?;
        let plan = scan_obstacle(
            &col,
            actor,
            Capsule::default(),
            Vec3::ZERO,
            Vec3::NEG_Z,
            TraversalProbeConfig::default(),
        );
        assert!(
            plan.is_none(),
            "walkable slope must not trigger vault/mantle"
        );
        Ok(())
    }

    #[test]
    fn low_gravity_volume_quadruples_character_jump_apex_and_slows_rigid_fall() -> Result<()> {
        let measure_apex = |grav_scale: f32| -> Result<(f32, f32)> {
            let (mut world, actor) = make_base_world()?;
            let mut body = crate::movement::character::CharacterBody::new(Vec3::ZERO);
            body.jump_impulse = body.particle.mass * 5.0; // v0 = 5 m/s -> 1g apex ~1.27 m, 0.25g apex ~5.09 m
            world.set_character_body(actor, body)?;
            world.enable_character_control(actor, 4.0)?;

            let cube_body = world.spawn(Entity {
                name: "box".into(),
                local: Mat4::from_translation(Vec3::new(3.0, 5.0, 0.0)),
                ..Default::default()
            });
            world.set_motion_policy(cube_body, MotionPolicy::DYNAMIC)?;
            world.set_box_collider(cube_body, BoxCollider::default())?;
            world.set_linear_body(cube_body, crate::movement::linear::LinearBody::default())?;

            if (grav_scale - 1.0).abs() > 1e-3 {
                let zone = world.spawn(Entity {
                    name: "low_g_zone".into(),
                    local: Mat4::from_scale_rotation_translation(
                        Vec3::new(20.0, 20.0, 20.0),
                        Quat::IDENTITY,
                        Vec3::new(0.0, 8.0, 0.0),
                    ),
                    ..Default::default()
                });
                world.set_motion_policy(zone, MotionPolicy::FIXED_COLLIDER)?;
                world.set_box_collider(
                    zone,
                    BoxCollider {
                        surface: crate::physics::BoxSurface::Sensor,
                        ..Default::default()
                    },
                )?;
                world
                    .set_gravity_volume(zone, crate::physics::GravityVolume::scaled(grav_scale))?;
            }

            let mut schedule = Schedule::default();
            crate::movement::character::control::install(
                &world,
                &mut schedule,
                crate::movement::character::control::clock(),
            )?;
            crate::movement::linear::register(&mut schedule)?;

            let pool = ThreadPoolBuilder::new().num_threads(2).build()?;
            let mut arc = Arc::new(world);
            // Settle onto floor.
            for _ in 0..4 {
                schedule.tick(&mut arc, 1.0 / 60.0, &pool)?;
            }
            // Jump!
            let mut b = arc.character_body(actor)?.unwrap();
            b.particle.momentum.y += b.jump_impulse;
            b.support = None;
            Arc::make_mut(&mut arc).set_character_body(actor, b)?;

            let mut apex = 0.0f32;
            let mut box_y_after_half_sec = 0.0f32;
            for step in 0..180 {
                schedule.tick(&mut arc, 1.0 / 60.0, &pool)?;
                let y = arc.entities[&actor].local.w_axis.y;
                apex = apex.max(y);
                if step == 29 {
                    box_y_after_half_sec = arc.entities[&cube_body].local.w_axis.y;
                }
            }
            Ok((apex, box_y_after_half_sec))
        };

        let (apex_1g, box_1g) = measure_apex(1.0)?;
        let (apex_lowg, box_lowg) = measure_apex(0.25)?;
        assert!(
            apex_lowg > apex_1g * 3.5,
            "0.25g should ~quadruple jump apex: 1g={apex_1g:.3}m vs 0.25g={apex_lowg:.3}m"
        );
        assert!(
            box_lowg > box_1g + 0.5,
            "0.25g rigid box should fall significantly slower: 1g={box_1g:.3}m vs 0.25g={box_lowg:.3}m"
        );
        Ok(())
    }
}
