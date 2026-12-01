//! Swept capsule/box collision and reactive `Spring` support resolution for `LinearBody`.
use crate::{
    engine::SystemContext,
    physics::{
        BoxCollider, CAPSULE, COLLIDER, Capsule, CollisionWorld, Particle, SpringSet, SupportFace,
        collision::Bounds,
        kinematic::{SlideQuery, WALKABLE_NORMAL_Y, slide_capsule, support_faces},
    },
    scene::Id,
};
use anyhow::Result;
use glam::Vec3;

/// Coulomb friction against blocking walls and while resting on supports.
const WALL_FRICTION: f32 = 0.35;
const SUPPORT_FRICTION: f32 = 0.45;

#[derive(Clone, Copy)]
pub(super) struct CapsuleProxy {
    pub shape: Capsule,
    pub sole_offset: Vec3,
}

pub(super) struct LinearCollisionEnv<'a> {
    pub query: &'a CollisionWorld,
    pub springs: &'a SpringSet,
    /// False when another clock owns spring plates: plates then act as kinematic supports.
    pub reactive_springs: bool,
    pub dt: f32,
}

pub(super) fn body_proxy(id: Id, cx: &SystemContext<'_>) -> Result<Option<CapsuleProxy>> {
    if let Some(cap) = cx.component::<Capsule>(id, CAPSULE)? {
        return Ok(Some(CapsuleProxy {
            shape: *cap,
            sole_offset: Vec3::new(0., -0.5 * cap.height, 0.),
        }));
    }
    if let Some(box_col) = cx.component::<BoxCollider>(id, COLLIDER)? {
        let h = box_col.half_extents;
        let radius = h.x.min(h.z).min(h.y);
        return Ok(Some(CapsuleProxy {
            shape: Capsule {
                radius,
                height: 2.0 * h.y,
                mask: box_col.layers,
            },
            sole_offset: box_col.center - Vec3::Y * h.y,
        }));
    }
    Ok(None)
}

pub(super) fn collide_linear_body(
    actor: Id,
    proxy: CapsuleProxy,
    before_pos: Vec3,
    restitution: f32,
    particle: &mut Particle,
    env: &LinearCollisionEnv<'_>,
) -> (Option<Id>, Option<(Id, f32, f32)>) {
    let shape = proxy.shape;
    let sole_start = before_pos + proxy.sole_offset;
    let sole_end = particle.position + proxy.sole_offset;
    let margin = Vec3::new(shape.radius.max(0.5), 0.35, shape.radius.max(0.5));
    let area = Bounds {
        lo: sole_start.min(sole_end) - margin,
        hi: sole_start.max(sole_end) + margin + Vec3::Y * shape.height,
    };
    let candidates = env.query.near(actor, shape, area);
    if candidates.is_empty() {
        return (None, None);
    }

    // 1-2. Overlap recovery and continuous sliding against every non-walkable face.
    let slide = slide_capsule(
        SlideQuery {
            shape,
            start: sole_start,
            end: sole_end,
            dt: env.dt,
            friction: WALL_FRICTION,
            walkable_normal_y: WALKABLE_NORMAL_Y,
        },
        &candidates,
        |_| true,
        particle,
    );
    let sole_at = slide.start;
    let mut sole_end = slide.end;

    // 3. Walkable support & spring plate resolution.
    let floors = support_faces(
        actor,
        &candidates,
        env.springs,
        env.query,
        |_| None,
        WALKABLE_NORMAL_Y,
        env.dt,
    );
    let was_resting = SupportFace::highest_below(sole_start, &floors, sole_start.y + 0.04)
        .filter(|(_, p)| p.y >= sole_start.y - 0.04)
        .is_some();

    let mut support_hit = if was_resting {
        SupportFace::highest_below(sole_end, &floors, sole_start.y + 0.08)
            .filter(|(_, p)| p.y >= sole_end.y - 0.04)
            .map(|(s, p)| (1., s, p))
    } else {
        None
    };

    if support_hit.is_none() {
        support_hit = floors
            .iter()
            .filter_map(|&surface| {
                surface
                    .sweep(sole_at, sole_end, surface.carry(sole_at, env.dt) - sole_at)
                    .map(|(t, p)| (t, surface, p))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
    }

    if support_hit.is_none() {
        support_hit = SupportFace::highest_below(sole_end, &floors, sole_start.y + 0.06)
            .filter(|(_, p)| sole_end.y <= p.y + 1e-4 && sole_end.y >= p.y - shape.radius)
            .map(|(s, p)| (0., s, p));
    }

    let mut spring_impulse = None;
    let mut support_id = None;
    if let Some((fraction, surf, at)) = support_hit {
        let plate_mass = env
            .reactive_springs
            .then(|| env.springs.active_mass(surf.id))
            .flatten();
        let inv_mass = plate_mass.map_or(0., |m| 1. / m);
        let bounce = if was_resting { 0. } else { restitution };
        let impulse = particle.contact_with_restitution(
            surf.normal,
            surf.velocity_at(at),
            inv_mass,
            SUPPORT_FRICTION,
            bounce,
        );
        let rebounding =
            bounce > 0. && (particle.velocity() - surf.velocity_at(at)).dot(surf.normal) > 0.05;
        if was_resting {
            sole_end.y = at.y;
        } else {
            sole_end = at + (particle.velocity() - surf.velocity_at(at)) * env.dt * (1. - fraction);
            if !rebounding && let Some(point) = surf.below(sole_end) {
                sole_end.y = point.y;
            }
        }
        if let Some(m) = plate_mass
            && impulse.y != 0.
        {
            let dv = -impulse.y / m;
            let remaining = if was_resting {
                env.dt
            } else {
                env.dt * (1. - fraction)
            };
            spring_impulse = Some((surf.id, dv, dv * remaining));
        }
        if !rebounding {
            support_id = Some(surf.id);
        }
    }

    particle.position = sole_end - proxy.sole_offset;
    (support_id, spring_impulse)
}
