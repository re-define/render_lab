//! Swept capsule/box collision and reactive `Spring` support resolution for `LinearBody`.
use crate::{
    engine::SystemContext,
    physics::{
        BoxCollider, CAPSULE, COLLIDER, Capsule, ColliderCandidate, CollisionWorld, PLATE_MASS,
        Particle, SpringSet, SupportFace, collision::Bounds, depenetrate_capsule, sweep_capsule,
    },
    scene::Id,
};
use anyhow::Result;
use glam::Vec3;

#[derive(Clone, Copy)]
pub(super) struct CapsuleProxy {
    pub shape: Capsule,
    pub sole_offset: Vec3,
}

pub(super) struct LinearCollisionEnv<'a> {
    pub query: &'a CollisionWorld,
    pub springs: &'a SpringSet,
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

fn build_linear_floors(
    actor: Id,
    candidates: &[ColliderCandidate],
    env: &LinearCollisionEnv<'_>,
) -> Vec<SupportFace> {
    let mut floors = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let id = candidate.id;
        let mut face = if let Some(sp) = env.springs.get(id) {
            let Some(face) = env.query.spring_face_for(actor, id, sp.local, 0.65) else {
                continue;
            };
            face
        } else {
            candidate.face
        };
        if let Some((center, rotation)) = candidate.prior_face {
            face.set_previous(center, rotation, env.dt);
        }
        if let Some((rate, pivot, previous)) = candidate.drive {
            let velocity = previous.map_or(Vec3::ZERO, |old| (pivot - old) / env.dt);
            face.set_driven_rotation(rate, pivot, velocity);
        }
        if let Some(sp) = env.springs.get(id)
            && sp.active
        {
            face.velocity.y = sp.spring.velocity;
        }
        floors.push(face);
    }
    floors
}

pub(super) fn collide_linear_body(
    actor: Id,
    proxy: CapsuleProxy,
    before_pos: Vec3,
    particle: &mut Particle,
    env: &LinearCollisionEnv<'_>,
) -> (Option<Id>, Option<(Id, f32, f32)>) {
    let shape = proxy.shape;
    let sole_start = before_pos + proxy.sole_offset;
    let mut sole_at = sole_start;
    let mut sole_end = particle.position + proxy.sole_offset;
    let margin = Vec3::new(shape.radius.max(0.5), 0.35, shape.radius.max(0.5));
    let area = Bounds {
        lo: sole_start.min(sole_end) - margin,
        hi: sole_start.max(sole_end) + margin + Vec3::Y * shape.height,
    };
    let candidates = env.query.near(actor, shape, area);
    if candidates.is_empty() {
        return (None, None);
    }

    // 1. Initial depenetration against blocking walls/ceilings.
    for b in &candidates {
        if let Some((n, depth)) = depenetrate_capsule(shape, sole_at, b.transform)
            && (n.y < 0.65 || n.dot(b.face.normal) < 0.9999)
        {
            let delta = b.previous.map_or(Vec3::ZERO, |old| {
                (b.transform.w_axis - old.w_axis).truncate()
            });
            sole_at += n * depth;
            sole_end += n * depth;
            particle.contact(n, delta / env.dt, 0., 0.35);
        }
    }

    // 2. Continuous capsule sweep against non-walkable blocking faces.
    let mut elapsed = 0.;
    for _ in 0..4 {
        let hit = candidates
            .iter()
            .filter_map(|b| {
                let delta = b.previous.map_or(Vec3::ZERO, |old| {
                    (b.transform.w_axis - old.w_axis).truncate()
                });
                let (t, n) = sweep_capsule(
                    shape,
                    sole_at,
                    sole_end,
                    b.transform,
                    delta * (1. - elapsed),
                )?;
                (n.y < 0.65 || n.dot(b.face.normal) < 0.9999).then_some((t, n, delta))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let Some((time, n, delta)) = hit else { break };
        sole_at = sole_at.lerp(sole_end, time);
        elapsed += (1. - elapsed) * time;
        let remaining = sole_end - sole_at;
        let inward = (remaining - delta * (1. - elapsed)).dot(n).min(0.);
        sole_end = sole_at + remaining - inward * n;
        particle.contact(n, delta / env.dt, 0., 0.35);
        if time >= 1. {
            break;
        }
    }

    // 3. Walkable support & spring plate resolution.
    let floors = build_linear_floors(actor, &candidates, env);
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
        let movable_spring = env.springs.is_active(surf.id);
        let inv_mass = if movable_spring { 1. / PLATE_MASS } else { 0. };
        let impulse = particle.contact(surf.normal, surf.velocity_at(at), inv_mass, 0.45);
        if was_resting {
            sole_end.y = at.y;
        } else {
            sole_end = at + (particle.velocity() - surf.velocity_at(at)) * env.dt * (1. - fraction);
            if let Some(point) = surf.below(sole_end) {
                sole_end.y = point.y;
            }
        }
        if movable_spring && impulse.y != 0. {
            let dv = -impulse.y / PLATE_MASS;
            let remaining = if was_resting {
                env.dt
            } else {
                env.dt * (1. - fraction)
            };
            spring_impulse = Some((surf.id, dv, dv * remaining));
        }
        support_id = Some(surf.id);
    }

    particle.position = sole_end - proxy.sole_offset;
    (support_id, spring_impulse)
}
