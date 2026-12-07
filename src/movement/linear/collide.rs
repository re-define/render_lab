//! Swept capsule/box collision and reactive `Spring` support resolution for `LinearBody`.
use crate::{
    physics::{
        BoxCollider, CAPSULE, COLLIDER, Capsule, CollisionWorld, Particle, SpringSet, SupportFace,
        collision::Bounds,
        kinematic::{SlideQuery, slide_capsule, support_faces},
    },
    scene::Id,
    sim::SystemContext,
};
use anyhow::Result;
use glam::{Mat4, Quat, Vec3};

#[derive(Clone, Copy)]
pub(super) struct CapsuleProxy {
    pub shape: Capsule,
    pub sole_offset: Vec3,
    pub previous_sole_offset: Vec3,
}

pub(super) struct LinearCollisionEnv<'a> {
    pub query: &'a CollisionWorld,
    pub springs: &'a SpringSet,
    pub mobile_boxes: &'a std::collections::BTreeSet<Id>,
    pub dt: f32,
}

pub(super) fn body_proxy(
    id: Id,
    cx: &SystemContext<'_>,
    local: Mat4,
    next_rotation: Option<Quat>,
) -> Result<Option<CapsuleProxy>> {
    if let Some(cap) = cx.component::<Capsule>(id, CAPSULE)? {
        return Ok(Some(CapsuleProxy {
            shape: *cap,
            sole_offset: Vec3::new(0., -0.5 * cap.height, 0.),
            previous_sole_offset: Vec3::new(0., -0.5 * cap.height, 0.),
        }));
    }
    if let Some(box_col) = cx.component::<BoxCollider>(id, COLLIDER)? {
        let (scale, rotation, _) = local.to_scale_rotation_translation();
        let frame = |q| Mat4::from_scale_rotation_translation(scale, q, Vec3::ZERO);
        let old = Bounds::for_box(box_col.box_transform(frame(rotation)));
        let new = Bounds::for_box(box_col.box_transform(frame(next_rotation.unwrap_or(rotation))));
        let h = (new.hi - new.lo) * 0.5;
        let sole = |bounds: Bounds| ((bounds.hi + bounds.lo) * 0.5).with_y(bounds.lo.y);
        let radius = h.x.min(h.z).min(h.y);
        return Ok(Some(CapsuleProxy {
            shape: Capsule {
                radius,
                height: 2.0 * h.y,
                mask: box_col.layers,
            },
            sole_offset: sole(new),
            previous_sole_offset: sole(old),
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
    let sole_start = before_pos + proxy.previous_sole_offset;
    let sole_end = particle.position + proxy.sole_offset;
    let margin = Vec3::new(shape.radius.max(0.5), 0.35, shape.radius.max(0.5));
    let area = Bounds {
        lo: sole_start.min(sole_end) - margin,
        hi: sole_start.max(sole_end) + margin + Vec3::Y * shape.height,
    };
    let mut candidates = env.query.near(actor, shape, area);
    candidates.retain(|c| !env.mobile_boxes.contains(&c.id));
    if candidates.is_empty() {
        return (None, None);
    }
    let cfg = crate::config::simulation::movement();

    // 1-2. Overlap recovery and continuous sliding against every non-walkable face.
    let slide = slide_capsule(
        SlideQuery {
            shape,
            start: sole_start,
            end: sole_end,
            dt: env.dt,
            friction: cfg.linear_wall_friction,
            walkable_normal_y: cfg.walkable_normal_y,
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
        cfg.walkable_normal_y,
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
        let plate_mass = env.springs.active_mass(surf.id);
        let inv_mass = plate_mass.map_or(0., |m| 1. / m);
        let bounce = if was_resting { 0. } else { restitution };
        let impulse = particle.contact_with_restitution(
            surf.normal,
            surf.velocity_at(at),
            inv_mass,
            cfg.linear_support_friction,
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

/// Resolve OBB-vs-static-world-box contacts for dynamic oriented `BoxCollider` + `AngularBody`
/// entities via `physics::rigid::box_contact_manifold`, imparting multi-point normal/friction
/// impulses and realistic angular tumbling torque off static walls, ledges, and floors.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_obb_world_contacts(
    actor: Id,
    box_col: BoxCollider,
    scale: Vec3,
    rotation: Quat,
    restitution: f32,
    particle: &mut Particle,
    angular: &mut crate::physics::AngularBody,
    env: &LinearCollisionEnv<'_>,
) -> (Option<Id>, bool) {
    let body_local = Mat4::from_scale_rotation_translation(scale, rotation, particle.position);
    let body_obb = box_col.box_transform(body_local);
    let area = Bounds::for_box(body_obb);
    let pad = Vec3::splat(0.05);
    let shape = Capsule {
        radius: 0.05,
        height: 0.1,
        mask: box_col.layers,
    };
    let candidates = env.query.near(
        actor,
        shape,
        Bounds {
            lo: area.lo - pad,
            hi: area.hi + pad,
        },
    );
    let cfg = crate::config::simulation::movement();
    let inv_mass = if particle.mass > 0.0 {
        1.0 / particle.mass
    } else {
        0.0
    };
    let mut support = None;
    let mut spin_dirty = false;
    for cand in candidates {
        if cand.triangle.is_some()
            || !cand.surface.physical()
            || env.mobile_boxes.contains(&cand.id)
        {
            continue;
        }
        let current_obb = box_col.box_transform(Mat4::from_scale_rotation_translation(
            scale,
            rotation,
            particle.position,
        ));
        let Some(manifold) =
            crate::physics::rigid::box_contact_manifold(current_obb, cand.transform)
        else {
            continue;
        };
        // `manifold.normal` points from `current_obb` (A) toward static `cand.transform` (B),
        // so pushing A out moves along `-normal`.
        let n = -manifold.normal;
        let max_depth = manifold
            .slice()
            .iter()
            .map(|p| p.depth)
            .fold(0.0f32, f32::max);
        if max_depth > 1e-5 {
            particle.position += n * max_depth;
        }
        if n.y >= cfg.walkable_normal_y {
            support = Some(cand.id);
        }
        let friction = if n.y >= cfg.walkable_normal_y {
            cfg.linear_support_friction
        } else {
            cfg.linear_wall_friction
        };
        let inv_inertia =
            |imp: Vec3, q: Quat, inertia: Vec3| -> Vec3 { q * ((q.conjugate() * imp) / inertia) };
        let weight = 1.0 / (manifold.count as f32);
        for cp in manifold.slice() {
            let r = cp.point - particle.position;
            let omega = inv_inertia(angular.momentum, rotation, angular.inertia);
            let vel = particle.velocity() + omega.cross(r);
            let vn = vel.dot(n);
            if vn >= 0.0 {
                continue;
            }
            let eff = inv_mass
                + inv_inertia(r.cross(n), rotation, angular.inertia)
                    .cross(r)
                    .dot(n);
            if eff <= 1e-10 {
                continue;
            }
            let e = if -vn > 0.35 { restitution } else { 0.0 };
            let jn = (-(1.0 + e) * vn * weight / eff).max(0.0);
            let j_vec = n * jn;
            particle.momentum += j_vec;
            angular.momentum += r.cross(j_vec);
            spin_dirty = true;

            let omega2 = inv_inertia(angular.momentum, rotation, angular.inertia);
            let vel2 = particle.velocity() + omega2.cross(r);
            let vt = vel2 - n * vel2.dot(n);
            if let Some(t) = vt.try_normalize() {
                let t_eff = inv_mass
                    + inv_inertia(r.cross(t), rotation, angular.inertia)
                        .cross(r)
                        .dot(t);
                if t_eff > 1e-10 {
                    let jt = (-vt.dot(t) * weight / t_eff).clamp(-jn * friction, jn * friction);
                    let jt_vec = t * jt;
                    particle.momentum += jt_vec;
                    angular.momentum += r.cross(jt_vec);
                }
            }
        }
    }
    (support, spin_dirty)
}
