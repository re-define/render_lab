//! Swept capsule resolution shared by every mover (character roots and ordinary linear bodies):
//! support-face sampling with platform motion, overlap recovery and continuous sliding.
use super::{
    BoxSurface, Capsule, ColliderCandidate, CollisionWorld, Particle, SpringSet, SupportFace,
    depenetrate_capsule, sweep::sweep_moving,
};
use crate::scene::Id;
use glam::{Quat, Vec3};

/// Built-in walkability preset. New movers use the project's threshold.
pub use crate::config::builtin_presets::WALKABLE_NORMAL_Y;

/// Walkable faces among `candidates` in the actor's parent frame, with linear and angular
/// platform velocities from swept history, turntable drives and predicted spring plates.
/// `prior` supplies a saved face pose when the snapshot has no history (first step after loading).
pub fn support_faces(
    actor: Id,
    candidates: &[ColliderCandidate],
    springs: &SpringSet,
    query: &CollisionWorld,
    prior: impl Fn(Id) -> Option<(Vec3, Quat)>,
    walkable_normal_y: f32,
    dt: f32,
) -> Vec<SupportFace> {
    #[cfg(test)]
    let _timer = crate::cpu_probe::time("support faces (all systems)");
    let mut floors = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let id = candidate.id;
        let spring = springs.get(id);
        let mut face = match spring {
            Some(sp) => {
                let Some(face) = query.spring_face_for(actor, id, sp.local, walkable_normal_y)
                else {
                    continue;
                };
                face
            }
            None => candidate.face.with_min_normal_y(walkable_normal_y),
        };
        if let Some((center, rotation)) = candidate.prior_face.or_else(|| prior(id)) {
            face.set_previous(center, rotation, dt);
        }
        if let Some((rate, pivot, previous)) = candidate.drive {
            let velocity = previous.map_or(Vec3::ZERO, |old| (pivot - old) / dt);
            face.set_driven_rotation(rate, pivot, velocity);
        }
        if let Some(sp) = spring
            && sp.active
        {
            face.velocity.y = sp.spring.velocity;
        }
        floors.push(face);
    }
    floors
}

/// Parameters for one continuous capsule slide against blocking faces.
#[derive(Clone, Copy, Debug)]
pub struct SlideQuery {
    pub shape: Capsule,
    pub start: Vec3,
    pub end: Vec3,
    pub dt: f32,
    pub friction: f32,
    pub walkable_normal_y: f32,
}

/// Result of sliding a capsule from `start` towards `end` against blocking boxes.
#[derive(Clone, Copy, Debug)]
pub struct Slide {
    /// Point reached before the last clip (after overlap recovery); continuous support
    /// sweeps start here.
    pub start: Vec3,
    /// Reachable end point after clipping the remaining motion at each blocking face.
    pub end: Vec3,
    pub blocking: Option<Vec3>,
}

/// Recover initial overlaps, then clip the remaining translation at the first blocking face up
/// to four times, removing the inward velocity (with Coulomb `friction`) from `particle` at each
/// contact. Walkable tops are left to support resolution. Positions are capsule base points.
pub fn slide_capsule(
    spec: SlideQuery,
    candidates: &[ColliderCandidate],
    blocks: impl Fn(&ColliderCandidate) -> bool,
    particle: &mut Particle,
) -> Slide {
    slide_with_contacts(spec, candidates, blocks, particle, |_, p, _, n, v| {
        p.contact(n, v, 0., spec.friction);
    })
}

pub(crate) fn slide_with_contacts(
    spec: SlideQuery,
    candidates: &[ColliderCandidate],
    blocks: impl Fn(&ColliderCandidate) -> bool,
    particle: &mut Particle,
    mut response: impl FnMut(Id, &mut Particle, Vec3, Vec3, Vec3),
) -> Slide {
    let witness = |at: Vec3, n: Vec3| {
        let y = if n.y > 1e-5 {
            spec.shape.radius
        } else if n.y < -1e-5 {
            spec.shape.height - spec.shape.radius
        } else {
            0.5 * spec.shape.height
        };
        at + Vec3::Y * y - n * spec.shape.radius
    };
    #[cfg(test)]
    let _timer = crate::cpu_probe::time("slide capsule (all systems)");
    let blocking_face = |b: &ColliderCandidate, n: Vec3| {
        n.y < spec.walkable_normal_y || n.dot(b.face.normal) < 0.9999
    };
    let carried = |b: &ColliderCandidate| {
        b.previous.map_or(Vec3::ZERO, |old| {
            (b.transform.w_axis - old.w_axis).truncate()
        })
    };
    let (mut at, mut end) = (spec.start, spec.end);
    let mut blocking = None;
    for b in candidates.iter().filter(|b| blocks(b)) {
        let overlap = match b.triangle {
            Some(tri) => {
                let (gap, n, _) = super::heightfield::capsule_contact(spec.shape, at, tri);
                (gap < -1e-5).then_some((n, -gap))
            }
            None => depenetrate_capsule(spec.shape, at, b.previous.unwrap_or(b.transform)),
        };
        if let Some((n, depth)) = overlap
            && blocking_face(b, n)
        {
            at += n * depth;
            end += n * depth;
            response(b.id, particle, witness(at, n), n, carried(b) / spec.dt);
            blocking = Some(n);
        }
    }
    let mut elapsed = 0.;
    for _ in 0..4 {
        let hit = candidates
            .iter()
            .filter(|b| blocks(b))
            .filter_map(|b| {
                let (t, n, delta) = match b.triangle {
                    Some(tri) => super::heightfield::sweep_triangle(spec.shape, at, end, tri)
                        .map(|(t, n, _, _)| (t, n, Vec3::ZERO)),
                    None => sweep_moving(
                        spec.shape,
                        at,
                        end,
                        b.previous.unwrap_or(b.transform),
                        b.transform,
                        b.pivot_local,
                        elapsed,
                    ),
                }?;
                blocking_face(b, n).then_some((t, n, delta, b.id))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let Some((time, n, delta, id)) = hit else {
            break;
        };
        at = at.lerp(end, time);
        elapsed += (1. - elapsed) * time;
        let remaining = end - at;
        let inward = (remaining - delta * (1. - elapsed)).dot(n).min(0.);
        end = at + remaining - inward * n;
        response(id, particle, witness(at, n), n, delta / spec.dt);
        blocking = Some(n);
        if time >= 1. {
            break;
        }
    }
    Slide {
        start: at,
        end,
        blocking,
    }
}

/// Blocking predicate for movers that only collide with authored solid boxes.
pub fn solid(candidate: &ColliderCandidate) -> bool {
    candidate.surface == BoxSurface::Solid
}
