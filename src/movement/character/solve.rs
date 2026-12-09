//! Solve one character root substep against the shared collision snapshot: carrier motion,
//! traction, launches, gravity and grip lift, swept solids, support acquisition and landing.
use super::{
    CHARACTER_BODY, MotionEvents, PROPOSED, ProposedMotion, RESOLVED, ResolvedMotion,
    body::{CharacterBody, PreviousFace},
};
use crate::{
    movement::RootMotionRequest,
    physics::{
        CollisionWorld, SpringSet, SupportFace,
        collision::Bounds,
        kinematic::{SlideQuery, slide_with_contacts, solid, support_faces},
    },
    scene::{Id, MotionPolicy, PhysicsParticipation},
    sim::SystemContext,
};
use anyhow::{Context, Result};
use glam::{Mat4, Vec3};

pub(super) struct Solved {
    pub actor: Id,
    pub step: u64,
    pub blocking_normal: Option<Vec3>,
    pub request: RootMotionRequest,
    pub before: Mat4,
    pub policy: MotionPolicy,
    pub body: CharacterBody,
    pub effective_gravity: Vec3,
    pub spring_impulse: Option<(Id, f32, f32)>,
    pub reactions: Vec<(Id, super::contact::Reaction)>,
    pub faces: Vec<SupportFace>,
    pub events: MotionEvents,
}

const PLANAR: Vec3 = Vec3::new(1., 0., 1.);

/// `None` when the actor has no proposal yet (no producer has run for it).
pub(super) fn solve(
    actor: Id,
    cx: &SystemContext<'_>,
    dt: f32,
    springs: &SpringSet,
    query: &CollisionWorld,
    modes: &[super::modes::ModeDefinition],
) -> Result<Option<Solved>> {
    #[cfg(test)]
    let _timer = crate::cpu_probe::time("Mover solve");
    let Some(motion) = cx.component::<ProposedMotion>(actor, PROPOSED)? else {
        return Ok(None);
    };
    let motion = *motion;
    motion.validate_after(cx.component::<ResolvedMotion>(actor, RESOLVED)?.as_deref())?;
    let mut body = cx
        .component::<CharacterBody>(actor, CHARACTER_BODY)?
        .context("missing character body")?
        .into_owned();
    let settings = body.settings;
    let before_root = cx.local(actor)?.context("missing character root")?;
    let events = MotionEvents::default();
    if let Some(velocity) = motion.inherited_velocity {
        body.reset_motion(before_root.w_axis.truncate());
        body.particle.momentum = velocity * body.particle.mass;
    }
    let request = motion.root;
    let policy = cx.motion_policy(actor, MotionPolicy::DYNAMIC)?;
    let has_gravity_zones = !cx
        .component_owners(crate::physics::GRAVITY_VOLUME)?
        .is_empty();
    let grav_sample = if has_gravity_zones && policy.physics != PhysicsParticipation::Off {
        let parent_world = query.parent_world(actor);
        let world_sole = parent_world.transform_point3(body.particle.position);
        crate::physics::sample_gravity_with(
            query,
            body.capsule,
            world_sole,
            Vec3::NEG_Y * body.gravity,
            body.capsule.mask,
            |id| {
                cx.component::<crate::physics::GravityVolume>(id, crate::physics::GRAVITY_VOLUME)
                    .ok()
                    .flatten()
                    .map(|v| *v)
            },
        )
    } else {
        crate::physics::GravitySample::baseline(Vec3::NEG_Y * body.gravity)
    };
    let effective_gravity = grav_sample.acceleration;
    let eff_gravity_mag = grav_sample.downward_magnitude();
    let spring_impulse: Option<(Id, f32, f32)> = None;
    let start = before_root.w_axis.truncate();
    let target = request.target_local().w_axis.truncate();
    let predicted = start + body.particle.velocity() * dt + 0.5 * effective_gravity * dt * dt;
    // Include both feet and the root sweep. While tracking a landing retain distant candidates.
    let margin = Vec3::new(
        body.capsule.radius.max(0.75),
        0.4,
        body.capsule.radius.max(0.75),
    );
    let mut area = Bounds {
        lo: start.min(target).min(predicted) - margin,
        hi: start.max(target).max(predicted) + margin + Vec3::Y * body.capsule.height,
    };
    if motion.track_landing {
        let end = start + body.particle.velocity() * 3.;
        area.lo = area
            .lo
            .min(end - Vec3::Y * (4.5 * eff_gravity_mag.max(0.5)) - margin);
        area.hi = area.hi.max(end + margin);
    }
    let mut candidates = if policy.physics != PhysicsParticipation::Off {
        #[cfg(test)]
        let _query = crate::cpu_probe::time("Mover query nearby");
        let contacts = query.near(actor, body.capsule, area);
        #[cfg(test)]
        crate::cpu_probe::candidates(contacts.len());
        contacts
    } else {
        vec![]
    };
    // A missing sample after hot rebinding is a discontinuity. Persisted face poses only seed
    // the first snapshot after load.
    let saved_faces = if query.restore_history {
        body.previous_faces.clone()
    } else {
        Vec::new()
    };
    let prior = |id: Id| {
        saved_faces
            .iter()
            .find(|(k, _)| *k == id)
            .map(|(_, p)| p.pose())
    };
    let mut floors = support_faces(
        actor,
        &candidates,
        springs,
        query,
        prior,
        settings.walkable_normal_y,
        dt,
    );
    if body.support.is_some_and(|id| {
        !candidates
            .iter()
            .any(|c| c.id == id && (c.previous.is_some() || query.restore_history))
    }) {
        body.support = None;
        body.base_velocity = Vec3::ZERO;
    }
    if policy.physics != PhysicsParticipation::Simulated {
        let resolved = request.resolve(policy, before_root, None)?;
        let at = resolved.w_axis.truncate();
        let velocity = (at - before_root.w_axis.truncate()) / dt;
        body.reset_motion(at);
        body.particle.momentum = velocity * body.particle.mass;
        body.support = SupportFace::highest_below(at, &floors, at.y + settings.max_step)
            .filter(|(_, point)| point.y >= at.y - settings.max_step)
            .map(|(face, _)| face.id);
        body.previous_faces.clear();
        body.previous_faces.extend(
            floors
                .iter()
                .filter(|f| !f.is_triangular())
                .map(|f| (f.id, PreviousFace::of(*f))),
        );
        return Ok(Some(Solved {
            actor,
            step: motion.step,
            blocking_normal: None,
            before: before_root,
            request,
            policy,
            body,
            effective_gravity: Vec3::ZERO,
            spring_impulse,
            reactions: Vec::new(),
            faces: floors,
            events,
        }));
    }
    let mut step = StepOut {
        springs,
        spring_impulse,
        events,
        dt,
        grav: grav_sample,
    };
    let find_support_face = |id: Id, at: Vec3, faces: &[SupportFace]| {
        SupportFace::highest_below(at, faces, at.y + settings.max_step)
            .filter(|(f, _)| f.id == id)
            .map(|(f, _)| f)
            .or_else(|| faces.iter().find(|f| f.id == id).copied())
    };
    let previous_support = body.support;
    let active_spring_support = previous_support.filter(|&id| springs.is_active(id));
    let support_face =
        previous_support.and_then(|id| find_support_face(id, body.particle.position, &floors));
    let mut base = support_face.map_or(Vec3::ZERO, |f| f.velocity_at(body.particle.position));
    if active_spring_support.is_some() {
        base.y = 0.;
    }
    let before = body.particle.position;
    let mode_velocity = super::modes::update(actor, &mut body, &motion, query, modes, dt)?;
    if let Some(v) = mode_velocity {
        body.particle.momentum = v * body.particle.mass;
        body.particle.position += v * dt;
    } else {
        apply_drive_and_launch(
            &mut body,
            &motion,
            support_face,
            base,
            active_spring_support,
            &mut step,
        );
        let mut acceleration = effective_gravity;
        if body.support.is_none()
            && let Some(grip) = motion.grip
            && query.permits_grip(grip.support, body.capsule.mask)
        {
            let lift = grip.fraction * eff_gravity_mag * grip.load;
            acceleration += Vec3::Y * lift;
            body.palm_impulse += body.particle.mass * lift * dt;
        }
        if body.support.is_none() && grav_sample.air_drag > 0.0 {
            let drag_decay = (-grav_sample.air_drag * dt).exp();
            body.particle.momentum *= drag_decay;
        }
        body.particle.advance(acceleration, dt);
    }
    // Carrier impulses and launches can send the capsule beyond the initial velocity prediction.
    let end = body.particle.position;
    let radius = Vec3::new(body.capsule.radius, 0., body.capsule.radius);
    let swept = Bounds {
        lo: before.min(end) - radius,
        hi: before.max(end) + radius + Vec3::Y * body.capsule.height,
    };
    if swept.lo.cmplt(area.lo).any() || swept.hi.cmpgt(area.hi).any() {
        candidates = {
            #[cfg(test)]
            let _query = crate::cpu_probe::time("Mover query nearby");
            let contacts = query.near(actor, body.capsule, area.union(swept));
            #[cfg(test)]
            crate::cpu_probe::candidates(contacts.len());
            contacts
        };
        floors = support_faces(
            actor,
            &candidates,
            springs,
            query,
            prior,
            settings.walkable_normal_y,
            dt,
        );
    }
    let mut rigids = super::contact::Contacts::default();
    let bypass_wall_slide = body
        .mode
        .is_some_and(|m| m.key == super::modes::VAULT_MANTLE);
    let blocking_normal = if bypass_wall_slide {
        None
    } else {
        rigids.sample(cx, query, actor, &candidates)?;
        let slide = slide_with_contacts(
            SlideQuery {
                shape: body.capsule,
                start: before,
                end: body.particle.position,
                dt,
                friction: settings.wall_friction,
                walkable_normal_y: settings.walkable_normal_y,
            },
            &candidates,
            solid,
            &mut body.particle,
            |id, p, at, n, v| {
                if rigids
                    .respond(id, p, at, n, settings.wall_friction)
                    .is_none()
                {
                    p.contact(n, v, 0., settings.wall_friction);
                }
            },
        );
        body.particle.position = slide.end;
        slide.blocking
    };
    if mode_velocity.is_none() {
        resolve_support_contact(&mut body, before, &motion, &floors, &mut step, &mut rigids);
    } else {
        body.particle.momentum = (body.particle.position - before) / dt * body.particle.mass;
    }
    body.base_velocity = if body.support == previous_support && body.support.is_some() {
        base
    } else {
        body.support
            .and_then(|id| find_support_face(id, body.particle.position, &floors))
            .map_or(Vec3::ZERO, |s| s.velocity_at(body.particle.position))
    };
    if body.support.is_some_and(|id| springs.is_active(id)) {
        body.base_velocity.y = 0.;
    }
    body.previous_faces.clear();
    body.previous_faces.extend(
        floors
            .iter()
            .filter(|s| !s.is_triangular())
            .map(|s| (s.id, PreviousFace::of(*s))),
    );
    Ok(Some(Solved {
        actor,
        step: motion.step,
        blocking_normal,
        before: before_root,
        request,
        policy,
        body,
        effective_gravity,
        spring_impulse: step.spring_impulse,
        reactions: rigids.reactions(),
        faces: floors,
        events: step.events,
    }))
}

struct StepOut<'a> {
    springs: &'a SpringSet,
    spring_impulse: Option<(Id, f32, f32)>,
    events: MotionEvents,
    dt: f32,
    grav: crate::physics::GravitySample,
}

/// Apply carrier velocity sync and either a takeoff `Launch` or bounded slope/air traction.
fn apply_drive_and_launch(
    body: &mut CharacterBody,
    motion: &ProposedMotion,
    support_face: Option<SupportFace>,
    base: Vec3,
    active_spring_support: Option<Id>,
    step: &mut StepOut<'_>,
) {
    let dt = step.dt;
    let settings = body.settings;
    let was_grounded = body.support.is_some();
    if was_grounded {
        body.coyote_time = settings.coyote_window;
        body.particle
            .impulse((base - body.base_velocity) * body.particle.mass);
    } else {
        body.coyote_time = (body.coyote_time - dt).max(0.0);
    }
    if body.jump_buffer > 0.0 {
        body.jump_buffer = (body.jump_buffer - dt).max(0.0);
    }
    let can_jump = was_grounded || (settings.coyote_window > 0.0 && body.coyote_time > 0.0);
    step.events.was_grounded = was_grounded;
    step.events.carrier_velocity = base;
    let mass = body.particle.mass;
    let before = body.particle.position;
    let goal = motion.root.target_local().w_axis.truncate();
    let launch_req = motion.launch.filter(|_| can_jump).or_else(|| {
        (can_jump && body.jump_buffer > 0.0).then_some(super::Launch {
            horizontal_velocity: (body.particle.velocity() - base) * PLANAR,
            vertical_scale: 1.0,
        })
    });
    if let Some(launch) = launch_req {
        let dv = launch.horizontal_velocity * PLANAR - (body.particle.velocity() - base) * PLANAR;
        let v_impulse = body.jump_impulse * launch.vertical_scale * step.grav.jump_impulse_scale;
        let impulse = dv * mass + Vec3::Y * v_impulse;
        if let Some(plate_id) = active_spring_support
            && let Some(plate_mass) = step.springs.active_mass(plate_id)
        {
            step.spring_impulse = Some((plate_id, -impulse.y / plate_mass, 0.));
        }
        body.particle.impulse(impulse);
        body.support = None;
        body.coyote_time = 0.0;
        body.jump_buffer = 0.0;
        body.flight_time = 0.;
        body.palm_impulse = 0.;
        step.events.launched = true;
        return;
    }
    let desired_horiz = (goal - before) * PLANAR / dt;
    let eff_gravity = step.grav.downward_magnitude().max(0.25);
    let weight_impulse = mass * eff_gravity * dt;
    let eff_air_control = step
        .grav
        .air_control_override
        .unwrap_or(settings.air_control);
    let impulse = if was_grounded {
        match support_face.filter(|f| f.normal.y < 0.9999) {
            // Project desired horizontal velocity onto the slope tangent; scale traction by normal force.
            Some(face) => {
                let desired_tangent = face.project_horizontal_velocity(desired_horiz);
                let rel = body.particle.velocity() - base;
                let current_tangent = rel - face.normal * rel.dot(face.normal);
                ((desired_tangent - current_tangent) * mass)
                    .clamp_length_max(settings.traction * weight_impulse * face.normal.y)
            }
            None => {
                let current_horiz = (body.particle.velocity() - base) * PLANAR;
                ((desired_horiz - current_horiz) * mass)
                    .clamp_length_max(settings.traction * weight_impulse)
            }
        }
    } else if eff_air_control > 0. {
        let current_horiz = body.particle.velocity() * PLANAR;
        // Scale air control using baseline gravity weight so low-G zones remain controllable.
        let air_weight = mass * body.gravity * dt;
        ((desired_horiz - current_horiz) * mass)
            .clamp_length_max(eff_air_control * settings.traction * air_weight)
    } else {
        Vec3::ZERO
    };
    body.particle.impulse(impulse);
}

/// Acquire walkable support (step snap or continuous sweep), apply landing/spring impulse,
/// and track airborne flight time and landing ETA.
fn resolve_support_contact(
    body: &mut CharacterBody,
    before: Vec3,
    motion: &ProposedMotion,
    floors: &[SupportFace],
    step: &mut StepOut<'_>,
    rigids: &mut super::contact::Contacts,
) {
    #[cfg(test)]
    let _timer = crate::cpu_probe::time("Mover resolve support");
    let dt = step.dt;
    let settings = body.settings;
    let end = body.particle.position;
    let grounded = body.support.is_some();
    let mut contact = if grounded {
        SupportFace::highest_below(end, floors, before.y + settings.max_step)
            .filter(|(_, p)| p.y >= before.y - settings.max_step)
            .map(|(s, p)| (1., s, p))
    } else {
        None
    };
    if contact.is_none() {
        contact = floors
            .iter()
            .filter_map(|&surface| {
                surface
                    .sweep(before, end, surface.carry(before, dt) - before)
                    .map(|(t, p)| (t, surface, p))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
    }
    body.support = contact.map(|(_, s, _)| s.id);
    if grounded && contact.is_none() {
        body.flight_time = dt;
    } else if !grounded {
        body.flight_time += contact.map_or(dt, |(t, _, _)| dt * t);
    }
    if contact.is_none() && (motion.track_landing || step.events.launched) {
        let g = step.grav.downward_magnitude();
        if g > 1e-3 {
            step.events.landing_eta = floors
                .iter()
                .filter_map(|f| f.landing_time(end, body.particle.velocity(), g))
                .min_by(f32::total_cmp);
        }
    }
    if let Some((fraction, surf, at)) = contact {
        let plate_mass = step.springs.active_mass(surf.id);
        let inv_mass = plate_mass.map_or(0., |m| 1. / m);
        let friction = if grounded {
            0.
        } else {
            settings.landing_friction
        };
        let impulse = rigids
            .respond(surf.id, &mut body.particle, at, surf.normal, friction)
            .unwrap_or_else(|| {
                body.particle
                    .contact(surf.normal, surf.velocity_at(at), inv_mass, friction)
            });
        if grounded {
            body.particle.position.y = at.y;
        } else {
            // Sweep returns the impact point expressed on the end-of-step face.
            body.particle.position =
                at + (body.particle.velocity() - surf.velocity_at(at)) * dt * (1. - fraction);
            if let Some(point) = surf.below(body.particle.position) {
                body.particle.position.y = point.y;
            }
        }
        if let Some(m) = plate_mass {
            let dv = -impulse.y / m;
            let remaining = if grounded { dt } else { dt * (1. - fraction) };
            let dy = dv * remaining;
            match &mut step.spring_impulse {
                Some((id, prev_dv, prev_dy)) if *id == surf.id => {
                    *prev_dv += dv;
                    *prev_dy += dy;
                }
                _ => step.spring_impulse = Some((surf.id, dv, dy)),
            }
        }
        if !grounded {
            body.landing_impulse = impulse.dot(surf.normal);
            step.events.landed_at = Some(body.particle.position);
        }
    }
}
