//! Resolve kinematic or simulated roots on the fixed movement tick, including collision
//! against shared world `BoxCollider`s and reactive `Spring` platforms.
#[path = "pairs.rs"]
mod pairs;

use super::{
    CLOCK, CONTROL, LINEAR_BODY, LinearBody, LinearControl,
    collide::{LinearCollisionEnv, body_proxy, collide_linear_body},
};
use crate::{
    movement::{RootMotionRequest, SolvedRoot},
    physics::{
        ANGULAR_BODY, AngularBody, CAPSULE, COLLIDER, CollisionPublisherSpec, CollisionWorld,
        LINEAR_COLLISION, Particle, SPRING, SpringSet, TURNTABLE, world::register_dynamic,
    },
    scene::{Id, MOTION_POLICY, Mobility, MotionPolicy, PhysicsParticipation},
    sim::{
        Schedule,
        SimulationData::{Component, LocalTransformsById, Resource as SimResource},
        SimulationSystem, SystemAccess, SystemContext, SystemOrder, TransformBindings,
        TransformTargets,
    },
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec3};
use std::sync::Arc;

#[derive(Clone, Copy)]
struct BodyOutcome {
    id: Id,
    local_before: Mat4,
    policy: MotionPolicy,
    desired: Mat4,
    body_before: LinearBody,
    body_after: LinearBody,
    angular_after: Option<AngularBody>,
    simulated: Option<SolvedRoot>,
    support: Option<Id>,
    spring_impulse: Option<(Id, f32, f32)>,
}

fn apply_control_traction(
    id: Id,
    body: &LinearBody,
    particle: &mut Particle,
    cx: &SystemContext<'_>,
    dt: f32,
) -> Result<()> {
    let Some(control) = cx.component::<LinearControl>(id, CONTROL)? else {
        return Ok(());
    };
    let current = particle.velocity();
    let dv = glam::Vec2::new(
        body.target_velocity.x - current.x,
        body.target_velocity.z - current.z,
    );
    let authority = control.authority(body);
    if dv.length_squared() <= 1e-12 || authority == 0. {
        return Ok(());
    }
    let clamped = dv.clamp_length_max(authority * control.max_acceleration * dt);
    particle.impulse(Vec3::new(clamped.x, 0., clamped.y) * particle.mass);
    Ok(())
}

fn step_angular(
    id: Id,
    local: Mat4,
    cx: &SystemContext<'_>,
    dt: f32,
) -> Result<(Option<glam::Quat>, Option<AngularBody>)> {
    let Some(angular) = cx.component::<AngularBody>(id, ANGULAR_BODY)? else {
        return Ok((None, None));
    };
    let mut angular = angular.into_owned();
    let previous = angular.momentum;
    ensure!(
        local.determinant().is_finite() && local.determinant() != 0.,
        "singular angular body transform {id}"
    );
    let current = local.to_scale_rotation_translation().1;
    let next = angular.advance(current, dt)?;
    let dirty = (angular.momentum != previous).then_some(angular);
    Ok((Some(next), dirty))
}

struct Integrate {
    advance_springs: bool,
}

impl SimulationSystem for Integrate {
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder {
            key: Some(LINEAR_BODY),
            after: &[LINEAR_COLLISION],
        }
    }

    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Linear motion",
            reads: &[
                Component(LINEAR_BODY),
                Component(CONTROL),
                Component(ANGULAR_BODY),
                Component(COLLIDER),
                Component(crate::physics::HEIGHTFIELD),
                Component(CAPSULE),
                Component(SPRING),
                Component(crate::physics::GRAVITY_VOLUME),
                Component(MOTION_POLICY),
                SimResource(LINEAR_COLLISION),
                LocalTransformsById,
            ],
            writes: &[
                Component(LINEAR_BODY),
                Component(ANGULAR_BODY),
                Component(SPRING),
                LocalTransformsById,
            ],
        }
    }

    fn transform_targets(&self, bindings: &TransformBindings<'_>) -> Result<TransformTargets> {
        let mut ids = bindings.component_owners(LINEAR_BODY)?.to_vec();
        ids.extend_from_slice(bindings.component_owners(SPRING)?);
        Ok(TransformTargets {
            reads: ids.clone(),
            writes: ids,
        })
    }

    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        if dt == 0. {
            return Ok(());
        }
        let ids = cx.component_owners(LINEAR_BODY)?;
        let has_capsules = !cx.component_owners(CAPSULE)?.is_empty();
        let query = cx
            .resource::<CollisionWorld>(LINEAR_COLLISION)?
            .filter(|q| !q.is_empty() || (ids.len() > 1 && has_capsules));

        // Fast vacuum path when no world colliders exist.
        let Some(query) = query else {
            if self.advance_springs {
                SpringSet::predict(cx, dt, true)?.commit(cx)?;
            }
            return cx.for_each_parallel(ids, |&id, cx| {
                if !cx.region_contact_ready(id) {
                    return Ok(());
                }
                let policy = cx.motion_policy(id, MotionPolicy::KINEMATIC)?;
                if policy.mobility == Mobility::Static {
                    return Ok(());
                }
                let local = cx.local(id)?.context("missing linear transform")?;
                let mut body = *cx
                    .component::<LinearBody>(id, LINEAR_BODY)?
                    .context("missing body")?;
                let mut desired = local;
                desired.w_axis += (body.target_velocity * dt).extend(0.);
                let simulated = if policy.physics == PhysicsParticipation::Simulated {
                    let mut particle = Particle {
                        position: local.w_axis.truncate(),
                        momentum: body.momentum,
                        mass: body.mass,
                    };
                    apply_control_traction(id, &body, &mut particle, cx, dt)?;
                    particle.advance(body.acceleration, dt);
                    ensure!(
                        particle.position.is_finite() && particle.momentum.is_finite(),
                        "non-finite linear motion on entity {id}"
                    );
                    if body.momentum != particle.momentum || body.support.is_some() {
                        body.momentum = particle.momentum;
                        body.support = None;
                        cx.set_bound_state(id, LINEAR_BODY, body)?;
                    }
                    let (rotation, dirty_ang) = step_angular(id, local, cx, dt)?;
                    if let Some(angular) = dirty_ang {
                        cx.set_bound_state(id, ANGULAR_BODY, angular)?;
                    }
                    Some(SolvedRoot {
                        position: particle.position,
                        rotation,
                    })
                } else {
                    None
                };
                let resolved =
                    RootMotionRequest::new(desired)?.resolve_body(policy, local, simulated)?;
                if local != resolved {
                    cx.set_pose([(id, resolved)])?;
                }
                Ok(())
            });
        };

        // Both clocks apply occupant loads. One integrator owns the free spring dynamics.
        let mut springs = SpringSet::predict(cx, dt, self.advance_springs)?;
        let mut mobile_boxes = std::collections::BTreeSet::new();
        for &id in ids {
            if cx.region_contact_ready(id)
                && cx.motion_policy(id, MotionPolicy::KINEMATIC)? == MotionPolicy::DYNAMIC
                && cx
                    .component::<crate::physics::BoxCollider>(id, COLLIDER)?
                    .is_some()
            {
                mobile_boxes.insert(id);
            }
        }
        let env = LinearCollisionEnv {
            mobile_boxes: &mobile_boxes,
            query,
            springs: &springs,
            dt,
        };

        let outcomes = std::sync::Mutex::new(Vec::with_capacity(ids.len()));
        cx.for_each_parallel(ids, |&id, cx| {
            if !cx.region_contact_ready(id) {
                return Ok(());
            }
            let policy = cx.motion_policy(id, MotionPolicy::KINEMATIC)?;
            if policy.mobility == Mobility::Static {
                return Ok(());
            }
            let local = cx.local(id)?.context("missing linear transform")?;
            let body_before = *cx
                .component::<LinearBody>(id, LINEAR_BODY)?
                .context("missing body")?;
            let mut body = body_before;
            let mut desired = local;
            desired.w_axis += (body.target_velocity * dt).extend(0.);
            let mut support = None;
            let mut spring_impulse = None;
            let mut angular_after = None;
            let simulated = if policy.physics == PhysicsParticipation::Simulated {
                let before_pos = local.w_axis.truncate();
                let mut particle = Particle {
                    position: before_pos,
                    momentum: body.momentum,
                    mass: body.mass,
                };
                apply_control_traction(id, &body, &mut particle, cx, dt)?;
                let has_zones = !cx
                    .component_owners(crate::physics::GRAVITY_VOLUME)?
                    .is_empty();
                let grav = if has_zones {
                    let parent_world = query.parent_world(id);
                    let world_pos = parent_world.transform_point3(before_pos);
                    crate::physics::sample_gravity_point_with(
                        query,
                        world_pos,
                        0.25,
                        body.acceleration,
                        u32::MAX,
                        |vol_id| {
                            cx.component::<crate::physics::GravityVolume>(
                                vol_id,
                                crate::physics::GRAVITY_VOLUME,
                            )
                            .ok()
                            .flatten()
                            .map(|v| *v)
                        },
                    )
                } else {
                    crate::physics::GravitySample::baseline(body.acceleration)
                };
                if grav.air_drag > 0.0 && body.support.is_none() {
                    particle.momentum *= (-grav.air_drag * dt).exp();
                }
                particle.advance(grav.acceleration, dt);
                let (rotation, mut dirty_ang) = step_angular(id, local, cx, dt)?;
                if let Some(proxy) = body_proxy(id, cx, local, rotation)? {
                    let (sup, imp) = collide_linear_body(
                        id,
                        proxy,
                        before_pos,
                        body.restitution,
                        &mut particle,
                        &env,
                    );
                    support = sup;
                    spring_impulse = imp;
                }
                if let Some(box_col) = cx.component::<crate::physics::BoxCollider>(id, COLLIDER)?
                    && let Some(ang_ref) = dirty_ang.or_else(|| {
                        cx.component::<AngularBody>(id, ANGULAR_BODY)
                            .ok()
                            .flatten()
                            .map(|a| *a)
                    })
                {
                    let mut ang = ang_ref;
                    let (scale, orig_rot, _) = local.to_scale_rotation_translation();
                    let (obb_sup, spin_changed) = super::collide::resolve_obb_world_contacts(
                        id,
                        *box_col,
                        scale,
                        rotation.unwrap_or(orig_rot),
                        body.restitution,
                        &mut particle,
                        &mut ang,
                        &env,
                    );
                    if support.is_none() {
                        support = obb_sup;
                    }
                    if spin_changed {
                        dirty_ang = Some(ang);
                    }
                }
                ensure!(
                    particle.position.is_finite() && particle.momentum.is_finite(),
                    "non-finite linear motion on entity {id}"
                );
                body.momentum = particle.momentum;
                body.support = support;
                angular_after = dirty_ang;
                Some(SolvedRoot {
                    position: particle.position,
                    rotation,
                })
            } else {
                None
            };
            outcomes.lock().expect("linear outcomes").push(BodyOutcome {
                id,
                local_before: local,
                policy,
                desired,
                body_before,
                body_after: body,
                angular_after,
                simulated,
                support,
                spring_impulse,
            });
            Ok(())
        })?;

        let mut outcomes = outcomes.into_inner().expect("linear outcomes");
        outcomes.sort_unstable_by_key(|o| o.id);

        pairs::resolve(&mut outcomes, cx, query)?;

        for outcome in &outcomes {
            if let Some((plate_id, dv, dy)) = outcome.spring_impulse {
                springs.apply_impulse(plate_id, dv, dy);
            }
        }

        for mut outcome in outcomes {
            if let (Some(sim), Some((_, dy))) =
                (&mut outcome.simulated, springs.snap_delta(outcome.support))
            {
                sim.position.y += dy;
            }
            if outcome.body_after != outcome.body_before {
                cx.set_bound_state(outcome.id, LINEAR_BODY, outcome.body_after)?;
            }
            if let Some(ang) = outcome.angular_after {
                cx.set_bound_state(outcome.id, ANGULAR_BODY, ang)?;
            }
            let resolved = RootMotionRequest::new(outcome.desired)?.resolve_body(
                outcome.policy,
                outcome.local_before,
                outcome.simulated,
            )?;
            if outcome.local_before != resolved {
                cx.set_pose([(outcome.id, resolved)])?;
            }
        }

        springs.commit(cx)
    }
}

pub fn register(schedule: &mut Schedule) -> Result<()> {
    crate::movement::register_scene_hooks();
    let domain =
        crate::sim::FixedDomain::from_movement_config(CLOCK, crate::config::simulation::movement());
    register_dynamic(
        schedule,
        CollisionPublisherSpec {
            domain,
            resource_key: LINEAR_COLLISION,
            actor_component: LINEAR_BODY,
            after: &[],
            reads: &[
                crate::sim::SimulationData::Hierarchy,
                LocalTransformsById,
                Component(COLLIDER),
                Component(CAPSULE),
                Component(crate::physics::HEIGHTFIELD),
                Component(LINEAR_BODY),
                Component(MOTION_POLICY),
                Component(TURNTABLE),
                SimResource(LINEAR_COLLISION),
            ],
            writes: &[SimResource(LINEAR_COLLISION)],
        },
    )?;
    let advance_springs = schedule.claim_shared_integrator(SPRING);
    schedule.add_fixed_system(domain, Arc::new(Integrate { advance_springs }))
}
