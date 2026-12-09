//! Character mover systems: the per-clock collision snapshot, turntable drives and the
//! parallel root solver with deterministic spring-plate reduction and crowd separation.
use super::{
    CHARACTER_BODY, PROPOSED, RESOLVED, ResolvedMotion,
    body::{CharacterBody, PreviousFace},
    solve::{Solved, solve},
};
use crate::{
    physics::{
        CHARACTER_COLLISION, CROWD_SNAPSHOT, CharacterProxy, CollisionPublisherSpec,
        CollisionWorld, CrowdSnapshot, SPRING, SeparationBody, SpringSet, TURNTABLE, Turntables,
        separate_capsules, world::register_bound,
    },
    scene::{MOTION_POLICY, PhysicsParticipation, World},
    sim::{
        FixedDomain, Schedule,
        SimulationData::{self, Component, LocalTransformsById, Resource as SimResource},
        SimulationSystem, SystemAccess, SystemContext, SystemOrder, TransformBindings,
        TransformTargets,
    },
};
use anyhow::{Context, Result};
use glam::{Mat4, Vec3};
use std::sync::Arc;

/// Where and after which producers the character mover runs.
#[derive(Clone, Copy)]
pub struct CharacterPhysics {
    pub domain: FixedDomain,
    pub modes: &'static [super::modes::ModeDefinition],
    /// Component marking active actors on this clock (defaults to `CHARACTER_BODY`).
    /// Scenes that support detaching an actor to another clock can pass a scene-specific marker.
    pub actor_component: &'static str,
    /// System keys that publish `ProposedMotion` on this clock (the mover runs after them).
    pub producers: &'static [&'static str],
}

impl CharacterPhysics {
    pub const fn new(domain: FixedDomain, producers: &'static [&'static str]) -> Self {
        Self {
            domain,
            modes: &[],
            actor_component: CHARACTER_BODY,
            producers,
        }
    }

    pub const fn with_actor_component(mut self, component: &'static str) -> Self {
        self.actor_component = component;
        self
    }
}

const DEFAULT_READS: &[SimulationData] = &[
    Component(crate::movement::linear::LINEAR_BODY),
    Component(crate::physics::ANGULAR_BODY),
    Component(crate::scene::keys::RAGDOLL_OWNER),
    Component(MOTION_POLICY),
    Component(CHARACTER_BODY),
    Component(PROPOSED),
    Component(RESOLVED),
    Component(SPRING),
    Component(crate::physics::GRAVITY_VOLUME),
    SimResource(CHARACTER_COLLISION),
    SimResource(CROWD_SNAPSHOT),
    LocalTransformsById,
];

/// Install turntable drives, the character collision snapshot and the root solver on
/// `spec.domain`. Any entity owning `spec.actor_component` (and `CharacterBody`) with a
/// `ProposedMotion` is simulated.
pub fn install(world: &World, schedule: &mut Schedule, spec: CharacterPhysics) -> Result<()> {
    crate::movement::register_scene_hooks();
    super::modes::validate_registry(spec.modes)?;
    schedule.add_fixed_system(spec.domain, Arc::new(Turntables))?;
    register_collision(world, schedule, spec.domain, spec.actor_component)?;
    let advance_springs = schedule.claim_shared_integrator(SPRING);
    schedule.add_fixed_system(
        spec.domain,
        Arc::new(CharacterMover {
            actor_component: spec.actor_component,
            modes: spec.modes,
            advance_springs,
            after: spec
                .producers
                .iter()
                .copied()
                .chain([CHARACTER_COLLISION])
                .collect(),
            reads: DEFAULT_READS
                .iter()
                .copied()
                .chain(
                    (spec.actor_component != CHARACTER_BODY)
                        .then_some(Component(spec.actor_component)),
                )
                .collect(),
        }),
    )
}

/// Publish `CHARACTER_COLLISION` for every `actor_component` owner on `domain` after turntables move.
pub fn register_collision(
    world: &World,
    schedule: &mut Schedule,
    domain: FixedDomain,
    actor_component: &'static str,
) -> Result<()> {
    register_bound(
        world,
        schedule,
        CollisionPublisherSpec {
            domain,
            resource_key: CHARACTER_COLLISION,
            actor_component,
            after: &[TURNTABLE],
            reads: &[
                LocalTransformsById,
                Component(crate::physics::COLLIDER),
                Component(crate::physics::CAPSULE),
                Component(crate::physics::HEIGHTFIELD),
                Component(MOTION_POLICY),
                Component(TURNTABLE),
                SimResource(CHARACTER_COLLISION),
            ],
            writes: &[SimResource(CHARACTER_COLLISION)],
        },
    )
}

struct CharacterMover {
    advance_springs: bool,
    modes: &'static [super::modes::ModeDefinition],
    actor_component: &'static str,
    after: Box<[&'static str]>,
    reads: Box<[SimulationData]>,
}

impl SimulationSystem for CharacterMover {
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder {
            key: Some(CHARACTER_BODY),
            after: &self.after,
        }
    }

    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Character mover",
            reads: &self.reads,
            writes: &[
                Component(RESOLVED),
                Component(crate::movement::linear::LINEAR_BODY),
                Component(crate::physics::ANGULAR_BODY),
                Component(CHARACTER_BODY),
                Component(SPRING),
                SimResource(CROWD_SNAPSHOT),
                LocalTransformsById,
            ],
        }
    }

    fn transform_targets(&self, bindings: &TransformBindings<'_>) -> Result<TransformTargets> {
        let mut ids = bindings.component_owners(self.actor_component)?.to_vec();
        ids.extend_from_slice(bindings.component_owners(SPRING)?);
        Ok(TransformTargets {
            reads: ids.clone(),
            writes: ids,
        })
    }

    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        let actors = cx.component_owners(self.actor_component)?;
        if dt == 0. {
            return Ok(());
        }
        if actors.is_empty() {
            return SpringSet::predict(cx, dt, self.advance_springs)?.commit(cx);
        }
        let query = cx
            .resource::<CollisionWorld>(CHARACTER_COLLISION)?
            .context("missing character collision snapshot")?;

        // 1. Predict every spring plate once per substep.
        let mut springs = SpringSet::predict(cx, dt, self.advance_springs)?;

        // 2. Solve all roots in parallel against the immutable snapshot.
        let mut solved = cx.filter_map_parallel(actors, |&actor, cx| {
            if !cx.region_contact_ready(actor)
                || cx
                    .component::<crate::scene::Id>(actor, crate::scene::keys::RAGDOLL_OWNER)?
                    .is_some()
            {
                return Ok(None);
            }
            solve(actor, cx, dt, &springs, query, self.modes)
        })?;

        // 3. Deterministically reduce spring impulses across all occupants.
        for result in &solved {
            if let Some((plate_id, dv, dy)) = result.spring_impulse {
                springs.apply_impulse(plate_id, dv, dy);
            }
        }

        super::contact::commit(cx, solved.iter().flat_map(|r| r.reactions.iter().copied()))?;

        // 4. Horizontal capsule separation in world space between simulated characters.
        let frames = separate_crowd(&mut solved, query);

        // 5. Commit roots, refreshed plate faces, resolved exchanges and the crowd snapshot.
        let mut crowd = Vec::with_capacity(solved.len());
        let mut root_poses = Vec::with_capacity(solved.len());
        let mut resolved_batch = Vec::with_capacity(solved.len());
        let mut body_batch = Vec::with_capacity(solved.len());
        for (result, frame) in solved.into_iter().zip(frames) {
            commit(
                result,
                frame,
                dt,
                &springs,
                query,
                &mut crowd,
                &mut root_poses,
                &mut resolved_batch,
                &mut body_batch,
            )?;
        }
        if !root_poses.is_empty() {
            cx.set_pose(root_poses)?;
        }
        cx.set_bound_state_batch(RESOLVED, resolved_batch)?;
        cx.set_bound_state_batch(CHARACTER_BODY, body_batch)?;
        cx.set_spatial_resource(CROWD_SNAPSHOT, CrowdSnapshot::new(crowd))?;
        springs.commit(cx)
    }
}

fn separate_crowd(solved: &mut [Solved], query: &CollisionWorld) -> Vec<Mat4> {
    #[cfg(test)]
    let _timer = crate::cpu_probe::time("Mover separate crowd");
    let frames: Vec<Mat4> = solved.iter().map(|r| query.parent_world(r.actor)).collect();
    if solved.len() < 2 {
        return frames;
    }
    let bodies: Vec<SeparationBody> = solved
        .iter()
        .zip(&frames)
        .map(|(r, f)| SeparationBody {
            position: f.transform_point3(r.body.particle.position),
            radius: r.body.capsule.radius,
            height: r.body.capsule.height,
            mass: r.body.particle.mass,
            enabled: r.policy.physics == PhysicsParticipation::Simulated && r.body.crowd_separation,
        })
        .collect();
    for ((r, frame), delta) in solved
        .iter_mut()
        .zip(&frames)
        .zip(separate_capsules(&bodies))
    {
        if delta == Vec3::ZERO {
            continue;
        }
        let local_delta = if *frame == Mat4::IDENTITY {
            delta
        } else {
            frame.inverse().transform_vector3(delta)
        };
        r.body.particle.position += local_delta;
        let n = local_delta.normalize_or_zero();
        let inward = r.body.particle.momentum.dot(n);
        if inward < 0. {
            r.body.particle.momentum -= n * inward;
        }
        // Post-separation wall clamping: ensure horizontal crowd pushout never drives a
        // character inside a non-walkable solid wall collider.
        let world_pos = frame.transform_point3(r.body.particle.position);
        let hits = query.overlap_capsule(
            r.body.capsule,
            world_pos,
            crate::physics::QueryFilter {
                layers: r.body.capsule.mask,
                exclude: Some(r.actor),
                sensors: false,
                solids: true,
            },
        );
        let mut wall_push = Vec3::ZERO;
        for hit in hits {
            if hit.depth > 1e-4 && hit.normal.y.abs() < r.body.settings.walkable_normal_y {
                let horiz = Vec3::new(hit.normal.x, 0., hit.normal.z).normalize_or_zero();
                wall_push += horiz * hit.depth;
            }
        }
        if wall_push.length_squared() > 1e-10 {
            let local_push = if *frame == Mat4::IDENTITY {
                wall_push
            } else {
                frame.inverse().transform_vector3(wall_push)
            };
            r.body.particle.position += local_push;
            let wn = local_push.normalize_or_zero();
            let into_wall = r.body.particle.momentum.dot(wn);
            if into_wall < 0. {
                r.body.particle.momentum -= wn * into_wall;
            }
        }
    }
    frames
}

#[allow(clippy::too_many_arguments)]
fn commit(
    mut result: Solved,
    frame: Mat4,
    dt: f32,
    springs: &SpringSet,
    query: &CollisionWorld,
    crowd: &mut Vec<CharacterProxy>,
    root_poses: &mut Vec<(crate::scene::Id, Mat4)>,
    resolved_batch: &mut Vec<(crate::scene::Id, ResolvedMotion)>,
    body_batch: &mut Vec<(crate::scene::Id, CharacterBody)>,
) -> Result<()> {
    #[cfg(test)]
    let _timer = crate::cpu_probe::time("Mover stage one root");
    let simulated = result.policy.physics == PhysicsParticipation::Simulated;
    if simulated && let Some((_, dy)) = springs.snap_delta(result.body.support) {
        result.body.particle.position.y += dy;
    }
    // Only plates this actor sampled can need a refreshed face: O(local faces), not O(plates).
    for f in &mut result.faces {
        let Some(sp) = springs.get(f.id) else {
            continue;
        };
        if sp.local.w_axis.y == sp.predicted_y {
            continue;
        }
        let final_face = query
            .spring_face_for(
                result.actor,
                f.id,
                sp.local,
                result.body.settings.walkable_normal_y,
            )
            .context("missing final plate face")?;
        if let Some((_, last)) = result
            .body
            .previous_faces
            .iter_mut()
            .find(|(k, _)| *k == f.id)
        {
            *last = PreviousFace::of(final_face);
        }
        let twist = (f.velocity, f.angular_velocity);
        *f = final_face;
        (f.velocity, f.angular_velocity) = twist;
    }
    let root = result.request.resolve(
        result.policy,
        result.before,
        simulated.then_some(result.body.particle.position),
    )?;
    if let Some(sensors) = &mut result.body.sensors {
        let sole = frame.transform_point3(root.w_axis.truncate());
        sensors.update(query, result.actor, result.body.capsule, sole);
    }
    if root != result.before {
        root_poses.push((result.actor, root));
    }
    let velocity = (root.w_axis.truncate() - result.before.w_axis.truncate()) / dt;
    if result.policy.physics != PhysicsParticipation::Off {
        crowd.push(CharacterProxy {
            id: result.actor,
            world_pos: frame.transform_point3(root.w_axis.truncate()),
            world_vel: frame.transform_vector3(velocity),
            radius: result.body.capsule.radius,
            height: result.body.capsule.height,
            crowd_separation: result.body.crowd_separation,
        });
    }
    let support_velocity = result
        .body
        .support
        .and_then(|id| result.faces.iter().find(|f| f.id == id))
        .map_or(Vec3::ZERO, |f| f.velocity_at(root.w_axis.truncate()));
    resolved_batch.push((
        result.actor,
        ResolvedMotion {
            step: result.step,
            root_local: root,
            velocity,
            gravity: if simulated {
                result.effective_gravity
            } else {
                Vec3::ZERO
            },
            support: result.body.support,
            support_velocity,
            blocking_normal: result.blocking_normal,
            surfaces: result.faces.into(),
            events: result.events,
        },
    ));
    body_batch.push((result.actor, result.body));
    Ok(())
}
