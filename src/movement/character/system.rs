//! Character mover systems: the per-clock collision snapshot, turntable drives and the
//! parallel root solver with deterministic spring-plate reduction and crowd separation.
use super::{
    CHARACTER_BODY, PROPOSED, RESOLVED, ResolvedMotion,
    body::{CharacterBody, PreviousFace},
    solve::{Solved, solve},
};
use crate::{
    engine::{
        FixedDomain, Schedule,
        SimulationData::{self, Component, LocalTransformsById, Resource as SimResource},
        SimulationSystem, SystemAccess, SystemContext, SystemOrder, TransformBindings,
        TransformTargets,
    },
    physics::{
        CHARACTER_COLLISION, CROWD_SNAPSHOT, CharacterProxy, CollisionPublisherSpec,
        CollisionWorld, CrowdSnapshot, SPRING, SeparationBody, SpringSet, TURNTABLE, Turntables,
        separate_capsules, world::register_bound,
    },
    scene::{MOTION_POLICY, PhysicsParticipation, World},
};
use anyhow::{Context, Result};
use glam::{Mat4, Vec3};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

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
    Component(crate::animation::playback::ragdoll::OWNER),
    Component(MOTION_POLICY),
    Component(CHARACTER_BODY),
    Component(PROPOSED),
    Component(RESOLVED),
    Component(SPRING),
    SimResource(CHARACTER_COLLISION),
    SimResource(CROWD_SNAPSHOT),
    LocalTransformsById,
];

/// Interned static slices so repeated `install()` calls across scene loads never leak memory.
fn intern_after(producers: &[&'static str]) -> &'static [&'static str] {
    static CACHE: Mutex<BTreeMap<Vec<&'static str>, &'static [&'static str]>> =
        Mutex::new(BTreeMap::new());
    let mut key = producers.to_vec();
    key.push(CHARACTER_COLLISION);
    let mut cache = CACHE.lock().expect("character mover order cache");
    cache
        .entry(key)
        .or_insert_with_key(|k| Box::leak(k.clone().into_boxed_slice()))
}

fn intern_reads(actor_component: &'static str) -> &'static [SimulationData] {
    if actor_component == CHARACTER_BODY {
        return DEFAULT_READS;
    }
    static CACHE: Mutex<BTreeMap<&'static str, &'static [SimulationData]>> =
        Mutex::new(BTreeMap::new());
    let mut cache = CACHE.lock().expect("character mover reads cache");
    cache.entry(actor_component).or_insert_with(|| {
        let mut list = DEFAULT_READS.to_vec();
        list.push(Component(actor_component));
        Box::leak(list.into_boxed_slice())
    })
}

/// Install turntable drives, the character collision snapshot and the root solver on
/// `spec.domain`. Any entity owning `spec.actor_component` (and `CharacterBody`) with a
/// `ProposedMotion` is simulated.
pub fn install(world: &World, schedule: &mut Schedule, spec: CharacterPhysics) -> Result<()> {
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
            after: intern_after(spec.producers),
            reads: intern_reads(spec.actor_component),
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
    after: &'static [&'static str],
    reads: &'static [SimulationData],
}

impl SimulationSystem for CharacterMover {
    fn order(&self) -> SystemOrder {
        SystemOrder {
            key: Some(CHARACTER_BODY),
            after: self.after,
        }
    }

    fn access(&self) -> SystemAccess {
        SystemAccess {
            name: "Character mover",
            reads: self.reads,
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
        let solved = std::sync::Mutex::new(Vec::with_capacity(actors.len()));
        cx.for_each_parallel(actors, |&actor, cx| {
            if !cx.region_contact_ready(actor)
                || cx
                    .component::<crate::scene::Id>(
                        actor,
                        crate::animation::playback::ragdoll::OWNER,
                    )?
                    .is_some()
            {
                return Ok(());
            }
            if let Some(result) = solve(actor, cx, dt, &springs, query, self.modes)? {
                solved.lock().expect("character solved").push(result);
            }
            Ok(())
        })?;
        let mut solved = solved.into_inner().expect("character solved");
        solved.sort_unstable_by_key(|r| r.actor);

        // 3. Deterministically reduce spring impulses across all occupants.
        for result in &solved {
            if let Some((plate_id, dv, dy)) = result.spring_impulse {
                springs.apply_impulse(plate_id, dv, dy);
            }
        }

        super::contact::commit(cx, solved.iter().flat_map(|r| r.reactions.iter().copied()))?;

        // 4. Horizontal capsule separation in world space between simulated characters.
        separate_crowd(&mut solved, query);

        // 5. Commit roots, refreshed plate faces, resolved exchanges and the crowd snapshot.
        let mut crowd = Vec::with_capacity(solved.len());
        for result in solved {
            commit(result, dt, &springs, query, &mut crowd, cx)?;
        }
        cx.set_resource(CROWD_SNAPSHOT, CrowdSnapshot::new(crowd))?;
        springs.commit(cx)
    }
}

fn separate_crowd(solved: &mut [Solved], query: &CollisionWorld) {
    #[cfg(test)]
    let _timer = crate::cpu_probe::time("Mover separate crowd");
    if solved.len() < 2 {
        return;
    }
    let frames: Vec<Mat4> = solved.iter().map(|r| query.parent_world(r.actor)).collect();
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
        let local_delta = frame.inverse().transform_vector3(delta);
        r.body.particle.position += local_delta;
        let n = local_delta.normalize_or_zero();
        let inward = r.body.particle.momentum.dot(n);
        if inward < 0. {
            r.body.particle.momentum -= n * inward;
        }
    }
}

fn commit(
    mut result: Solved,
    dt: f32,
    springs: &SpringSet,
    query: &CollisionWorld,
    crowd: &mut Vec<CharacterProxy>,
    cx: &mut SystemContext<'_>,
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
        let sole = query
            .parent_world(result.actor)
            .transform_point3(root.w_axis.truncate());
        sensors.update(query, result.actor, result.body.capsule, sole);
    }
    if root != result.before {
        cx.set_pose([(result.actor, root)])?;
    }
    let velocity = (root.w_axis.truncate() - result.before.w_axis.truncate()) / dt;
    if result.policy.physics != PhysicsParticipation::Off {
        let frame = query.parent_world(result.actor);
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
    cx.set_bound_state(
        result.actor,
        RESOLVED,
        ResolvedMotion {
            step: result.step,
            root_local: root,
            velocity,
            gravity: if simulated {
                Vec3::NEG_Y * result.body.gravity
            } else {
                Vec3::ZERO
            },
            support: result.body.support,
            support_velocity,
            blocking_normal: result.blocking_normal,
            surfaces: result.faces.into(),
            events: result.events,
        },
    )?;
    cx.set_bound_state::<CharacterBody>(result.actor, CHARACTER_BODY, result.body)
}
