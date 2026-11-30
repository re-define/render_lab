//! Character locomotion uses a translation-only body; posed limbs supply contact intents.
//! Supports dynamic multi-plate `SpringSet` reduction and crowd capsule separation.
use super::*;
use crate::{
    engine::SimulationData::{Component, LocalTransformsById, Resource as SimResource},
    movement::character::{PROPOSED, ProposedMotion, RESOLVED, ResolvedMotion},
    physics::{
        CHARACTER_COLLISION, CROWD_SNAPSHOT, Capsule, CharacterProxy, CollisionWorld,
        CrowdSnapshot, PLATE_MASS, Particle, SPRING, SpringSet, SupportFace, Turntables,
    },
};

mod contacts;
mod root;
use root::solve;

pub(super) fn register(systems: &mut CharacterSystems, schedule: &mut Schedule) -> Result<()> {
    schedule.add_fixed_system(character_clock(), Arc::new(Turntables))?;
    systems.register(|actors| Integrate {
        actors: actors.values().cloned().collect(),
    });
    Ok(())
}

pub(super) const BODY: &str = "lab.silver_wolf.body";
const MAX_STEP: f32 = 0.16;
const TRACTION: f32 = 1.4;

fn default_crowd_separation() -> bool {
    true
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct PreviousFace {
    center: Vec3,
    rotation: glam::Quat,
}

impl PreviousFace {
    fn of(face: SupportFace) -> Self {
        Self {
            center: face.center,
            rotation: face.rotation,
        }
    }

    fn pose(self) -> (Vec3, glam::Quat) {
        (self.center, self.rotation)
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Body {
    pub particle: Particle,
    pub gravity: f32,
    pub jump_impulse: f32,
    pub support: Option<Id>,
    pub flight_time: f32,
    pub landing_impulse: f32,
    pub palm_impulse: f32,
    #[serde(default)]
    pub capsule: Capsule,
    #[serde(default = "default_crowd_separation")]
    pub crowd_separation: bool,
    #[serde(default)]
    previous_faces: Vec<(Id, PreviousFace)>,
    #[serde(default)]
    base_velocity: Vec3,
}

impl Body {
    pub fn new(at: Vec3) -> Self {
        Self {
            particle: Particle {
                position: at,
                momentum: Vec3::ZERO,
                mass: 48.,
            },
            gravity: 9.81,
            jump_impulse: 137.34,
            support: None,
            flight_time: 0.,
            landing_impulse: 0.,
            palm_impulse: 0.,
            capsule: Capsule::default(),
            crowd_separation: true,
            previous_faces: Vec::new(),
            base_velocity: Vec3::ZERO,
        }
    }

    pub(super) fn remap_supports(&mut self, map: impl Fn(Id) -> Id) {
        self.support = self.support.map(&map);
        for (id, _) in &mut self.previous_faces {
            *id = map(*id);
        }
    }

    pub(super) fn forget_support(&mut self, removed: Id) {
        if self.support == Some(removed) {
            self.support = None;
            self.base_velocity = Vec3::ZERO;
        }
        self.previous_faces.retain(|(id, _)| *id != removed);
    }

    pub fn reset_motion(&mut self, at: Vec3) {
        self.particle.position = at;
        self.particle.momentum = Vec3::ZERO;
        self.support = None;
        self.flight_time = 0.;
        self.landing_impulse = 0.;
        self.palm_impulse = 0.;
        self.base_velocity = Vec3::ZERO;
        self.previous_faces.clear();
    }

    pub fn validate(&self) -> Result<()> {
        self.capsule.validate()?;
        ensure!(
            self.particle.position.is_finite()
                && self.particle.momentum.is_finite()
                && self.particle.mass.is_finite()
                && self.particle.mass > 0.
                && self.base_velocity.is_finite()
                && self.previous_faces.iter().all(|(_, prior)| {
                    let (p, q) = prior.pose();
                    p.is_finite() && q.is_finite() && q.is_normalized()
                })
                && self.gravity.is_finite()
                && self.gravity > 0.
                && self.jump_impulse.is_finite()
                && self.jump_impulse > 0.,
            "invalid character dynamics"
        );
        Ok(())
    }
}

pub(super) struct Integrate {
    pub actors: Vec<Arc<Stage>>,
}

struct Solved {
    actor: Id,
    step: u64,
    blocking_normal: Option<Vec3>,
    request: RootMotionRequest,
    before: Mat4,
    policy: MotionPolicy,
    body: Body,
    contact: Option<Contact>,
    spring_impulse: Option<(Id, f32, f32)>,
    faces: Vec<SupportFace>,
}

impl SimulationSystem for Integrate {
    fn order(&self) -> SystemOrder {
        SystemOrder {
            key: Some(BODY),
            after: &[PLAYER, CHARACTER_COLLISION],
        }
    }

    fn access(&self) -> SystemAccess {
        SystemAccess {
            name: "Character momentum and support impulses",
            reads: &[
                Component(MOTION_POLICY),
                Component(BODY),
                Component(PROPOSED),
                Component(RESOLVED),
                SimResource(CHARACTER_COLLISION),
                SimResource(CROWD_SNAPSHOT),
                Component(SETTING),
                Component(SPRING),
                LocalTransformsById,
            ],
            writes: &[
                Component(RESOLVED),
                Component(BODY),
                Component(SETTING),
                Component(SPRING),
                SimResource(CROWD_SNAPSHOT),
                LocalTransformsById,
            ],
        }
    }

    fn transform_targets(&self, bindings: &TransformBindings<'_>) -> Result<TransformTargets> {
        let mut ids: Vec<Id> = self.actors.iter().map(|s| s.actor).collect();
        ids.extend_from_slice(bindings.component_owners(SPRING)?);
        Ok(TransformTargets {
            reads: ids.clone(),
            writes: ids,
        })
    }

    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        if self.actors.is_empty() {
            return Ok(());
        }
        let query = cx
            .resource::<CollisionWorld>(CHARACTER_COLLISION)?
            .context("missing collision snapshot")?;

        // 1. Pre-predict every Spring plate in the world once per substep.
        let mut springs = SpringSet::predict(cx, dt, true)?;

        // 2. Solve all character roots in parallel against the immutable snapshot.
        let solved_mutex = std::sync::Mutex::new(Vec::with_capacity(self.actors.len()));
        cx.for_each_parallel(&self.actors, |stage, cx| {
            let result = solve(stage, cx, dt, &springs, query)?;
            solved_mutex.lock().expect("character solved").push(result);
            Ok(())
        })?;
        let mut solved = solved_mutex.into_inner().expect("character solved");
        solved.sort_unstable_by_key(|r| r.actor);

        // 3. Deterministically reduce spring impulses across all occupants.
        for result in &solved {
            if let Some((plate_id, dv, dy)) = result.spring_impulse {
                springs.apply_impulse(plate_id, dv, dy);
            }
        }

        // 4. Crowd horizontal capsule-vs-capsule separation in world space (for simulated actors).
        if solved.len() > 1 {
            let frames: Vec<Mat4> = solved.iter().map(|r| query.parent_world(r.actor)).collect();
            let mut world_positions: Vec<Vec3> = solved
                .iter()
                .zip(&frames)
                .map(|(r, f)| f.transform_point3(r.body.particle.position))
                .collect();
            let mut pushed = vec![Vec3::ZERO; solved.len()];
            for i in 0..solved.len() {
                if solved[i].policy.physics != PhysicsParticipation::Simulated
                    || !solved[i].body.crowd_separation
                {
                    continue;
                }
                for j in (i + 1)..solved.len() {
                    if solved[j].policy.physics != PhysicsParticipation::Simulated
                        || !solved[j].body.crowd_separation
                    {
                        continue;
                    }
                    let pa = world_positions[i] + pushed[i];
                    let pb = world_positions[j] + pushed[j];
                    let cap_a = solved[i].body.capsule;
                    let cap_b = solved[j].body.capsule;
                    if pa.y + cap_a.height <= pb.y || pb.y + cap_b.height <= pa.y {
                        continue;
                    }
                    let min_dist = cap_a.radius + cap_b.radius;
                    let diff = Vec3::new(pa.x - pb.x, 0., pa.z - pb.z);
                    let dist_sq = diff.length_squared();
                    if dist_sq < min_dist * min_dist {
                        let dist = dist_sq.sqrt();
                        let dir = if dist > 1e-5 { diff / dist } else { Vec3::X };
                        let overlap = min_dist - dist;
                        let ma = solved[i].body.particle.mass;
                        let mb = solved[j].body.particle.mass;
                        let inv_total = 1. / (ma + mb);
                        pushed[i] += dir * (overlap * mb * inv_total);
                        pushed[j] -= dir * (overlap * ma * inv_total);
                    }
                }
            }
            for ((r, frame), (wp, delta)) in solved
                .iter_mut()
                .zip(&frames)
                .zip(world_positions.iter_mut().zip(pushed))
            {
                if delta != Vec3::ZERO {
                    *wp += delta;
                    let inv = frame.inverse();
                    let local_delta = inv.transform_vector3(delta);
                    r.body.particle.position += local_delta;
                    let n = local_delta.normalize_or_zero();
                    let inward = r.body.particle.momentum.dot(n);
                    if inward < 0. {
                        r.body.particle.momentum -= n * inward;
                    }
                }
            }
        }

        // 5. Commit resolved characters, adjusted spring plate faces, and CrowdSnapshot.
        let mut crowd_proxies = Vec::with_capacity(solved.len());
        for mut result in solved {
            if result.policy.physics == PhysicsParticipation::Simulated
                && let Some((_, dy)) = springs.snap_delta(result.body.support)
            {
                result.body.particle.position.y += dy;
            }
            for (&plate_id, sp) in springs.iter() {
                if sp.local.w_axis.y != sp.predicted_y {
                    let final_face = query
                        .spring_face_for(result.actor, plate_id, sp.local, 0.65)
                        .context("missing final plate face")?;
                    if let Some((_, last)) = result
                        .body
                        .previous_faces
                        .iter_mut()
                        .find(|(k, _)| *k == plate_id)
                    {
                        *last = PreviousFace::of(final_face);
                    }
                    for f in &mut result.faces {
                        if f.id == plate_id {
                            let twist = (f.velocity, f.angular_velocity);
                            *f = final_face;
                            (f.velocity, f.angular_velocity) = twist;
                        }
                    }
                }
            }

            let simulated = (result.policy.physics == PhysicsParticipation::Simulated)
                .then_some(result.body.particle.position);
            let root = result
                .request
                .resolve(result.policy, result.before, simulated)?;
            if root != result.before {
                cx.set_pose([(result.actor, root)])?;
            }
            let velocity = (root.w_axis.truncate() - result.before.w_axis.truncate()) / dt;
            if result.policy.physics != PhysicsParticipation::Off {
                let frame = query.parent_world(result.actor);
                crowd_proxies.push(CharacterProxy {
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
                    gravity: if result.policy.physics == PhysicsParticipation::Simulated {
                        Vec3::NEG_Y * result.body.gravity
                    } else {
                        Vec3::ZERO
                    },
                    support: result.body.support,
                    support_velocity,
                    blocking_normal: result.blocking_normal,
                    surfaces: result.faces.into(),
                },
            )?;
            cx.set_bound_state(result.actor, BODY, result.body)?;
            if let Some(contact) = result.contact {
                cx.set_bound_state(result.actor, SETTING, contact)?;
            }
        }

        cx.set_resource(CROWD_SNAPSHOT, CrowdSnapshot(Arc::new(crowd_proxies)))?;
        springs.commit(cx)
    }
}
