//! Positional ragdoll for a parent-ordered skeleton on a fixed physics clock.
//! All physical coordinates use the actor parent's frame.
use super::*;
use crate::physics::{
    BoxCollider, CHARACTER_COLLISION, COLLIDER, CollisionWorld, PhysicsBackend,
    articulation::ContactBox, world::queries::WORLD_QUERY,
};
use glam::{Mat4, Quat, Vec3};
use std::sync::RwLock;

pub(crate) const OWNER: &str = crate::scene::keys::RAGDOLL_OWNER;
pub(crate) const SIMULATION: &str = "animation.ragdoll_simulation";
pub const CLOCK: &str = "animation.ragdoll";

/// Decoupled root-motion handoff adapter registered by `crate::movement` so `animation`
/// never imports `movement` directly.
pub type RagdollRootAdapter = crate::scene::hooks::RootMotionAdapter;

static ROOT_ADAPTER: RwLock<Option<RagdollRootAdapter>> = RwLock::new(None);

/// Register the root-motion handoff adapter for ragdoll entry/recovery.
pub fn register_root_adapter(adapter: RagdollRootAdapter) {
    *ROOT_ADAPTER.write().unwrap() = Some(adapter);
}

fn current_adapter() -> Option<RagdollRootAdapter> {
    (*ROOT_ADAPTER.read().unwrap()).or_else(crate::scene::hooks::root_motion_adapter)
}

pub(super) fn restore(w: &mut World) -> Result<()> {
    w.hydrate_components::<Id>(OWNER)?;
    w.hydrate_components::<Simulation>(SIMULATION)
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Joint {
    pub entity: Id,
    pub mass: f32,
    pub radius: f32,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Profile {
    /// The Mover root. The first joint must be its child and is used as the pelvis on recovery.
    pub actor: Id,
    pub joints: Vec<Joint>,
    /// Scene box colliders accepted as contacts, evaluated in their current transforms.
    pub colliders: Vec<Id>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Particle {
    parent: Option<usize>,
    length: f32,
    position: Vec3,
    velocity: Vec3,
    initial: TransformTRS,
}

#[derive(Clone, Serialize, Deserialize)]
struct Simulation {
    profile: Profile,
    points: Vec<Particle>,
    root: TransformTRS,
    pelvis_offset: Vec3,
}

pub(super) fn remap_references(e: &mut Entity, map: &dyn Fn(Id) -> Id) -> Result<()> {
    super::remap_component(e, OWNER, |id: &mut Id| *id = map(*id))?;
    super::remap_component(e, SIMULATION, |s: &mut Simulation| {
        s.profile.actor = map(s.profile.actor);
        for joint in &mut s.profile.joints {
            joint.entity = map(joint.entity);
        }
        for collider in &mut s.profile.colliders {
            *collider = map(*collider);
        }
    })
}
pub(crate) fn rebase_player(w: &mut World, id: Id, shift: Vec3) -> Result<()> {
    if let Some(s) = w.typed_component::<Simulation>(id, SIMULATION)? {
        if w.entities
            .get(&s.profile.actor)
            .is_none_or(|a| a.parent.is_some())
        {
            return Ok(());
        }
        let mut s = s.into_owned();
        s.root.translation -= shift;
        for p in &mut s.points {
            p.position -= shift;
            p.initial.translation -= shift;
        }
        w.set_typed_component(id, SIMULATION, s);
    }
    Ok(())
}

fn model(w: &World, id: Id) -> Result<Mat4> {
    resolve_model(id, |node| {
        let e = w.entities.get(&node).context("missing ragdoll entity")?;
        Ok((e.local, e.parent))
    })
}
fn resolve_model(id: Id, mut lookup: impl FnMut(Id) -> Result<(Mat4, Option<Id>)>) -> Result<Mat4> {
    let mut m = Mat4::IDENTITY;
    let mut current = Some(id);
    let mut seen = BTreeSet::new();
    while let Some(next) = current {
        ensure!(seen.insert(next), "cycle in ragdoll hierarchy");
        let (local, parent) = lookup(next)?;
        m = local * m;
        current = parent;
    }
    ensure!(
        m.is_finite() && m.determinant().abs() > f32::EPSILON,
        "singular ragdoll frame"
    );
    Ok(m)
}

/// Take sole ownership of root and pose, inheriting Mover velocity plus the supplied impulse velocity.
pub fn begin(w: &mut World, player: Id, profile: Profile, velocity: Vec3) -> Result<()> {
    let mut s = state(w, player)?;
    let mut binding = w
        .typed_component::<Binding>(player, BINDING)?
        .context("missing animation binding")?
        .into_owned();
    ensure!(
        velocity.is_finite() && !profile.joints.is_empty(),
        "invalid ragdoll velocity or empty skeleton"
    );
    let actor = profile.actor;
    ensure!(
        !w.entities.has_component(player, SIMULATION) && !w.entities.has_component(actor, OWNER),
        "ragdoll already active"
    );
    ensure!(
        !binding.rest.contains_key(&actor),
        "animated joint hierarchy must begin below the Mover root"
    );
    let body_velocity = current_adapter()
        .map(|a| (a.read_velocity)(w, actor))
        .transpose()?
        .flatten();
    ensure!(
        w.root_provider(actor).is_none() || body_velocity.is_some(),
        "ragdoll requires a free or character-owned root"
    );
    let v = velocity + body_velocity.unwrap_or(Vec3::ZERO);
    let root = TransformTRS::from_mat4(
        w.entities
            .get(&actor)
            .context("missing ragdoll root")?
            .local,
    );
    let joint_ids: BTreeSet<_> = profile
        .joints
        .iter()
        .map(|j| j.entity)
        .chain([actor])
        .collect();
    for &other in w.entities.component_owners(BINDING) {
        if other == player {
            continue;
        }
        let owner = w
            .typed_component::<Binding>(other, BINDING)?
            .context("missing animation binding")?;
        ensure!(
            !owner.rest.keys().any(|id| joint_ids.contains(id)),
            "ragdoll overlaps animation player {other}"
        );
    }
    let mut indices = BTreeMap::new();
    let mut points: Vec<Particle> = Vec::new();
    let mut frames = Vec::new();
    for (i, j) in profile.joints.iter().enumerate() {
        ensure!(
            j.mass.is_finite()
                && j.mass > 0.
                && j.radius.is_finite()
                && j.radius > 0.
                && !indices.contains_key(&j.entity)
                && j.entity != actor,
            "invalid or duplicate ragdoll joint {}",
            j.entity
        );
        let e = w.entities.get(&j.entity).context("missing ragdoll joint")?;
        let p = e.parent.context("ragdoll joint lacks a parent")?;
        let parent = if i == 0 {
            ensure!(p == actor, "pelvis must be a child of the Mover root");
            None
        } else {
            Some(
                *indices
                    .get(&p)
                    .context("ragdoll parents must precede their children")?,
            )
        };
        let frame = parent.map_or(root.to_mat4(), |p: usize| frames[p]) * e.local;
        let initial = TransformTRS::from_mat4(frame);
        ensure!(
            frame.is_finite()
                && frame.determinant().abs() > f32::EPSILON
                && initial.rotation.is_finite(),
            "invalid ragdoll joint frame"
        );
        let length = parent.map_or(0., |p| initial.translation.distance(points[p].position));
        ensure!(
            parent.is_none() || length > f32::EPSILON,
            "zero-length ragdoll joint"
        );
        binding
            .rest
            .entry(j.entity)
            .or_insert(read_pose(w, j.entity)?);
        indices.insert(j.entity, i);
        points.push(Particle {
            parent,
            length,
            position: initial.translation,
            velocity: v,
            initial,
        });
        frames.push(frame);
    }
    for &collider in &profile.colliders {
        w.typed_component::<BoxCollider>(collider, COLLIDER)?
            .context("missing ragdoll box collider")?
            .validate()?;
        model(w, collider)?;
    }
    let pelvis_offset = points[0].position - root.translation;
    s.events.clear();
    w.set_typed_component(player, PLAYER, s);
    w.set_typed_component(player, BINDING, binding);
    w.set_typed_component(
        player,
        SIMULATION,
        Simulation {
            profile,
            points,
            root,
            pelvis_offset,
        },
    );
    w.set_typed_component(actor, OWNER, player);
    Ok(())
}

/// Return the root to its Mover at the current pelvis position and carry its resolved velocity.
/// The clip resumes from its interrupted time, fading from the last physical pose.
pub fn recover(w: &mut World, player: Id, fade_seconds: f32) -> Result<Vec3> {
    let sim = w
        .typed_component::<Simulation>(player, SIMULATION)?
        .context("ragdoll is inactive")?;
    let actor = sim.profile.actor;
    let v = sim
        .points
        .first()
        .context("missing ragdoll pelvis")?
        .velocity;
    let s = state(w, player)?;
    let local = w
        .entities
        .get(&actor)
        .context("missing ragdoll root")?
        .local;
    start(w, player, s.clip, fade_seconds, s.time)?;
    let mut resumed = state(w, player)?;
    resumed.state = s.state;
    resumed.entering = false;
    w.set_typed_component(player, PLAYER, resumed);
    if let Some(adapter) = current_adapter() {
        (adapter.handoff)(w, actor, local, v)?;
    }
    w.remove_typed_component(actor, OWNER);
    w.remove_typed_component(player, SIMULATION);
    Ok(v)
}

/// Start a standalone ragdoll directly on `profile.actor` without requiring an animation `PLAYER`
/// or `BINDING` entity (e.g. for UAF pose-graph actors or procedural skeletons).
pub fn begin_standalone(w: &mut World, profile: Profile, velocity: Vec3) -> Result<()> {
    ensure!(
        velocity.is_finite() && !profile.joints.is_empty(),
        "invalid ragdoll velocity or empty skeleton"
    );
    let actor = profile.actor;
    ensure!(
        !w.entities.has_component(actor, SIMULATION) && !w.entities.has_component(actor, OWNER),
        "ragdoll already active"
    );
    let body_velocity = current_adapter()
        .map(|a| (a.read_velocity)(w, actor))
        .transpose()?
        .flatten();
    let v = velocity + body_velocity.unwrap_or(Vec3::ZERO);
    let root = TransformTRS::from_mat4(
        w.entities
            .get(&actor)
            .context("missing ragdoll root")?
            .local,
    );
    let mut indices = BTreeMap::new();
    let mut points: Vec<Particle> = Vec::new();
    let mut frames = Vec::new();
    for (i, j) in profile.joints.iter().enumerate() {
        ensure!(
            j.mass.is_finite()
                && j.mass > 0.
                && j.radius.is_finite()
                && j.radius > 0.
                && !indices.contains_key(&j.entity)
                && j.entity != actor,
            "invalid or duplicate ragdoll joint {}",
            j.entity
        );
        let e = w.entities.get(&j.entity).context("missing ragdoll joint")?;
        let p = e.parent.context("ragdoll joint lacks a parent")?;
        let parent = if i == 0 {
            ensure!(p == actor, "pelvis must be a child of the ragdoll root");
            None
        } else {
            Some(
                *indices
                    .get(&p)
                    .context("ragdoll parents must precede their children")?,
            )
        };
        let frame = parent.map_or(root.to_mat4(), |p: usize| frames[p]) * e.local;
        let initial = TransformTRS::from_mat4(frame);
        ensure!(
            frame.is_finite()
                && frame.determinant().abs() > f32::EPSILON
                && initial.rotation.is_finite(),
            "invalid ragdoll joint frame"
        );
        let length = parent.map_or(0., |p| initial.translation.distance(points[p].position));
        ensure!(
            parent.is_none() || length > f32::EPSILON,
            "zero-length ragdoll joint"
        );
        indices.insert(j.entity, i);
        points.push(Particle {
            parent,
            length,
            position: initial.translation,
            velocity: v,
            initial,
        });
        frames.push(frame);
    }
    for &collider in &profile.colliders {
        w.typed_component::<BoxCollider>(collider, COLLIDER)?
            .context("missing ragdoll box collider")?
            .validate()?;
        model(w, collider)?;
    }
    let pelvis_offset = points[0].position - root.translation;
    w.set_typed_component(
        actor,
        SIMULATION,
        Simulation {
            profile,
            points,
            root,
            pelvis_offset,
        },
    );
    w.set_typed_component(actor, OWNER, actor);
    Ok(())
}

/// End a standalone ragdoll on `actor`, returning pelvis velocity and handing control back to any
/// registered movement root adapter.
pub fn recover_standalone(w: &mut World, actor: Id) -> Result<Vec3> {
    let sim = w
        .typed_component::<Simulation>(actor, SIMULATION)?
        .context("ragdoll is inactive")?;
    let v = sim
        .points
        .first()
        .context("missing ragdoll pelvis")?
        .velocity;
    let local = w
        .entities
        .get(&actor)
        .context("missing ragdoll root")?
        .local;
    if let Some(adapter) = current_adapter() {
        (adapter.handoff)(w, actor, local, v)?;
    }
    w.remove_typed_component(actor, OWNER);
    w.remove_typed_component(actor, SIMULATION);
    Ok(v)
}

pub(super) fn targets(
    bindings: &TransformBindings<'_>,
    player: Id,
    targets: &mut TransformTargets,
) -> Result<()> {
    if let Some(sim) = bindings.component::<Simulation>(player, SIMULATION)? {
        targets.writes.push(sim.profile.actor);
        targets
            .writes
            .extend(sim.profile.joints.iter().map(|j| j.entity));
        let mut seen = BTreeSet::new();
        for start in std::iter::once(&sim.profile.actor).chain(&sim.profile.colliders) {
            let mut node = Some(*start);
            while let Some(id) = node {
                if !seen.insert(id) {
                    break;
                }
                targets.reads.push(id);
                node = bindings.entity_parent(id)?;
            }
        }
    }
    Ok(())
}

pub(super) fn advance(cx: &mut SystemContext<'_>, player: Id, dt: f32) -> Result<bool> {
    let Some(sim) = cx.component::<Simulation>(player, SIMULATION)? else {
        return Ok(false);
    };
    let mut sim = sim.into_owned();
    ensure!(
        !sim.points.is_empty()
            && sim.points.len() == sim.profile.joints.len()
            && sim.points.iter().enumerate().all(|(i, p)| if i == 0 {
                p.parent.is_none()
            } else {
                p.parent.is_some_and(|parent| parent < i)
            }),
        "invalid ragdoll joint topology"
    );
    let actor = sim.profile.actor;
    ensure!(
        cx.component::<Id>(actor, OWNER)?.as_deref() == Some(&player),
        "ragdoll root ownership mismatch"
    );
    if !cx.region_contact_ready(actor) || dt == 0. {
        return Ok(true);
    }
    let external_delta = cx
        .local(actor)?
        .context("missing ragdoll root")?
        .w_axis
        .truncate()
        - sim.root.translation;
    for p in &mut sim.points {
        p.position += external_delta;
    }
    let world_model = |id| {
        resolve_model(id, |node| {
            Ok((
                cx.local(node)?.context("missing ragdoll entity")?,
                cx.parent(node)?,
            ))
        })
    };
    let parent_inverse = cx
        .parent(actor)?
        .map(&world_model)
        .transpose()?
        .unwrap_or(Mat4::IDENTITY)
        .inverse();
    let mut boxes = Vec::with_capacity(sim.profile.colliders.len());
    for &id in &sim.profile.colliders {
        let Some(collider) = cx.component::<BoxCollider>(id, COLLIDER)? else {
            continue;
        };
        let Ok(m) = world_model(id) else {
            continue;
        };
        if let Some(surface) = ContactBox::new(collider.box_transform(parent_inverse * m)) {
            boxes.push(surface);
        }
    }
    let parent_world = parent_inverse.inverse();
    let world_query = cx
        .resource::<CollisionWorld>(WORLD_QUERY)?
        .or(cx.resource::<CollisionWorld>(CHARACTER_COLLISION)?);
    if boxes.is_empty()
        && let Some(backend) = world_query
    {
        let world_pelvis = parent_world.transform_point3(sim.points[0].position);
        for world_box in backend.nearby_solid_boxes(world_pelvis, 6.0) {
            if let Some(surface) = ContactBox::new(parent_inverse * world_box) {
                boxes.push(surface);
            }
        }
    }
    let cfg = crate::config::simulation::physics();
    let steps = (dt * f32::from(cfg.limb_substep_hz)).ceil().max(1.) as usize;
    let h = dt / steps as f32;
    let mut old = Vec::with_capacity(sim.points.len());
    for _ in 0..steps {
        old.clear();
        for p in &mut sim.points {
            old.push(p.position);
            p.velocity.y -= cfg.gravity_m_s2 * h;
            p.position += p.velocity * h;
        }
        for _ in 0..cfg.limb_solver_iterations {
            for i in 1..sim.points.len() {
                let p = sim.points[i].parent.context("missing ragdoll parent")?;
                let delta = sim.points[i].position - sim.points[p].position;
                let length = delta.length();
                if length <= f32::EPSILON {
                    continue;
                }
                let correction = delta * (1. - sim.points[i].length / length);
                let (ma, mb) = (sim.profile.joints[p].mass, sim.profile.joints[i].mass);
                sim.points[p].position += correction * (mb / (ma + mb));
                sim.points[i].position -= correction * (ma / (ma + mb));
            }
            for (p, joint) in sim.points.iter_mut().zip(&sim.profile.joints) {
                for &surface in &boxes {
                    surface.push(&mut p.position, joint.radius);
                }
                if sim.profile.colliders.is_empty()
                    && let Some(backend) = world_query
                {
                    // Also resolve heightfield terrain and solid capsules via `PhysicsBackend`.
                    let mut wp = parent_world.transform_point3(p.position);
                    backend.depenetrate_sphere(&mut wp, joint.radius, u32::MAX);
                    p.position = parent_inverse.transform_point3(wp);
                }
            }
        }
        for (p, &before) in sim.points.iter_mut().zip(&old) {
            p.velocity = (p.position - before) / h;
        }
    }
    sim.root.translation = sim.points[0].position - sim.pelvis_offset;
    let mut frames: Vec<_> = sim
        .points
        .iter()
        .map(|p| TransformTRS {
            translation: p.position,
            ..p.initial
        })
        .collect();
    // A primary child determines swing. Each joint keeps its authored twist.
    let mut aligned = vec![false; sim.points.len()];
    for p in &sim.points[1..] {
        let parent = p.parent.context("missing ragdoll parent")?;
        if aligned[parent] {
            continue;
        }
        let from =
            (p.initial.translation - sim.points[parent].initial.translation).normalize_or_zero();
        let to = (p.position - sim.points[parent].position).normalize_or_zero();
        if from.length_squared() > 0. && to.length_squared() > 0. {
            frames[parent].rotation =
                Quat::from_rotation_arc(from, to) * sim.points[parent].initial.rotation;
            aligned[parent] = true;
        }
    }
    let mut locals = vec![(actor, sim.root.to_mat4())];
    for (i, (p, j)) in sim.points.iter().zip(&sim.profile.joints).enumerate() {
        let parent = p
            .parent
            .map_or(sim.root.to_mat4(), |parent| frames[parent].to_mat4());
        locals.push((j.entity, parent.inverse() * frames[i].to_mat4()));
    }
    cx.set_pose(locals)?;
    cx.set_bound_state(player, SIMULATION, sim)?;
    Ok(true)
}

pub(super) fn is_active(cx: &SystemContext<'_>, player: Id) -> Result<bool> {
    Ok(cx.component::<Simulation>(player, SIMULATION)?.is_some())
}

struct RagdollSystem;

impl SimulationSystem for RagdollSystem {
    fn access(&self) -> SystemAccess<'_> {
        use SimulationData::{Component, Hierarchy, LocalTransformsById, Resource};
        SystemAccess {
            name: "Ragdoll physics",
            reads: &[
                Hierarchy,
                LocalTransformsById,
                Component(PLAYER),
                Component(OWNER),
                Component(SIMULATION),
                Component(COLLIDER),
                Resource(WORLD_QUERY),
                Resource(CHARACTER_COLLISION),
            ],
            writes: &[LocalTransformsById, Component(SIMULATION)],
        }
    }

    fn transform_targets(&self, bindings: &TransformBindings<'_>) -> Result<TransformTargets> {
        let mut out = TransformTargets::default();
        for &owner in bindings.component_owners(SIMULATION)? {
            targets(bindings, owner, &mut out)?;
        }
        Ok(out)
    }

    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        cx.for_each_parallel(cx.component_owners(SIMULATION)?, |&id, cx| {
            let _ = advance(cx, id, dt)?;
            Ok(())
        })
    }
}

pub(super) fn register_system(schedule: &mut Schedule) -> Result<()> {
    let domain =
        crate::sim::FixedDomain::from_movement_config(CLOCK, crate::config::simulation::movement());
    schedule.add_fixed_system(domain, Arc::new(RagdollSystem))
}

pub(super) fn rebase(w: &mut World, shift: Vec3) -> Result<()> {
    for player in w.entities.component_owners(SIMULATION).to_vec() {
        rebase_player(w, player, shift)?;
    }
    Ok(())
}
