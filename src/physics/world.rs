//! Shared BVH collision world and swept transform history.
pub(crate) mod history;
mod publishers;

pub use publishers::{CollisionPublisherSpec, register_bound, register_dynamic};

use super::{
    BoxCollider, BoxSurface, COLLIDER, Capsule, SupportFace, TURNTABLE,
    collision::{Bounds, BoxIndex},
};
use crate::{
    engine::SystemContext,
    scene::{Id, MOTION_POLICY, Mobility, MotionPolicy, PhysicsParticipation, World},
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Quat, Vec3};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub const CHARACTER_COLLISION: &str = "engine.physics.character_query";
pub const LINEAR_COLLISION: &str = "engine.physics.linear_query";

#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub id: Id,
    pub node: usize,
    pub collider: BoxCollider,
}

pub(crate) struct CollisionBinding {
    pub nodes: Vec<(Id, Option<usize>)>,
    pub boxes: Vec<Shape>,
    pub incarnations: BTreeMap<Id, u64>,
    pub parents: BTreeMap<Id, Option<usize>>,
}

impl CollisionBinding {
    pub fn empty() -> Arc<Self> {
        Arc::new(Self {
            nodes: Vec::new(),
            boxes: Vec::new(),
            incarnations: BTreeMap::new(),
            parents: BTreeMap::new(),
        })
    }

    pub fn new(w: &World, actor_component: &'static str) -> Result<Self> {
        fn collect(
            id: Id,
            w: &World,
            items: &mut Vec<(Id, Option<usize>)>,
            lookup: &mut BTreeMap<Id, usize>,
            mut path: BTreeSet<Id>,
        ) -> Result<usize> {
            if let Some(&i) = lookup.get(&id) {
                return Ok(i);
            }
            ensure!(path.insert(id), "collider hierarchy cycle");
            let e = w.entities.get(&id).context("missing collider ancestor")?;
            let parent = e
                .parent
                .map(|p| collect(p, w, items, lookup, path))
                .transpose()?;
            let i = items.len();
            items.push((id, parent));
            lookup.insert(id, i);
            Ok(i)
        }
        let mut nodes = Vec::new();
        let mut lookup = BTreeMap::new();
        let mut boxes = Vec::new();
        let mut parents = BTreeMap::new();
        for &id in w.entities.component_owners(COLLIDER) {
            let shape = *w
                .typed_component::<BoxCollider>(id, COLLIDER)?
                .context("missing box collider")?;
            shape.validate()?;
            boxes.push(Shape {
                id,
                node: collect(id, w, &mut nodes, &mut lookup, BTreeSet::new())?,
                collider: shape,
            });
        }
        for &id in w.entities.component_owners(actor_component) {
            let index = w.entities[&id]
                .parent
                .map(|p| collect(p, w, &mut nodes, &mut lookup, BTreeSet::new()))
                .transpose()?;
            parents.insert(id, index);
        }
        let incarnations = nodes
            .iter()
            .map(|n| n.0)
            .chain(parents.keys().copied())
            .map(|id| (id, w.entities.incarnation(id)))
            .filter(|(_, v)| *v != 0)
            .collect();
        Ok(Self {
            nodes,
            boxes,
            incarnations,
            parents,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Placement {
    pub world: Mat4,
    pub local: Mat4,
    pub active: bool,
    pub angular_drive: Option<(f32, Vec3)>,
    pub local_face: Option<SupportFace>,
}

pub struct ColliderCandidate {
    pub id: Id,
    pub surface: BoxSurface,
    pub transform: Mat4,
    pub previous: Option<Mat4>,
    pub drive: Option<(f32, Vec3, Option<Vec3>)>,
    pub face: SupportFace,
    pub prior_face: Option<(Vec3, Quat)>,
}

pub struct CollisionWorld {
    pub(crate) binding: Arc<CollisionBinding>,
    pub(crate) boxes: Arc<Vec<Placement>>,
    pub(crate) previous: history::History,
    pub(crate) transforms: Arc<Vec<Mat4>>,
    locals: Vec<Mat4>,
    settings_version: [u64; 2],
    swept: bool,
    pub restore_history: bool,
    hierarchy: Arc<BoxIndex>,
}

impl CollisionWorld {
    pub(crate) fn empty() -> Self {
        let binding = CollisionBinding::empty();
        let previous = history::History::new(None, &binding);
        Self {
            binding,
            boxes: Arc::default(),
            previous,
            transforms: Arc::default(),
            locals: Vec::new(),
            settings_version: [0; 2],
            swept: false,
            restore_history: false,
            hierarchy: Arc::default(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.binding.boxes.is_empty()
    }

    pub fn has_actors(&self) -> bool {
        !self.binding.parents.is_empty()
    }

    pub fn parent_world(&self, actor: Id) -> Mat4 {
        self.binding
            .parents
            .get(&actor)
            .copied()
            .flatten()
            .map_or(Mat4::IDENTITY, |i| self.transforms[i])
    }

    pub fn walkable_shape(&self, id: Id) -> Option<BoxCollider> {
        let i = self
            .binding
            .boxes
            .binary_search_by_key(&id, |row| row.id)
            .ok()?;
        let shape = self.binding.boxes[i].collider;
        (self.boxes[i].active && shape.surface != BoxSurface::Anchor).then_some(shape)
    }

    /// Evaluate a spring plate's `SupportFace` expressed in `actor`'s parent frame.
    pub fn spring_face_for(
        &self,
        actor: Id,
        plate_id: Id,
        plate_local: Mat4,
        min_normal_y: f32,
    ) -> Option<SupportFace> {
        let i = self
            .binding
            .boxes
            .binary_search_by_key(&plate_id, |row| row.id)
            .ok()?;
        let shape = self.binding.boxes[i];
        if !self.boxes[i].active || shape.collider.surface == BoxSurface::Anchor {
            return None;
        }
        let plate_parent = self.binding.nodes[shape.node].1;
        let actor_parent = self.binding.parents.get(&actor).copied().flatten();
        let box_local = shape.collider.box_transform(plate_local);
        let in_actor = if plate_parent == actor_parent {
            box_local
        } else {
            let plate_frame = plate_parent.map_or(Mat4::IDENTITY, |p| self.transforms[p]);
            let actor_frame = actor_parent.map_or(Mat4::IDENTITY, |p| self.transforms[p]);
            actor_frame.inverse() * plate_frame * box_local
        };
        SupportFace::from_box(plate_id, in_actor, min_normal_y)
    }

    pub fn permits_grip(&self, id: Id, mask: u32) -> bool {
        self.binding
            .boxes
            .binary_search_by_key(&id, |row| row.id)
            .is_ok_and(|i| {
                self.boxes[i].active && self.binding.boxes[i].collider.layers & mask != 0
            })
    }

    pub(crate) fn near(&self, actor: Id, shape: Capsule, area: Bounds) -> Vec<ColliderCandidate> {
        let Some(&parent) = self.binding.parents.get(&actor) else {
            return Vec::new();
        };
        let frame = parent.map_or(Mat4::IDENTITY, |i| self.transforms[i]);
        let inverse = frame.inverse();
        let previous_frame = parent
            .and_then(|i| self.previous.parent(actor, i))
            .unwrap_or(frame);
        let old = previous_frame.inverse();
        let swept_area = area
            .transformed(frame)
            .union(area.transformed(previous_frame));
        let mut found = Vec::new();
        self.hierarchy.query(swept_area, |i| {
            let Shape { id, node, collider } = self.binding.boxes[i];
            let p = self.boxes[i];
            if !p.active
                || collider.layers & shape.mask == 0
                || collider.surface == BoxSurface::Anchor
                || id == actor
            {
                return;
            }
            let sibling = self.binding.nodes[node].1 == parent;
            let transform = if sibling { p.local } else { inverse * p.world };
            let Some(face) = (if sibling {
                p.local_face
            } else {
                SupportFace::from_box(id, transform, 0.65)
            }) else {
                return;
            };
            let previous = self.previous.placement(i).filter(|p| p.active);
            let old_transform = previous.map(|p| if sibling { p.local } else { old * p.world });
            let prior_face = old_transform.and_then(|m| face.prior_pose_on(m));
            found.push(ColliderCandidate {
                id,
                surface: collider.surface,
                transform,
                previous: old_transform,
                face,
                prior_face,
                drive: p.angular_drive.filter(|_| sibling).map(|(rate, pivot)| {
                    (
                        rate,
                        pivot,
                        previous.and_then(|p| p.angular_drive.map(|drive| drive.1)),
                    )
                }),
            });
        });
        found.sort_unstable_by_key(|c| c.id);
        found
    }
}

pub(super) fn publish_snapshot(
    binding: &Arc<CollisionBinding>,
    resource_key: &'static str,
    cx: &mut SystemContext<'_>,
) -> Result<()> {
    let snapshot = cx.resource::<CollisionWorld>(resource_key)?;
    if binding.parents.is_empty() {
        if snapshot.is_some_and(CollisionWorld::has_actors) {
            cx.set_resource(
                resource_key,
                CollisionWorld {
                    binding: binding.clone(),
                    boxes: Arc::default(),
                    previous: history::History::new(None, binding),
                    transforms: Arc::default(),
                    locals: Vec::new(),
                    settings_version: [0; 2],
                    swept: false,
                    restore_history: false,
                    hierarchy: Arc::default(),
                },
            )?;
        }
        return Ok(());
    }
    let restore_history = snapshot.is_none();
    let snapshot = snapshot.filter(|q| q.has_actors());
    let history = history::History::new(snapshot, binding);
    let last = snapshot.filter(|q| Arc::ptr_eq(binding, &q.binding));
    let settings_version = [
        cx.component_binding_version(MOTION_POLICY)?,
        cx.component_binding_version(TURNTABLE)?,
    ];
    let cached = last.filter(|q| q.settings_version == settings_version);
    let locals = binding
        .nodes
        .iter()
        .map(|(id, _)| cx.local(*id)?.context("missing collider node"))
        .collect::<Result<Vec<_>>>()?;
    if let Some(q) = cached
        && q.locals == locals
        && !q.swept
    {
        return Ok(());
    }
    let mut transforms: Vec<Mat4> = Vec::with_capacity(locals.len());
    for (&local, &(_, parent)) in locals.iter().zip(&binding.nodes) {
        transforms.push(parent.map_or(local, |p| transforms[p] * local));
    }
    let mut boxes = Vec::with_capacity(binding.boxes.len());
    let mut bounds = Vec::with_capacity(binding.boxes.len());
    let moved = cached.is_none_or(|q| q.locals != locals);
    for (i, definition) in binding.boxes.iter().enumerate() {
        let Shape {
            id,
            node,
            collider: shape,
        } = *definition;
        let prior = history.placement(i);
        if let Some(q) = cached
            && transforms[node] == q.transforms[node]
            && locals[node] == q.locals[node]
        {
            let p = q.boxes[i];
            bounds.push(Bounds::for_box(p.world));
            boxes.push(p);
            continue;
        }
        let (active, rate) = if let Some(q) = cached {
            let p = q.boxes[i];
            (p.active, p.angular_drive.map(|d| d.0))
        } else {
            let policy = cx.motion_policy(id, MotionPolicy::FIXED_COLLIDER)?;
            let rate = cx.component::<f32>(id, TURNTABLE)?.map(|v| {
                if policy.mobility == Mobility::Static {
                    0.
                } else {
                    *v
                }
            });
            (policy.physics != PhysicsParticipation::Off, rate)
        };
        let angular_drive = rate.map(|r| (r, locals[node].w_axis.truncate()));
        let world = shape.box_transform(transforms[node]);
        ensure!(
            world.is_finite() && (!active || world.determinant().abs() > 1e-12),
            "degenerate collider {id}"
        );
        let bound = Bounds::for_box(world);
        bounds.push(prior.map_or(bound, |p| bound.union(Bounds::for_box(p.world))));
        let local = shape.box_transform(locals[node]);
        let local_face = if active && shape.surface != BoxSurface::Anchor {
            if let Some(p) = prior.filter(|p| p.active && p.local == local) {
                p.local_face
            } else {
                SupportFace::from_box(id, local, 0.65)
            }
        } else {
            None
        };
        boxes.push(Placement {
            world,
            local,
            local_face,
            active,
            angular_drive,
        });
    }
    for i in binding.parents.values().flatten() {
        ensure!(
            transforms[*i].determinant().abs() > 1e-12,
            "singular actor parent"
        );
    }
    let hierarchy = match last {
        None => Arc::new(BoxIndex::build(&bounds)),
        Some(q) if !moved && !q.swept => q.hierarchy.clone(),
        Some(q) => {
            let mut tree = (*q.hierarchy).clone();
            tree.refit(&bounds);
            Arc::new(tree)
        }
    };
    cx.set_resource(
        resource_key,
        CollisionWorld {
            binding: binding.clone(),
            boxes: Arc::new(boxes),
            previous: history,
            transforms: Arc::new(transforms),
            locals,
            settings_version,
            swept: moved,
            restore_history,
            hierarchy,
        },
    )
}
