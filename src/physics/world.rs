//! Shared BVH collision world and swept transform history.
pub(crate) mod history;
mod publishers;
pub mod queries;

pub use publishers::{CollisionPublisherSpec, register_bound, register_dynamic};

use super::{
    BoxCollider, BoxSurface, COLLIDER, Capsule, HEIGHTFIELD, HeightField, SupportFace, TURNTABLE,
    collision::{Bounds, BoxIndex},
};
use crate::{
    scene::{Id, MOTION_POLICY, Mobility, MotionPolicy, PhysicsParticipation, World},
    sim::SystemContext,
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Quat, Vec3};
use std::{collections::BTreeMap, sync::Arc};

pub const CHARACTER_COLLISION: &str = "engine.physics.character_query";
pub const LINEAR_COLLISION: &str = "engine.physics.linear_query";

#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub id: Id,
    pub node: usize,
    pub collider: BoxCollider,
}

#[derive(Clone, Copy)]
pub(crate) struct CapsuleShape {
    pub id: Id,
    pub node: usize,
    pub capsule: Capsule,
}

#[derive(Clone, Copy)]
pub(crate) struct LiveCapsule {
    pub id: Id,
    pub sole: Vec3,
    pub capsule: Capsule,
    pub active: bool,
}

pub(crate) struct TerrainShape {
    pub id: Id,
    pub node: usize,
    pub field: HeightField,
    raw_source: Option<crate::scene::ComponentSet>,
    pub local_bounds: Bounds,
}

pub(crate) struct CollisionBinding {
    pub nodes: Vec<(Id, Option<usize>)>,
    pub boxes: Vec<Shape>,
    pub capsules: Vec<CapsuleShape>,
    pub terrain: Vec<TerrainShape>,
    pub incarnations: BTreeMap<Id, u64>,
    pub parents: crate::scene::IdMap<Option<usize>>,
}

impl CollisionBinding {
    pub fn new(w: &World, actor_component: &'static str, previous: Option<&Self>) -> Result<Self> {
        fn collect(
            id: Id,
            w: &World,
            items: &mut Vec<(Id, Option<usize>)>,
            lookup: &mut crate::scene::IdMap<usize>,
            path: &mut Vec<Id>,
        ) -> Result<usize> {
            path.clear();
            let mut next = Some(id);
            let mut parent = None;
            while let Some(node) = next {
                if let Some(&slot) = lookup.get(&node) {
                    ensure!(slot != usize::MAX, "collider hierarchy cycle");
                    parent = Some(slot);
                    break;
                }
                // Nodes on the current path have no final transform slot yet.
                lookup.insert(node, usize::MAX);
                path.push(node);
                next = w
                    .entities
                    .get(&node)
                    .context("missing collider ancestor")?
                    .parent;
            }
            for &node in path.iter().rev() {
                let slot = items.len();
                items.push((node, parent));
                lookup.insert(node, slot);
                parent = Some(slot);
            }
            Ok(parent.expect("at least the requested collider node"))
        }
        let mut nodes = Vec::new();
        let mut lookup = crate::scene::IdMap::default();
        let mut path = Vec::new();
        let mut boxes = Vec::new();
        let mut parents = crate::scene::IdMap::default();
        for &id in w.entities.component_owners(COLLIDER) {
            let shape = *w
                .typed_component::<BoxCollider>(id, COLLIDER)?
                .context("missing box collider")?;
            shape.validate()?;
            boxes.push(Shape {
                id,
                node: collect(id, w, &mut nodes, &mut lookup, &mut path)?,
                collider: shape,
            });
        }
        let mut capsules = Vec::new();
        for &id in w.entities.component_owners(super::CAPSULE) {
            let capsule = *w
                .typed_component::<Capsule>(id, super::CAPSULE)?
                .context("missing capsule collider")?;
            capsule.validate()?;
            capsules.push(CapsuleShape {
                id,
                node: collect(id, w, &mut nodes, &mut lookup, &mut path)?,
                capsule,
            });
        }
        let mut terrain = Vec::new();
        for &id in w.entities.component_owners(HEIGHTFIELD) {
            let raw = &w.entities[&id].components;
            // A streamed tile may stay resident through hundreds of unrelated actor changes.
            // COW storage identity proves that its serialized grid and bounds are unchanged.
            let raw_source = raw.contains_key(HEIGHTFIELD).then_some(raw);
            let previous_tile = previous.and_then(|p| {
                let slot = p.terrain.binary_search_by_key(&id, |t| t.id).ok()?;
                Some(&p.terrain[slot])
            });
            let (field, local_bounds) = if let Some(tile) = previous_tile.filter(|tile| {
                raw_source
                    .zip(tile.raw_source.as_ref())
                    .is_some_and(|(new, old)| new.shares_storage(old))
            }) {
                (tile.field.clone(), tile.local_bounds)
            } else {
                let field = w
                    .typed_component::<HeightField>(id, HEIGHTFIELD)?
                    .context("missing terrain")?
                    .into_owned();
                field.validate()?;
                let bounds = field.local_bounds();
                (field, bounds)
            };
            terrain.push(TerrainShape {
                id,
                node: collect(id, w, &mut nodes, &mut lookup, &mut path)?,
                field,
                raw_source: raw_source.cloned(),
                local_bounds,
            });
        }
        for &id in w.entities.component_owners(actor_component) {
            let index = w.entities[&id]
                .parent
                .map(|p| collect(p, w, &mut nodes, &mut lookup, &mut path))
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
            capsules,
            terrain,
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
    pub(crate) pivot_local: Vec3,
    pub(crate) triangle: Option<[Vec3; 3]>,
    pub transform: Mat4,
    pub previous: Option<Mat4>,
    pub drive: Option<(f32, Vec3, Option<Vec3>)>,
    pub face: SupportFace,
    pub prior_face: Option<(Vec3, Quat)>,
}

#[inline]
fn rigid_upright_inv_rot(frame: Mat4) -> Option<Quat> {
    if (frame.y_axis - glam::Vec4::Y).abs().max_element() >= 1e-5
        || frame.x_axis.y.abs() >= 1e-5
        || frame.z_axis.y.abs() >= 1e-5
        || frame.x_axis.w.abs() >= 1e-5
        || frame.z_axis.w.abs() >= 1e-5
        || (frame.w_axis.w - 1.0).abs() >= 1e-5
    {
        return None;
    }
    let lx = frame.x_axis.truncate().length_squared();
    let lz = frame.z_axis.truncate().length_squared();
    let dot = frame.x_axis.truncate().dot(frame.z_axis.truncate());
    let det = frame.x_axis.x * frame.z_axis.z - frame.x_axis.z * frame.z_axis.x;
    if (lx - 1.0).abs() < 1e-4 && (lz - 1.0).abs() < 1e-4 && dot.abs() < 1e-4 && det > 0.99 {
        Some(Quat::from_mat4(&frame).conjugate())
    } else {
        None
    }
}

pub struct CollisionWorld {
    pub(crate) binding: Arc<CollisionBinding>,
    pub(crate) boxes: Arc<Vec<Placement>>,
    pub(crate) capsules: Arc<Vec<LiveCapsule>>,
    world_faces: Arc<Vec<Option<SupportFace>>>,
    pub(crate) previous: history::History,
    pub(crate) transforms: Arc<Vec<Mat4>>,
    locals: Vec<Mat4>,
    rest_bounds: Arc<Vec<Bounds>>,
    settings_version: [u64; 2],
    swept: bool,
    pub restore_history: bool,
    hierarchy: Arc<BoxIndex>,
    capsule_index: Arc<BoxIndex>,
    terrain_active: Vec<bool>,
    terrain_index: Arc<BoxIndex>,
}

impl CollisionWorld {
    pub fn is_empty(&self) -> bool {
        self.binding.boxes.is_empty()
            && self.binding.capsules.is_empty()
            && self.binding.terrain.is_empty()
    }

    pub(crate) fn visit_solid_boxes_in(&self, area: Bounds, mut f: impl FnMut(Mat4)) {
        self.hierarchy.query(area, |i| {
            let p = self.boxes[i];
            if p.active && self.binding.boxes[i].collider.surface.physical() {
                f(p.world);
            }
        });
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

    /// Current collider frame in the requested actor's simulation coordinates, including anchors.
    pub fn attachment_frame(&self, actor: Id, id: Id, mask: u32) -> Option<Mat4> {
        let i = self
            .binding
            .boxes
            .binary_search_by_key(&id, |row| row.id)
            .ok()?;
        let p = self.boxes.get(i)?;
        (p.active && self.binding.boxes[i].collider.layers & mask != 0)
            .then(|| self.parent_world(actor).inverse() * p.world)
    }

    pub(crate) fn body_frames(&self, actor: Id, id: Id) -> Option<(Mat4, Mat4)> {
        let index = self
            .binding
            .boxes
            .binary_search_by_key(&id, |s| s.id)
            .ok()?;
        let node = self.binding.boxes[index].node;
        let inv = self.parent_world(actor).inverse();
        let parent = self.binding.nodes[node]
            .1
            .map_or(Mat4::IDENTITY, |n| self.transforms[n]);
        Some((inv * parent, inv * self.transforms[node]))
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
        if !self.boxes[i].active || !shape.collider.surface.physical() {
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

    fn visit_terrain(
        &self,
        inverse: Mat4,
        area: Bounds,
        world_area: Bounds,
        mask: u32,
        exclude: Option<Id>,
        mut callback: impl FnMut(Id, Mat4, [Vec3; 3]),
    ) {
        if self.binding.terrain.is_empty() {
            return;
        }
        self.terrain_index.query(world_area, |index| {
            let t = &self.binding.terrain[index];
            if self.terrain_active[index] && t.field.layers & mask != 0 && Some(t.id) != exclude {
                let to_actor = inverse * self.transforms[t.node];
                if t.local_bounds.transformed(to_actor).overlaps(area) {
                    t.field.visit(to_actor, area, |tri| {
                        callback(t.id, to_actor, tri);
                    });
                }
            }
        });
    }

    pub(crate) fn near(&self, actor: Id, shape: Capsule, area: Bounds) -> Vec<ColliderCandidate> {
        #[cfg(test)]
        let _timer = crate::cpu_probe::time("CollisionWorld near (all systems)");
        let Some(&parent) = self.binding.parents.get(&actor) else {
            return Vec::new();
        };
        let root_actor = parent.is_none();
        let (frame, inverse, previous_frame, old, swept_area, terrain_area, upright_inv_rot) =
            if root_actor {
                (
                    Mat4::IDENTITY,
                    Mat4::IDENTITY,
                    Mat4::IDENTITY,
                    Mat4::IDENTITY,
                    area,
                    area,
                    None,
                )
            } else {
                let frame = self.transforms[parent.unwrap()];
                let inverse = frame.inverse();
                let previous_frame = self
                    .previous
                    .parent(actor, parent.unwrap())
                    .unwrap_or(frame);
                let old = if previous_frame == frame {
                    inverse
                } else {
                    previous_frame.inverse()
                };
                let current_area = area.transformed(frame);
                let swept = if previous_frame == frame {
                    current_area
                } else {
                    current_area.union(area.transformed(previous_frame))
                };
                (
                    frame,
                    inverse,
                    previous_frame,
                    old,
                    swept,
                    current_area,
                    rigid_upright_inv_rot(frame),
                )
            };
        let parent_static = previous_frame == frame;
        let min_normal_y = crate::config::simulation::movement().walkable_normal_y;
        let mut found = Vec::with_capacity(32);
        self.hierarchy.query(swept_area, |i| {
            let Shape { id, node, collider } = self.binding.boxes[i];
            let p = self.boxes[i];
            if !p.active
                || collider.layers & shape.mask == 0
                || !collider.surface.physical()
                || id == actor
            {
                return;
            }
            let sibling = self.binding.nodes[node].1 == parent;
            let (transform, face) = if sibling {
                let Some(face) = p.local_face else {
                    return;
                };
                (p.local, face)
            } else if root_actor {
                let Some(face) = self.world_faces[i] else {
                    return;
                };
                (p.world, face)
            } else if let Some(inv_rot) = upright_inv_rot
                && let Some(world_face) = self.world_faces[i]
            {
                let face =
                    world_face.transform_rigid_upright(frame, inverse, inv_rot, min_normal_y);
                (face.world, face)
            } else {
                let transform = inverse * p.world;
                let Some(face) = SupportFace::from_box(id, transform, min_normal_y) else {
                    return;
                };
                (transform, face)
            };
            let previous = self.previous.placement(i).filter(|p| p.active);
            let (old_transform, prior_face) = match previous {
                None => (None, None),
                Some(prev) if sibling && prev.local == p.local => {
                    (Some(transform), Some((face.center, face.rotation)))
                }
                Some(prev) if !sibling && parent_static && prev.world == p.world => {
                    (Some(transform), Some((face.center, face.rotation)))
                }
                Some(prev) => {
                    let old_m = if sibling {
                        prev.local
                    } else if root_actor {
                        prev.world
                    } else {
                        old * prev.world
                    };
                    let prior = if old_m == transform {
                        Some((face.center, face.rotation))
                    } else {
                        face.prior_pose_on(old_m)
                    };
                    (Some(old_m), prior)
                }
            };
            found.push(ColliderCandidate {
                id,
                surface: collider.surface,
                pivot_local: collider.pivot_local(),
                triangle: None,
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
        self.visit_terrain(
            inverse,
            area,
            terrain_area,
            shape.mask,
            Some(actor),
            |id, terrain_frame, tri| {
                if let Some(face) = SupportFace::from_triangle(id, terrain_frame, tri, min_normal_y)
                {
                    found.push(ColliderCandidate {
                        id,
                        surface: BoxSurface::Solid,
                        pivot_local: Vec3::ZERO,
                        triangle: Some(tri),
                        transform: face.world,
                        previous: Some(face.world),
                        drive: None,
                        face,
                        prior_face: Some((face.center, face.rotation)),
                    });
                }
            },
        );
        found.sort_unstable_by_key(|c| c.id);
        found
    }

    pub(crate) fn rebased(&self, shift: Vec3) -> Self {
        let shift4 = shift.extend(0.);
        let boxes = self
            .boxes
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut p = *p;
                p.world.w_axis -= shift4;
                let node = self.binding.boxes[i].node;
                if self.binding.nodes[node].1.is_none() {
                    p.local.w_axis -= shift4;
                    if let Some(face) = &mut p.local_face {
                        face.rebase(shift);
                    }
                    if let Some((_, pivot)) = &mut p.angular_drive {
                        *pivot -= shift;
                    }
                }
                p
            })
            .collect();
        let world_faces = self
            .world_faces
            .iter()
            .map(|f| {
                f.map(|mut face| {
                    face.rebase(shift);
                    face
                })
            })
            .collect();
        let transforms = self
            .transforms
            .iter()
            .map(|&m| {
                let mut m = m;
                m.w_axis -= shift4;
                m
            })
            .collect();
        let locals = self
            .locals
            .iter()
            .zip(&self.binding.nodes)
            .map(|(&m, &(_, parent))| {
                if parent.is_none() {
                    let mut m = m;
                    m.w_axis -= shift4;
                    m
                } else {
                    m
                }
            })
            .collect();
        let mut tree = (*self.hierarchy).clone();
        tree.translate(-shift);
        let mut capsule_index = (*self.capsule_index).clone();
        capsule_index.translate(-shift);
        let mut terrain_index = (*self.terrain_index).clone();
        terrain_index.translate(-shift);
        let rest_bounds: Vec<Bounds> = self
            .rest_bounds
            .iter()
            .map(|&b| Bounds {
                lo: b.lo - shift,
                hi: b.hi - shift,
            })
            .collect();
        let capsules = self
            .capsules
            .iter()
            .map(|c| LiveCapsule {
                sole: c.sole - shift,
                ..*c
            })
            .collect();
        Self {
            binding: self.binding.clone(),
            boxes: Arc::new(boxes),
            capsules: Arc::new(capsules),
            world_faces: Arc::new(world_faces),
            previous: self.previous.rebased(shift),
            transforms: Arc::new(transforms),
            locals,
            rest_bounds: Arc::new(rest_bounds),
            settings_version: self.settings_version,
            swept: self.swept,
            restore_history: self.restore_history,
            hierarchy: Arc::new(tree),
            capsule_index: Arc::new(capsule_index),
            terrain_active: self.terrain_active.clone(),
            terrain_index: Arc::new(terrain_index),
        }
    }
}

impl crate::scene::SpatialResource for CollisionWorld {
    fn rebased(&self, shift: Vec3) -> Self {
        CollisionWorld::rebased(self, shift)
    }
}

/// Bounds are compared in leaf order: independent fixed clocks can share broad phase
/// storage while retaining their own swept bounds, owner mappings and previous poses.
#[derive(Default)]
struct SharedIndexes {
    boxes: IndexCache,
    capsules: IndexCache,
    terrain: IndexCache,
}
type CachedIndexEntry = (Arc<Vec<Bounds>>, std::sync::Weak<BoxIndex>);
#[derive(Default)]
struct IndexCache(std::sync::Mutex<Option<CachedIndexEntry>>);
impl IndexCache {
    fn resolve(&self, bounds: Arc<Vec<Bounds>>, prior: Option<&BoxIndex>) -> Arc<BoxIndex> {
        let mut last = self.0.lock().unwrap();
        if let Some((keys, tree)) = last.as_ref()
            && (Arc::ptr_eq(keys, &bounds) || **keys == *bounds)
            && let Some(tree) = tree.upgrade()
        {
            return tree;
        }
        let tree = Arc::new(if let Some(mut tree) = prior.cloned() {
            tree.refit(&bounds);
            tree
        } else {
            BoxIndex::build(&bounds)
        });
        *last = Some((bounds, Arc::downgrade(&tree)));
        tree
    }
}

fn publish_snapshot(
    binding: &Arc<CollisionBinding>,
    indexes: &SharedIndexes,
    resource_key: &'static str,
    cx: &mut SystemContext<'_>,
) -> Result<()> {
    let snapshot = cx.resource::<CollisionWorld>(resource_key)?;
    let restore_history = snapshot.is_none();
    // An empty actor clock has no continuous sampling contract when an actor rejoins.
    let continuous = snapshot.filter(|q| q.has_actors() || binding.parents.is_empty());
    let history = history::History::new(continuous, binding);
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
    let mut world_faces = Vec::with_capacity(binding.boxes.len());
    let mut bounds = Vec::with_capacity(binding.boxes.len());
    let mut rest_bounds = Vec::with_capacity(binding.boxes.len());
    let moved = cached.is_none_or(|q| q.locals != locals);
    let min_normal_y = crate::config::simulation::movement().walkable_normal_y;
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
            let rest = q.rest_bounds[i];
            rest_bounds.push(rest);
            bounds.push(rest);
            boxes.push(p);
            world_faces.push(q.world_faces[i]);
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
        rest_bounds.push(bound);
        bounds.push(prior.map_or(bound, |p| {
            super::sweep::swept_bounds(p.world, world, shape.pivot_local())
        }));
        let local = shape.box_transform(locals[node]);
        let local_face = if active && shape.surface.physical() {
            if let Some(p) = prior.filter(|p| p.active && p.local == local) {
                p.local_face
            } else {
                SupportFace::from_box(id, local, min_normal_y)
            }
        } else {
            None
        };
        let world_face = if active && shape.surface.physical() {
            if binding.nodes[node].1.is_none() || world == local {
                local_face
            } else if let Some(q) = last.filter(|q| q.boxes[i].active && q.boxes[i].world == world)
            {
                q.world_faces[i]
            } else {
                SupportFace::from_box(id, world, min_normal_y)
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
        world_faces.push(world_face);
    }
    for i in binding.parents.values().flatten() {
        ensure!(
            transforms[*i].determinant().abs() > 1e-12,
            "singular actor parent"
        );
    }
    let mut terrain_active = Vec::with_capacity(binding.terrain.len());
    for t in &binding.terrain {
        let active = cx
            .motion_policy(t.id, MotionPolicy::FIXED_COLLIDER)?
            .physics
            != PhysicsParticipation::Off;
        ensure!(
            !active || transforms[t.node].determinant().abs() > 1e-12,
            "singular heightfield transform {}",
            t.id
        );
        terrain_active.push(active);
    }
    // A box or actor joining can renumber transform slots without changing the terrain BVH.
    // Its leaves index the terrain array; compare the old and new mappings independently.
    let terrain_index = if let Some(previous) = snapshot
        && previous.binding.terrain.len() == binding.terrain.len()
        && previous
            .binding
            .terrain
            .iter()
            .zip(&binding.terrain)
            .all(|(old, new)| {
                old.id == new.id
                    && old.local_bounds == new.local_bounds
                    && previous.transforms[old.node] == transforms[new.node]
            }) {
        previous.terrain_index.clone()
    } else {
        let bounds: Vec<_> = binding
            .terrain
            .iter()
            .map(|t| t.local_bounds.transformed(transforms[t.node]))
            .collect();
        indexes.terrain.resolve(Arc::new(bounds), None)
    };
    let same_box_slots = last.or_else(|| {
        snapshot.filter(|q| {
            q.binding
                .boxes
                .iter()
                .map(|s| s.id)
                .eq(binding.boxes.iter().map(|s| s.id))
        })
    });
    let bounds = Arc::new(bounds);
    let hierarchy = match same_box_slots {
        None => indexes.boxes.resolve(bounds.clone(), None),
        Some(q) if !moved && !q.swept => q.hierarchy.clone(),
        Some(q) => indexes.boxes.resolve(bounds.clone(), Some(&q.hierarchy)),
    };
    let mut capsules = Vec::with_capacity(binding.capsules.len());
    let mut capsule_bounds = Vec::with_capacity(binding.capsules.len());
    for c in &binding.capsules {
        let active = cx
            .motion_policy(c.id, MotionPolicy::FIXED_COLLIDER)?
            .physics
            != PhysicsParticipation::Off;
        let center = transforms[c.node].w_axis.truncate();
        let sole = center - Vec3::Y * (0.5 * c.capsule.height);
        let r = Vec3::new(c.capsule.radius, 0., c.capsule.radius);
        capsule_bounds.push(Bounds {
            lo: sole - r,
            hi: sole + r + Vec3::Y * c.capsule.height,
        });
        capsules.push(LiveCapsule {
            id: c.id,
            sole,
            capsule: c.capsule,
            active,
        });
    }
    let same_capsule_slots = last.or_else(|| {
        snapshot.filter(|q| {
            q.binding
                .capsules
                .iter()
                .map(|s| s.id)
                .eq(binding.capsules.iter().map(|s| s.id))
        })
    });
    let capsule_bounds = Arc::new(capsule_bounds);
    let capsule_index = match same_capsule_slots {
        None => indexes.capsules.resolve(capsule_bounds, None),
        Some(q) if !moved && !q.swept => q.capsule_index.clone(),
        Some(q) => indexes
            .capsules
            .resolve(capsule_bounds, Some(&q.capsule_index)),
    };
    cx.set_spatial_resource(
        resource_key,
        CollisionWorld {
            binding: binding.clone(),
            boxes: Arc::new(boxes),
            capsules: Arc::new(capsules),
            world_faces: Arc::new(world_faces),
            previous: history,
            transforms: Arc::new(transforms),
            locals,
            rest_bounds: Arc::new(rest_bounds),
            settings_version,
            swept: moved,
            restore_history,
            hierarchy,
            capsule_index,
            terrain_active,
            terrain_index,
        },
    )
}

#[cfg(test)]
mod terrain_index_tests {
    use super::*;
    use crate::{
        scene::Entity,
        sim::{FixedDomain, Schedule},
    };

    fn index(world: &World) -> Arc<BoxIndex> {
        world.simulation_resources[queries::WORLD_QUERY]
            .downcast_ref::<CollisionWorld>()
            .unwrap()
            .terrain_index
            .clone()
    }

    #[test]
    fn raw_heightfield_cache_tracks_edits_and_typed_replacement() -> Result<()> {
        let mut w = World::default();
        let id = w.spawn(Entity::default());
        let mut field = HeightField {
            size: [2, 2],
            spacing: glam::Vec2::ONE,
            layers: 1,
            heights: vec![0.; 4].into(),
        };
        w.set_setting(id, HEIGHTFIELD, serde_json::to_value(&field)?);
        let first = CollisionBinding::new(&w, "test.actor", None)?;
        w.spawn(Entity::default());
        let second = CollisionBinding::new(&w, "test.actor", Some(&first))?;
        assert!(Arc::ptr_eq(
            &first.terrain[0].field.heights,
            &second.terrain[0].field.heights
        ));
        w.entities
            .get_mut(&id)
            .unwrap()
            .components
            .get_mut(HEIGHTFIELD)
            .unwrap()["heights"][0] = 3.into();
        let edited = CollisionBinding::new(&w, "test.actor", Some(&second))?;
        assert_eq!(edited.terrain[0].local_bounds.hi.y, 3.);
        field.heights = vec![5.; 4].into();
        w.set_heightfield(id, field)?;
        let typed = CollisionBinding::new(&w, "test.actor", Some(&edited))?;
        assert_eq!(typed.terrain[0].local_bounds.lo.y, 5.);
        Ok(())
    }
    #[test]
    fn terrain_bvh_survives_box_rebind_but_tracks_terrain_edits() -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
        let mut w = World::default();
        let extra = w.spawn(Entity::default());
        let terrain = w.spawn(Entity::default());
        let mut field = HeightField {
            size: [2, 2],
            spacing: glam::Vec2::ONE,
            layers: u32::MAX,
            heights: vec![0.; 4].into(),
        };
        w.set_heightfield(terrain, field.clone())?;
        let mut schedule = Schedule::default();
        let step = std::time::Duration::from_millis(125);
        queries::register_queries(
            &mut schedule,
            FixedDomain {
                name: "terrain_test",
                step,
                max_steps: 1,
            },
        )?;
        let mut w = Arc::new(w);
        schedule.tick(&mut w, 0.125, &pool)?;
        let before = index(&w);
        Arc::make_mut(&mut w).set_box_collider(extra, BoxCollider::default())?;
        schedule.tick(&mut w, 0.125, &pool)?;
        assert!(Arc::ptr_eq(&before, &index(&w)));
        field.heights = vec![4.; 4].into();
        Arc::make_mut(&mut w).set_heightfield(terrain, field)?;
        schedule.tick(&mut w, 0.125, &pool)?;
        let raised = index(&w);
        assert!(!Arc::ptr_eq(&before, &raised));
        Arc::make_mut(&mut w).set_local(terrain, Mat4::from_translation(Vec3::X))?;
        schedule.tick(&mut w, 0.125, &pool)?;
        assert!(!Arc::ptr_eq(&raised, &index(&w)));
        Ok(())
    }
}
