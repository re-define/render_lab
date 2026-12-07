//! Recover prior transforms for unchanged shapes and reference frames after a binding edit.
use super::{CollisionBinding, CollisionWorld, Placement};
use crate::scene::Id;
use glam::Mat4;
use std::{collections::BTreeSet, sync::Arc};

pub(crate) struct History(Option<Samples>);

struct Samples {
    binding: Arc<CollisionBinding>,
    boxes: Arc<Vec<Placement>>,
    nodes: Arc<Vec<Mat4>>,
    remap: Option<Remap>,
}

#[derive(Clone)]
struct Remap {
    boxes: Vec<Option<usize>>,
    nodes: Vec<Option<usize>>,
    continuous_parents: BTreeSet<Id>,
}

impl Remap {
    fn between(old: &CollisionBinding, current: &CollisionBinding) -> Self {
        let old_indices: crate::scene::IdMap<_> = old
            .nodes
            .iter()
            .enumerate()
            .map(|(i, &(id, _))| (id, i))
            .collect();
        let same_entity = |id| old.incarnations.get(&id) == current.incarnations.get(&id);
        // A local sample only has meaning if it is still expressed in the same hierarchy.
        // Parent nodes always precede children in a binding.
        let mut nodes = Vec::with_capacity(current.nodes.len());
        for &(id, parent) in &current.nodes {
            let previous = old_indices.get(&id).copied().filter(|&i| {
                same_entity(id)
                    && match (parent, old.nodes[i].1) {
                        (None, None) => true,
                        (Some(p), Some(old_parent)) => nodes[p] == Some(old_parent),
                        _ => false,
                    }
            });
            nodes.push(previous);
        }
        let boxes = current
            .boxes
            .iter()
            .map(|shape| {
                let node = nodes[shape.node]?;
                let i = old.boxes.binary_search_by_key(&shape.id, |s| s.id).ok()?;
                let previous = &old.boxes[i];
                (previous.node == node && previous.collider == shape.collider).then_some(i)
            })
            .collect();
        let continuous_parents = current
            .parents
            .iter()
            .filter_map(|(&id, parent)| {
                let old_parent = old.parents.get(&id)?;
                let matched = match (parent, old_parent) {
                    (None, None) => true,
                    (Some(i), Some(old)) => nodes[*i] == Some(*old),
                    _ => false,
                };
                (same_entity(id) && matched).then_some(id)
            })
            .collect();
        Self {
            nodes,
            boxes,
            continuous_parents,
        }
    }
}

impl History {
    pub(crate) fn new(last: Option<&CollisionWorld>, binding: &Arc<CollisionBinding>) -> Self {
        Self(last.map(|q| Samples {
            binding: q.binding.clone(),
            boxes: q.boxes.clone(),
            nodes: q.transforms.clone(),
            remap: (!Arc::ptr_eq(&q.binding, binding)).then(|| Remap::between(&q.binding, binding)),
        }))
    }

    pub(crate) fn placement(&self, i: usize) -> Option<&Placement> {
        let samples = self.0.as_ref()?;
        let old = match &samples.remap {
            Some(map) => map.boxes[i]?,
            None => i,
        };
        samples.boxes.get(old)
    }

    pub(crate) fn parent(&self, actor: Id, i: usize) -> Option<Mat4> {
        let samples = self.0.as_ref()?;
        let old = match &samples.remap {
            Some(map) if map.continuous_parents.contains(&actor) => map.nodes[i]?,
            Some(_) => return None,
            None => i,
        };
        samples.nodes.get(old).copied()
    }

    pub(crate) fn rebased(&self, shift: glam::Vec3) -> Self {
        let shift4 = shift.extend(0.);
        Self(self.0.as_ref().map(|samples| {
            Samples {
                binding: samples.binding.clone(),
                boxes: Arc::new(
                    samples
                        .boxes
                        .iter()
                        .enumerate()
                        .map(|(i, p)| {
                            let mut p = *p;
                            p.world.w_axis -= shift4;
                            let node = samples.binding.boxes[i].node;
                            if samples.binding.nodes[node].1.is_none() {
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
                        .collect(),
                ),
                nodes: Arc::new(
                    samples
                        .nodes
                        .iter()
                        .map(|&m| {
                            let mut m = m;
                            m.w_axis -= shift4;
                            m
                        })
                        .collect(),
                ),
                remap: samples.remap.clone(),
            }
        }))
    }
}
