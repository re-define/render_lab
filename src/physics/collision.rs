//! Serializable stationary or moving box shapes and a refittable broad phase.
//! Queries use affine-transformed boxes in the caller's simulation frame.
use crate::scene::{Id, World};
use anyhow::{Result, ensure};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

pub use crate::scene::keys::{CAPSULE, COLLIDER};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoxSurface {
    Solid,
    Platform,
    Anchor,
    Sensor,
}

impl BoxSurface {
    pub fn physical(self) -> bool {
        matches!(self, Self::Solid | Self::Platform)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BoxCollider {
    pub surface: BoxSurface,
    pub center: Vec3,
    pub half_extents: Vec3,
    pub layers: u32,
}
impl Default for BoxCollider {
    fn default() -> Self {
        Self {
            surface: BoxSurface::Solid,
            center: Vec3::ZERO,
            half_extents: Vec3::splat(0.5),
            layers: u32::MAX,
        }
    }
}
impl BoxCollider {
    pub(crate) fn pivot_local(self) -> Vec3 {
        -self.center / (2. * self.half_extents)
    }
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.center.is_finite()
                && self.half_extents.is_finite()
                && self.half_extents.min_element() > 0.,
            "invalid collider bounds"
        );
        Ok(())
    }
    pub(crate) fn box_transform(self, model: Mat4) -> Mat4 {
        model
            * Mat4::from_scale_rotation_translation(
                self.half_extents * 2.,
                glam::Quat::IDENTITY,
                self.center,
            )
    }
}
impl World {
    pub fn set_box_collider(&mut self, id: Id, collider: BoxCollider) -> Result<()> {
        ensure!(
            self.entities.contains_key(&id),
            "unknown collider owner {id}"
        );
        collider.validate()?;
        crate::physics::register_scene_hooks();
        self.set_typed_component(id, COLLIDER, collider);
        Ok(())
    }

    pub fn set_capsule_collider(&mut self, id: Id, capsule: Capsule) -> Result<()> {
        ensure!(
            self.entities.contains_key(&id),
            "unknown capsule owner {id}"
        );
        capsule.validate()?;
        crate::physics::register_scene_hooks();
        self.set_typed_component(id, CAPSULE, capsule);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Capsule {
    pub radius: f32,
    pub height: f32,
    pub mask: u32,
}
impl Default for Capsule {
    fn default() -> Self {
        let cfg = crate::config::simulation::physics();
        Self {
            radius: cfg.capsule_radius_m,
            height: cfg.capsule_height_m,
            mask: u32::MAX,
        }
    }
}
impl Capsule {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.radius.is_finite()
                && self.radius > 0.
                && self.height.is_finite()
                && self.height >= 2. * self.radius,
            "invalid upright capsule"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub lo: Vec3,
    pub hi: Vec3,
}
impl Bounds {
    pub fn for_box(m: Mat4) -> Self {
        let center = m.w_axis.truncate();
        let extent =
            (m.x_axis.truncate().abs() + m.y_axis.truncate().abs() + m.z_axis.truncate().abs())
                * 0.5;
        Self {
            lo: center - extent,
            hi: center + extent,
        }
    }
    pub fn transformed(self, m: Mat4) -> Self {
        Self::for_box(
            m * Mat4::from_scale_rotation_translation(
                self.hi - self.lo,
                glam::Quat::IDENTITY,
                (self.lo + self.hi) * 0.5,
            ),
        )
    }
    pub fn union(self, b: Self) -> Self {
        Self {
            lo: self.lo.min(b.lo),
            hi: self.hi.max(b.hi),
        }
    }
    pub fn overlaps(self, b: Self) -> bool {
        self.hi.cmpge(b.lo).all() && self.lo.cmple(b.hi).all()
    }
}
#[derive(Clone)]
enum Children {
    Leaf(usize),
    Pair(usize, usize),
}
#[derive(Clone, Default)]
pub(crate) struct BoxIndex {
    nodes: Vec<(Bounds, Children)>,
    built_cost: f32,
}
impl BoxIndex {
    pub fn build(bounds: &[Bounds]) -> Self {
        fn branch(
            nodes: &mut Vec<(Bounds, Children)>,
            bounds: &[Bounds],
            ids: &mut [usize],
        ) -> usize {
            let area = ids
                .iter()
                .map(|&i| bounds[i])
                .reduce(Bounds::union)
                .unwrap();
            let children = if ids.len() == 1 {
                Children::Leaf(ids[0])
            } else {
                let d = area.hi - area.lo;
                let axis = if d.x >= d.y && d.x >= d.z {
                    0
                } else if d.z >= d.y {
                    2
                } else {
                    1
                };
                let mid = ids.len() / 2;
                ids.select_nth_unstable_by(mid, |&a, &b| {
                    (bounds[a].lo[axis] + bounds[a].hi[axis])
                        .total_cmp(&(bounds[b].lo[axis] + bounds[b].hi[axis]))
                        .then(a.cmp(&b))
                });
                let (left, right) = ids.split_at_mut(mid);
                Children::Pair(branch(nodes, bounds, left), branch(nodes, bounds, right))
            };
            nodes.push((area, children));
            nodes.len() - 1
        }
        let mut nodes = Vec::with_capacity(bounds.len() * 2);
        if !bounds.is_empty() {
            branch(
                &mut nodes,
                bounds,
                &mut (0..bounds.len()).collect::<Vec<_>>(),
            );
        }
        let mut tree = Self {
            nodes,
            built_cost: 0.,
        };
        tree.built_cost = tree.cost();
        tree
    }
    fn cost(&self) -> f32 {
        let area = |b: Bounds| {
            let d = b.hi - b.lo;
            d.x * d.y + d.y * d.z + d.x * d.z
        };
        let root = self.nodes.last().map_or(0., |(bounds, _)| area(*bounds));
        if root <= f32::EPSILON {
            return 0.;
        }
        self.nodes
            .iter()
            .filter(|(_, children)| matches!(children, Children::Pair(..)))
            .map(|(b, _)| area(*b) / root)
            .sum()
    }
    pub fn refit(&mut self, bounds: &[Bounds]) {
        for i in 0..self.nodes.len() {
            self.nodes[i].0 = match self.nodes[i].1 {
                Children::Leaf(k) => bounds[k],
                Children::Pair(a, b) => self.nodes[a].0.union(self.nodes[b].0),
            };
        }
        // A translation preserves cost. Interleaving formerly disjoint leaves increases it.
        if bounds.len() > 2 && self.cost() > self.built_cost * 1.5 {
            *self = Self::build(bounds);
        }
    }
    pub fn translate(&mut self, delta: Vec3) {
        for (bounds, _) in &mut self.nodes {
            bounds.lo += delta;
            bounds.hi += delta;
        }
    }
    pub fn query(&self, area: Bounds, mut found: impl FnMut(usize)) {
        let Some(root) = self.nodes.len().checked_sub(1) else {
            return;
        };
        let mut stack = [0usize; 64];
        let mut overflow = Vec::new();
        let mut sp = 1usize;
        stack[0] = root;
        while sp > 0 || !overflow.is_empty() {
            let i = if let Some(v) = overflow.pop() {
                v
            } else {
                sp -= 1;
                stack[sp]
            };
            let (bounds, ref children) = self.nodes[i];
            if !bounds.overlaps(area) {
                continue;
            }
            match *children {
                Children::Leaf(k) => found(k),
                Children::Pair(a, b) => {
                    if sp + 2 <= stack.len() {
                        stack[sp] = b;
                        stack[sp + 1] = a;
                        sp += 2;
                    } else {
                        overflow.push(b);
                        overflow.push(a);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refitted_hierarchy_finds_exactly_the_linear_scan_after_cell_crossings() {
        let mut bounds: Vec<_> = (0..1024)
            .map(|i| {
                Bounds::for_box(Mat4::from_translation(Vec3::new(
                    (i % 32) as f32 * 2.,
                    0.,
                    (i / 32) as f32 * 2.,
                )))
            })
            .collect();
        let mut index = BoxIndex::build(&bounds);
        bounds.swap(0, 1023);
        index.refit(&bounds);
        for i in 0..32 {
            let area = Bounds {
                lo: Vec3::new(i as f32, 0., 0.),
                hi: Vec3::new(i as f32 + 2., 2., 3.),
            };
            let expected: Vec<_> = bounds
                .iter()
                .enumerate()
                .filter(|(_, b)| b.overlaps(area))
                .map(|(i, _)| i)
                .collect();
            let mut actual = Vec::new();
            index.query(area, |id| actual.push(id));
            actual.sort_unstable();
            assert_eq!(actual, expected);
        }
    }
}
