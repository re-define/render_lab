//! A regular height grid stored once per terrain tile. Queries enumerate only intersected
//! grid cells. Each quad uses the diagonal from its upper-left to lower-right vertex.
use super::{Capsule, collision::Bounds};
use crate::scene::{Id, World};
use anyhow::{Result, ensure};
use glam::{Mat4, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub use crate::scene::keys::HEIGHTFIELD;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeightField {
    /// Vertex counts, including both grid endpoints.
    pub size: [u32; 2],
    pub spacing: Vec2,
    pub heights: Arc<[f32]>,
    pub layers: u32,
}

impl HeightField {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.size.iter().all(|v| *v >= 2)
                && (self.size[0] as usize).checked_mul(self.size[1] as usize)
                    == Some(self.heights.len())
                && self.spacing.is_finite()
                && self.spacing.min_element() > 0.
                && self.heights.iter().all(|v| v.is_finite()),
            "invalid heightfield"
        );
        Ok(())
    }
    pub(crate) fn local_bounds(&self) -> Bounds {
        let mut lo_y = f32::INFINITY;
        let mut hi_y = f32::NEG_INFINITY;
        for &h in self.heights.iter() {
            lo_y = lo_y.min(h);
            hi_y = hi_y.max(h);
        }
        Bounds {
            lo: Vec3::new(0., lo_y, 0.),
            hi: Vec3::new(
                (self.size[0] - 1) as f32 * self.spacing.x,
                hi_y,
                (self.size[1] - 1) as f32 * self.spacing.y,
            ),
        }
    }
    pub(super) fn visit(&self, m: Mat4, bounds: Bounds, mut f: impl FnMut([Vec3; 3])) {
        let area = bounds.transformed(m.inverse());
        let lo = Vec2::new(area.lo.x, area.lo.z) / self.spacing;
        let hi = Vec2::new(area.hi.x, area.hi.z) / self.spacing;
        let extent = Vec2::new((self.size[0] - 1) as f32, (self.size[1] - 1) as f32);
        if hi.min_element() < 0. || lo.cmpgt(extent).any() {
            return;
        }
        // On a shared grid line both adjacent triangles are valid contacts.
        let start = (lo.ceil() - 1.).max(Vec2::ZERO).as_uvec2();
        let end = hi.floor().min(extent - 1.).as_uvec2();
        let vertex = |x: u32, z: u32| {
            m.transform_point3(Vec3::new(
                x as f32 * self.spacing.x,
                self.heights[(z * self.size[0] + x) as usize],
                z as f32 * self.spacing.y,
            ))
        };
        for z in start.y..=end.y {
            for x in start.x..=end.x {
                let (a, b, c, d) = (
                    vertex(x, z),
                    vertex(x + 1, z),
                    vertex(x, z + 1),
                    vertex(x + 1, z + 1),
                );
                for tri in [[a, c, d], [a, d, b]] {
                    let [p, q, r] = tri;
                    if p.min(q).min(r).cmple(bounds.hi).all()
                        && p.max(q).max(r).cmpge(bounds.lo).all()
                    {
                        f(tri)
                    }
                }
            }
        }
    }
}

impl crate::scene::regions::Prototype {
    /// Cook an immutable [`HeightField`] into the same content-addressed directory as placement pages.
    pub fn heightfield(
        directory: &std::path::Path,
        name: String,
        field: &HeightField,
    ) -> Result<Self> {
        field.validate()?;
        Self::from_heightfield_samples(
            directory,
            name,
            field.size,
            field.spacing,
            field.layers,
            &field.heights,
        )
    }
}

impl World {
    pub fn set_heightfield(&mut self, id: Id, h: HeightField) -> Result<()> {
        ensure!(
            self.entities.contains_key(&id),
            "unknown terrain owner {id}"
        );
        h.validate()?;
        crate::physics::register_scene_hooks();
        self.set_typed_component(id, HEIGHTFIELD, h);
        Ok(())
    }
}

pub(super) fn cast_ray(a: Vec3, b: Vec3, tri: [Vec3; 3]) -> Option<(f32, Vec3)> {
    let [p, q, r] = tri;
    let n = (q - p).cross(r - p).try_normalize()?;
    let d = n.dot(b - a);
    if d.abs() < 1e-10 {
        return None;
    }
    let t = n.dot(p - a) / d;
    if !(0. ..=1.).contains(&t) {
        return None;
    }
    let at = a.lerp(b, t);
    for (u, v) in [(p, q), (q, r), (r, p)] {
        if (v - u).cross(at - u).dot(n) < -1e-5 {
            return None;
        }
    }
    Some((t, if d < 0. { n } else { -n }))
}

pub(super) fn capsule_contact(shape: Capsule, at: Vec3, tri: [Vec3; 3]) -> (f32, Vec3, Vec3) {
    use super::sweep::{closest_edge_points, closest_triangle};
    let [a, b, c] = tri;
    let p = at + Vec3::Y * shape.radius;
    let q = at + Vec3::Y * (shape.height - shape.radius);
    let n = (b - a).cross(c - a).normalize();
    let mut witness = closest_triangle(p, a, b, c);
    let mut gap = p - witness;
    let mut take = |v: Vec3, pt: Vec3| {
        if v.length_squared() < gap.length_squared() {
            gap = v;
            witness = pt
        }
    };
    let nearest = closest_triangle(q, a, b, c);
    take(q - nearest, nearest);
    if let Some((t, _)) = cast_ray(p, q, tri) {
        take(Vec3::ZERO, p.lerp(q, t));
    }
    for (l, r) in [(a, b), (b, c), (c, a)] {
        let (cap, pt) = closest_edge_points(p, q, l, r);
        let v = cap - pt;
        take(v, pt);
    }
    let normal = gap
        .try_normalize()
        .unwrap_or(if (p - a).dot(n) >= 0. { n } else { -n });
    (gap.length() - shape.radius, normal, witness)
}

pub(super) fn sweep_triangle(
    shape: Capsule,
    a: Vec3,
    b: Vec3,
    tri: [Vec3; 3],
) -> Option<(f32, Vec3, Vec3, f32)> {
    let motion = b - a;
    let mut t = 0.;
    for _ in 0..crate::config::simulation::physics().triangle_sweep_iterations {
        let (gap, n, p) = capsule_contact(shape, a.lerp(b, t), tri);
        if gap <= 1e-5 {
            return (gap < -1e-5 || n.dot(motion) < 0.).then_some((t, n, p, (-gap).max(0.)));
        }
        let closing = -motion.dot(n);
        if closing <= 1e-8 {
            return None;
        }
        t += gap / closing;
        if t > 1. {
            return None;
        }
    }
    None
}
