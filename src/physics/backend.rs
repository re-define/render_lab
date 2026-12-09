//! Swappable spatial collision query backend trait decoupling gameplay, movement, and animation
//! from concrete BVH / physics-engine implementations.
use super::{Capsule, CollisionWorld, Hit, QueryFilter, collision::Bounds};
use crate::scene::Id;
use glam::{Mat4, Vec3};

/// Read-only world-space collision query interface backed by [`CollisionWorld`] or a custom
/// physics engine adapter (e.g. Rapier / Jolt / PhysX).
pub trait PhysicsBackend: Send + Sync {
    fn ray_cast(&self, start: Vec3, end: Vec3, filter: QueryFilter) -> Option<Hit>;
    fn capsule_cast(
        &self,
        shape: Capsule,
        start: Vec3,
        end: Vec3,
        filter: QueryFilter,
    ) -> Option<Hit>;
    fn overlap_capsule(&self, shape: Capsule, sole: Vec3, filter: QueryFilter) -> Vec<Hit>;
    fn parent_world(&self, actor: Id) -> Mat4;
    fn nearby_solid_boxes(&self, center: Vec3, radius: f32) -> Vec<Mat4>;
    /// Push a world-space sphere out of nearby solid boxes, capsules, and terrain heightfields.
    fn depenetrate_sphere(&self, center: &mut Vec3, radius: f32, layers: u32) {
        let mut c = *center;
        let sphere = Capsule {
            radius,
            height: 2.0 * radius,
            mask: layers,
        };
        let hits = self.overlap_capsule(
            sphere,
            c - Vec3::Y * radius,
            QueryFilter {
                layers,
                exclude: None,
                sensors: false,
                solids: true,
            },
        );
        for hit in hits {
            if hit.depth > 0.0 {
                c += hit.normal * hit.depth;
            }
        }
        *center = c;
    }
}

impl PhysicsBackend for CollisionWorld {
    fn ray_cast(&self, start: Vec3, end: Vec3, filter: QueryFilter) -> Option<Hit> {
        CollisionWorld::ray_cast(self, start, end, filter)
    }

    fn capsule_cast(
        &self,
        shape: Capsule,
        start: Vec3,
        end: Vec3,
        filter: QueryFilter,
    ) -> Option<Hit> {
        CollisionWorld::capsule_cast(self, shape, start, end, filter)
    }

    fn overlap_capsule(&self, shape: Capsule, sole: Vec3, filter: QueryFilter) -> Vec<Hit> {
        CollisionWorld::overlap_capsule(self, shape, sole, filter)
    }

    fn parent_world(&self, actor: Id) -> Mat4 {
        CollisionWorld::parent_world(self, actor)
    }

    fn nearby_solid_boxes(&self, center: Vec3, radius: f32) -> Vec<Mat4> {
        let r = radius.max(0.);
        let area = Bounds {
            lo: center - Vec3::splat(r),
            hi: center + Vec3::splat(r),
        };
        let mut out = Vec::new();
        self.visit_solid_boxes_in(area, |m| out.push(m));
        out
    }
}

impl<T: PhysicsBackend + ?Sized> PhysicsBackend for std::sync::Arc<T> {
    fn ray_cast(&self, start: Vec3, end: Vec3, filter: QueryFilter) -> Option<Hit> {
        (**self).ray_cast(start, end, filter)
    }

    fn capsule_cast(
        &self,
        shape: Capsule,
        start: Vec3,
        end: Vec3,
        filter: QueryFilter,
    ) -> Option<Hit> {
        (**self).capsule_cast(shape, start, end, filter)
    }

    fn overlap_capsule(&self, shape: Capsule, sole: Vec3, filter: QueryFilter) -> Vec<Hit> {
        (**self).overlap_capsule(shape, sole, filter)
    }

    fn parent_world(&self, actor: Id) -> Mat4 {
        (**self).parent_world(actor)
    }

    fn nearby_solid_boxes(&self, center: Vec3, radius: f32) -> Vec<Mat4> {
        (**self).nearby_solid_boxes(center, radius)
    }
}
