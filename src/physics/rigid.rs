//! Unified rigid-body narrow-phase (OBB-OBB multi-point manifold, box-capsule, capsule-capsule),
//! iterative sequential-impulse contact solver, and linear/angular sleep thresholds.
use super::{AngularBody, Capsule, collision::Bounds, depenetrate_capsule};
use crate::scene::Id;
use glam::{Mat4, Quat, Vec3};

/// Sequential-impulse velocity solver passes per tick for stacked contact convergence.
pub const SOLVER_ITERATIONS: usize = 4;
/// Rest velocity threshold (m/s) below which a supported body can settle without jitter.
pub const SLEEP_LINEAR_SPEED: f32 = 0.02;
/// Rest angular speed threshold (rad/s) below which a supported body can settle.
pub const SLEEP_ANGULAR_SPEED: f32 = 0.02;

#[derive(Clone, Copy)]
pub enum RigidShape {
    Box(Mat4),
    Capsule { sole: Vec3, shape: Capsule },
}

impl RigidShape {
    pub fn bounds(self) -> Bounds {
        match self {
            Self::Box(m) => Bounds::for_box(m),
            Self::Capsule { sole, shape } => {
                let r = Vec3::new(shape.radius, 0., shape.radius);
                Bounds {
                    lo: sole - r,
                    hi: sole + r + Vec3::Y * shape.height,
                }
            }
        }
    }
}

/// One contact point in a rigid-body manifold; normal points from body A toward body B.
#[derive(Clone, Copy, Debug)]
pub struct ContactPoint {
    pub normal: Vec3,
    pub depth: f32,
    pub point: Vec3,
}

/// Contact manifold holding up to 4 clipped points for stable box-on-box stacking.
#[derive(Clone, Copy, Debug)]
pub struct ContactManifold {
    pub normal: Vec3,
    pub points: [ContactPoint; 4],
    pub count: usize,
}

impl ContactManifold {
    pub fn single(normal: Vec3, depth: f32, point: Vec3) -> Self {
        let cp = ContactPoint {
            normal,
            depth,
            point,
        };
        Self {
            normal,
            points: [cp; 4],
            count: 1,
        }
    }

    pub fn slice(&self) -> &[ContactPoint] {
        &self.points[..self.count]
    }
}

pub struct RigidSolverBody {
    pub index: usize,
    pub id: Id,
    pub mask: u32,
    pub shape: RigidShape,
    pub bounds: Bounds,
    pub position: Vec3,
    pub frame: Mat4,
    pub orientation: Quat,
    pub parent_rotation: Quat,
    pub angular: Option<AngularBody>,
    pub spin_changed: bool,
    pub inverse_mass: f32,
    pub velocity: Vec3,
    pub restitution: f32,
    pub correction: Vec3,
    pub support: Option<Id>,
}

impl RigidSolverBody {
    fn inertia(&self, impulse: Vec3) -> Vec3 {
        self.angular.map_or(Vec3::ZERO, |a| {
            self.orientation * ((self.orientation.conjugate() * impulse) / a.inertia)
        })
    }

    fn velocity_at(&self, r: Vec3) -> Vec3 {
        self.velocity
            + self
                .inertia(
                    self.angular
                        .map_or(Vec3::ZERO, |a| self.parent_rotation * a.momentum),
                )
                .cross(r)
    }

    fn effective_mass(&self, r: Vec3, n: Vec3) -> f32 {
        self.inverse_mass + self.inertia(r.cross(n)).cross(r).dot(n)
    }

    fn apply_impulse(&mut self, r: Vec3, j: Vec3) {
        self.velocity += j * self.inverse_mass;
        if let Some(a) = &mut self.angular {
            a.momentum += self.parent_rotation.conjugate() * r.cross(j);
            self.spin_changed = true;
        }
    }

    /// True when the body is resting on a support with negligible linear and angular speed.
    pub fn should_sleep(&self) -> bool {
        if self.support.is_none()
            || self.velocity.length_squared() > SLEEP_LINEAR_SPEED * SLEEP_LINEAR_SPEED
        {
            return false;
        }
        self.angular.is_none_or(|a| {
            let omega = self.inertia(self.parent_rotation * a.momentum);
            omega.length_squared() <= SLEEP_ANGULAR_SPEED * SLEEP_ANGULAR_SPEED
        })
    }
}

fn extent(edges: &[Vec3; 3], n: Vec3) -> f32 {
    edges.iter().map(|e| e.dot(n).abs()).sum()
}

fn feature(edges: &[Vec3; 3], n: Vec3) -> Vec3 {
    edges
        .iter()
        .map(|e| {
            let d = e.dot(n);
            if d.abs() <= 1e-5 * e.length() {
                Vec3::ZERO
            } else {
                *e * d.signum()
            }
        })
        .sum()
}

/// SAT OBB-OBB narrow-phase returning a face-clipped contact manifold (up to 4 corners for
/// face-face contacts, preserving symmetric zero torque on centred impacts).
pub fn box_contact_manifold(a: Mat4, b: Mat4) -> Option<ContactManifold> {
    let edges = |m: Mat4| [m.x_axis, m.y_axis, m.z_axis].map(|v| v.truncate() * 0.5);
    let ea = edges(a);
    let eb = edges(b);
    let ca = a.w_axis.truncate();
    let cb = b.w_axis.truncate();
    let d = cb - ca;
    let mut best = (Vec3::ZERO, f32::INFINITY);
    let mut check = |axis: Vec3| {
        let Some(axis) = axis.try_normalize() else {
            return true;
        };
        let signed = d.dot(axis);
        let overlap = extent(&ea, axis) + extent(&eb, axis) - signed.abs();
        if overlap < 0. {
            return false;
        }
        if overlap < best.1 {
            best = (if signed < 0. { -axis } else { axis }, overlap);
        }
        true
    };
    for i in 0..3 {
        if !check(ea[i].cross(ea[(i + 1) % 3])) || !check(eb[i].cross(eb[(i + 1) % 3])) {
            return None;
        }
        for edge in eb {
            if !check(ea[i].cross(edge)) {
                return None;
            }
        }
    }
    let (normal, depth) = best;
    // Check if the separating axis is parallel to a face of both boxes (face-face contact):
    // build up to 4 symmetric contact corners clipped to the overlapping face rectangle.
    let face_axis = |e: &[Vec3; 3], n: Vec3| -> Option<(usize, Vec3, Vec3, Vec3)> {
        let mut best_i = 0;
        let mut best_dot = 0.0f32;
        for (i, axis) in e.iter().enumerate() {
            let Some(u) = axis.try_normalize() else {
                continue;
            };
            let dot = u.dot(n).abs();
            if dot > best_dot {
                best_dot = dot;
                best_i = i;
            }
        }
        (best_dot > 0.995).then(|| {
            let u = e[(best_i + 1) % 3];
            let v = e[(best_i + 2) % 3];
            (best_i, e[best_i], u, v)
        })
    };
    if let (Some((_, fa, ua, va)), Some((_, fb, ub, vb))) =
        (face_axis(&ea, normal), face_axis(&eb, -normal))
    {
        let center_a = ca + fa * fa.dot(normal).signum();
        let center_b = cb + fb * fb.dot(-normal).signum();
        let mid_n = (center_a + center_b) * 0.5;
        let (u_dir, v_dir) = (ua.normalize_or_zero(), va.normalize_or_zero());
        let half_ua = ua.length();
        let half_va = va.length();
        let half_ub = ub.dot(u_dir).abs() + vb.dot(u_dir).abs();
        let half_vb = ub.dot(v_dir).abs() + vb.dot(v_dir).abs();
        let rel_u = (cb - ca).dot(u_dir);
        let rel_v = (cb - ca).dot(v_dir);
        let min_u = (-half_ua).max(rel_u - half_ub);
        let max_u = half_ua.min(rel_u + half_ub);
        let min_v = (-half_va).max(rel_v - half_vb);
        let max_v = half_va.min(rel_v + half_vb);
        if max_u - min_u > 1e-3 && max_v - min_v > 1e-3 {
            let base = mid_n - u_dir * (mid_n - ca).dot(u_dir) - v_dir * (mid_n - ca).dot(v_dir);
            let corners = [
                base + u_dir * min_u + v_dir * min_v,
                base + u_dir * max_u + v_dir * min_v,
                base + u_dir * max_u + v_dir * max_v,
                base + u_dir * min_u + v_dir * max_v,
            ];
            return Some(ContactManifold {
                normal,
                points: corners.map(|point| ContactPoint {
                    normal,
                    depth,
                    point,
                }),
                count: 4,
            });
        }
    }
    let p = (ca + feature(&ea, normal) + cb + feature(&eb, -normal)) * 0.5;
    Some(ContactManifold::single(normal, depth, p))
}

pub fn contact_manifold(a: RigidShape, b: RigidShape) -> Option<ContactManifold> {
    match (a, b) {
        (RigidShape::Box(a), RigidShape::Box(b)) => box_contact_manifold(a, b),
        (RigidShape::Box(m), RigidShape::Capsule { sole, shape }) => {
            let (n, depth) = depenetrate_capsule(shape, sole, m)?;
            let y = m
                .w_axis
                .y
                .clamp(sole.y + shape.radius, sole.y + shape.height - shape.radius);
            Some(ContactManifold::single(
                n,
                depth,
                Vec3::new(sole.x, y, sole.z) - n * (shape.radius - 0.5 * depth),
            ))
        }
        (RigidShape::Capsule { .. }, RigidShape::Box(_)) => contact_manifold(b, a).map(|mut m| {
            m.normal = -m.normal;
            for p in &mut m.points[..m.count] {
                p.normal = -p.normal;
            }
            m
        }),
        (
            RigidShape::Capsule { sole: a, shape: sa },
            RigidShape::Capsule { sole: b, shape: sb },
        ) => {
            let la = a.y + sa.radius;
            let ha = a.y + sa.height - sa.radius;
            let lb = b.y + sb.radius;
            let hb = b.y + sb.height - sb.radius;
            let ay = ((la.max(lb) + ha.min(hb)) * 0.5).clamp(la, ha);
            let by = ay.clamp(lb, hb);
            let pa = Vec3::new(a.x, ay, a.z);
            let pb = Vec3::new(b.x, by, b.z);
            let delta = pb - pa;
            let depth = sa.radius + sb.radius - delta.length();
            let n = delta.try_normalize().unwrap_or(Vec3::Y);
            (depth >= 0.)
                .then(|| ContactManifold::single(n, depth, pa + n * (sa.radius - 0.5 * depth)))
        }
    }
}

struct PairConstraint {
    a: usize,
    b: usize,
    manifold: ContactManifold,
    accumulated_jn: [f32; 4],
}

/// Deterministic sweep-and-prune broad-phase + multi-point manifold + iterative sequential-impulse
/// contact solver with accumulated-impulse clamping and sleep suppression.
pub fn solve_rigid_pairs(bodies: &mut [RigidSolverBody], friction: f32, walkable_normal_y: f32) {
    if bodies.len() < 2 {
        return;
    }
    bodies.sort_unstable_by(|a, b| {
        a.bounds
            .lo
            .x
            .total_cmp(&b.bounds.lo.x)
            .then(a.id.cmp(&b.id))
    });
    let mut constraints = Vec::new();
    for i in 0..bodies.len() {
        for j in (i + 1)..bodies.len() {
            let (a, b) = (&bodies[i], &bodies[j]);
            if a.bounds.hi.x < b.bounds.lo.x {
                break;
            }
            if a.mask & b.mask == 0
                || !a.bounds.hi.cmpge(b.bounds.lo).all()
                || !b.bounds.hi.cmpge(a.bounds.lo).all()
            {
                continue;
            }
            if let Some(manifold) = contact_manifold(a.shape, b.shape) {
                constraints.push(PairConstraint {
                    a: i,
                    b: j,
                    manifold,
                    accumulated_jn: [0.0; 4],
                });
            }
        }
    }
    if constraints.is_empty() {
        return;
    }

    // 1. Positional projection & support classification (once per pair).
    for c in &constraints {
        let (left, right) = bodies.split_at_mut(c.b);
        let a = &mut left[c.a];
        let b = &mut right[0];
        let n = c.manifold.normal;
        let max_depth = c
            .manifold
            .slice()
            .iter()
            .map(|p| p.depth)
            .fold(0.0f32, f32::max);
        let total = a.inverse_mass + b.inverse_mass;
        if total > 0. {
            let depth = (max_depth - (b.correction - a.correction).dot(n)).max(0.);
            a.correction -= n * (depth * a.inverse_mass / total);
            b.correction += n * (depth * b.inverse_mass / total);
        }
        if a.parent_rotation.mul_vec3(Vec3::Y).dot(-n) >= walkable_normal_y {
            a.support = Some(b.id);
        }
        if b.parent_rotation.mul_vec3(Vec3::Y).dot(n) >= walkable_normal_y {
            b.support = Some(a.id);
        }
    }

    // 2. Iterative sequential impulse velocity solver across all contact points.
    for iter in 0..SOLVER_ITERATIONS {
        for c in &mut constraints {
            let (left, right) = bodies.split_at_mut(c.b);
            let a = &mut left[c.a];
            let b = &mut right[0];
            let e = if iter == 0 {
                a.restitution.min(b.restitution)
            } else {
                0.0
            };
            let count = c.manifold.count;
            let weight = 1.0 / (count as f32);
            for idx in 0..count {
                let cp = c.manifold.points[idx];
                let n = cp.normal;
                let ra = cp.point - a.position;
                let rb = cp.point - b.position;
                let relative = b.velocity_at(rb) - a.velocity_at(ra);
                let closing = relative.dot(n);
                let bounce = if -closing > 0.35 { e } else { 0.0 };
                let denom = a.effective_mass(ra, n) + b.effective_mass(rb, n);
                if denom <= 1e-10 {
                    continue;
                }
                let raw_delta = -(1.0 + bounce) * closing * weight / denom;
                let prev = c.accumulated_jn[idx];
                let next = (prev + raw_delta).max(0.0);
                let jn = next - prev;
                c.accumulated_jn[idx] = next;
                if jn.abs() > 0.0 {
                    a.apply_impulse(ra, -n * jn);
                    b.apply_impulse(rb, n * jn);
                }
                if next > 0.0 {
                    let relative = b.velocity_at(rb) - a.velocity_at(ra);
                    if let Some(t) = (relative - n * relative.dot(n)).try_normalize() {
                        let t_denom = a.effective_mass(ra, t) + b.effective_mass(rb, t);
                        if t_denom > 1e-10 {
                            let jt = (relative.dot(t) * weight / t_denom)
                                .clamp(-next * friction, next * friction);
                            a.apply_impulse(ra, t * jt);
                            b.apply_impulse(rb, -t * jt);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::{CAPSULE, CollisionWorld, PhysicsBackend, QueryFilter};
    use crate::scene::{Entity, World};
    use crate::sim::{FixedDomain, Schedule};
    use std::sync::Arc;

    #[test]
    fn box_on_box_face_contact_produces_four_point_manifold() {
        let a = Mat4::from_translation(Vec3::new(0., 0., 0.));
        let b = Mat4::from_translation(Vec3::new(0., 0.9, 0.));
        let m = box_contact_manifold(a, b).expect("overlapping stacked boxes");
        assert_eq!(m.count, 4);
        assert!(m.normal.y > 0.99);
    }

    #[test]
    fn collision_world_indexes_capsules_through_physics_backend() -> anyhow::Result<()> {
        let mut w = World::default();
        let cap_id = w.spawn(Entity {
            local: Mat4::from_translation(Vec3::new(0., 1., 0.)),
            ..Default::default()
        });
        let cap = Capsule {
            radius: 0.4,
            height: 1.8,
            mask: u32::MAX,
        };
        w.set_typed_component(cap_id, CAPSULE, cap);

        let mut schedule = Schedule::default();
        crate::physics::world::queries::register_queries(
            &mut schedule,
            FixedDomain {
                name: "test_cap_query",
                step: std::time::Duration::from_secs_f64(1. / 60.),
                max_steps: 4,
            },
        )?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut world = Arc::new(w);
        schedule.tick(&mut world, 1. / 60., &pool)?;

        let cw = world.simulation_resources[crate::physics::world::queries::WORLD_QUERY]
            .downcast_ref::<CollisionWorld>()
            .expect("published CollisionWorld");
        let backend: &dyn PhysicsBackend = cw;
        let hit = backend
            .ray_cast(
                Vec3::new(-3., 1., 0.),
                Vec3::new(3., 1., 0.),
                QueryFilter::default(),
            )
            .expect("ray must hit indexed capsule collider");
        assert_eq!(hit.entity, cap_id);
        assert!(hit.normal.x < -0.9);
        Ok(())
    }
}
