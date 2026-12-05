//! Deterministic sweep-and-prune for awake ordinary bodies. Shapes and contact equations are
//! evaluated in world space, including bodies under different transformed parents.
use super::*;
use crate::physics::{BoxCollider, Capsule, collision::Bounds, depenetrate_capsule};
use glam::Quat;

#[derive(Clone, Copy)]
enum Shape {
    Box(Mat4),
    Capsule { sole: Vec3, shape: Capsule },
}

impl Shape {
    fn bounds(self) -> Bounds {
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

struct Rigid {
    index: usize,
    id: Id,
    mask: u32,
    shape: Shape,
    bounds: Bounds,
    position: Vec3,
    frame: Mat4,
    orientation: Quat,
    parent_rotation: Quat,
    angular: Option<AngularBody>,
    spin_changed: bool,
    inverse_mass: f32,
    velocity: Vec3,
    restitution: f32,
    correction: Vec3,
    support: Option<Id>,
}

impl Rigid {
    fn inertia(&self, impulse: Vec3) -> Vec3 {
        self.angular.map_or(Vec3::ZERO, |a| {
            self.orientation * ((self.orientation.conjugate() * impulse) / a.inertia)
        })
    }
    fn at(&self, r: Vec3) -> Vec3 {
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
    fn impulse(&mut self, r: Vec3, j: Vec3) {
        self.velocity += j * self.inverse_mass;
        if let Some(a) = &mut self.angular {
            a.momentum += self.parent_rotation.conjugate() * r.cross(j);
            self.spin_changed = true;
        }
    }
}

// Box support on a face uses its centre, preserving zero torque on centred face impacts.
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

fn box_contact(a: Mat4, b: Mat4) -> Option<(Vec3, f32, Vec3)> {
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
    let p = (ca + feature(&ea, best.0) + cb + feature(&eb, -best.0)) * 0.5;
    Some((best.0, best.1, p))
}

fn contact(a: Shape, b: Shape) -> Option<(Vec3, f32, Vec3)> {
    match (a, b) {
        (Shape::Box(a), Shape::Box(b)) => box_contact(a, b),
        (Shape::Box(m), Shape::Capsule { sole, shape }) => {
            let (n, depth) = depenetrate_capsule(shape, sole, m)?;
            let y = m
                .w_axis
                .y
                .clamp(sole.y + shape.radius, sole.y + shape.height - shape.radius);
            Some((
                n,
                depth,
                Vec3::new(sole.x, y, sole.z) - n * (shape.radius - 0.5 * depth),
            ))
        }
        (Shape::Capsule { .. }, Shape::Box(_)) => contact(b, a).map(|(n, d, p)| (-n, d, p)),
        (Shape::Capsule { sole: a, shape: sa }, Shape::Capsule { sole: b, shape: sb }) => {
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
            (depth >= 0.).then(|| (n, depth, pa + n * (sa.radius - 0.5 * depth)))
        }
    }
}

fn resolve_contact(a: &mut Rigid, b: &mut Rigid, n: Vec3, depth: f32, point: Vec3) {
    let total = a.inverse_mass + b.inverse_mass;
    let depth = (depth - (b.correction - a.correction).dot(n)).max(0.);
    a.correction -= n * (depth * a.inverse_mass / total);
    b.correction += n * (depth * b.inverse_mass / total);
    let ra = point - a.position;
    let rb = point - b.position;
    let relative = b.at(rb) - a.at(ra);
    let closing = relative.dot(n);
    if closing >= 0. {
        return;
    }
    let j = -(1. + a.restitution.min(b.restitution)) * closing
        / (a.effective_mass(ra, n) + b.effective_mass(rb, n));
    a.impulse(ra, -n * j);
    b.impulse(rb, n * j);
    let relative = b.at(rb) - a.at(ra);
    if let Some(t) = (relative - n * relative.dot(n)).try_normalize() {
        let friction = crate::config::simulation::movement().linear_support_friction;
        let jt = (relative.dot(t) / (a.effective_mass(ra, t) + b.effective_mass(rb, t)))
            .clamp(-j * friction, j * friction);
        a.impulse(ra, t * jt);
        b.impulse(rb, -t * jt);
    }
    let threshold = crate::config::simulation::movement().walkable_normal_y;
    if a.parent_rotation.mul_vec3(Vec3::Y).dot(-n) >= threshold {
        a.support = Some(b.id)
    }
    if b.parent_rotation.mul_vec3(Vec3::Y).dot(n) >= threshold {
        b.support = Some(a.id)
    }
}

pub(super) fn resolve(
    outcomes: &mut [BodyOutcome],
    cx: &SystemContext<'_>,
    query: &CollisionWorld,
) -> Result<()> {
    if outcomes.len() < 2 {
        return Ok(());
    }
    let mut bodies = Vec::new();
    for (index, o) in outcomes.iter().enumerate() {
        let Some(sim) = o.simulated else { continue };
        let frame = query.parent_world(o.id);
        let (scale, rot, _) = o.local_before.to_scale_rotation_translation();
        let rot = sim.rotation.unwrap_or(rot);
        let world = frame * Mat4::from_scale_rotation_translation(scale, rot, sim.position);
        let position = world.w_axis.truncate();
        let (shape, mask) = if let Some(c) = cx.component::<BoxCollider>(o.id, COLLIDER)? {
            if !c.surface.physical() {
                continue;
            }
            (Shape::Box(c.box_transform(world)), c.layers)
        } else if let Some(c) = cx.component::<Capsule>(o.id, CAPSULE)? {
            // Upright proxies are authored in parent metres independently of mesh scale.
            let shape = *c;
            (
                Shape::Capsule {
                    sole: position - Vec3::Y * (0.5 * shape.height),
                    shape,
                },
                shape.mask,
            )
        } else {
            continue;
        };
        let parent_rotation = frame.to_scale_rotation_translation().1;
        let angular = if o.angular_after.is_some() {
            o.angular_after
        } else {
            cx.component::<AngularBody>(o.id, ANGULAR_BODY)?.map(|a| *a)
        };
        bodies.push(Rigid {
            index,
            id: o.id,
            mask,
            shape,
            bounds: shape.bounds(),
            position,
            frame,
            orientation: parent_rotation * rot,
            parent_rotation,
            angular,
            spin_changed: false,
            inverse_mass: 1. / o.body_after.mass,
            velocity: frame.transform_vector3(o.body_after.momentum / o.body_after.mass),
            restitution: o.body_after.restitution,
            correction: Vec3::ZERO,
            support: None,
        });
    }
    bodies.sort_unstable_by(|a, b| {
        a.bounds
            .lo
            .x
            .total_cmp(&b.bounds.lo.x)
            .then(a.id.cmp(&b.id))
    });
    for i in 0..bodies.len() {
        let (left, right) = bodies.split_at_mut(i + 1);
        let a = &mut left[i];
        for b in right {
            if a.bounds.hi.x < b.bounds.lo.x {
                break;
            }
            if a.mask & b.mask == 0
                || !a.bounds.hi.cmpge(b.bounds.lo).all()
                || !b.bounds.hi.cmpge(a.bounds.lo).all()
            {
                continue;
            }
            if let Some((n, d, p)) = contact(a.shape, b.shape) {
                resolve_contact(a, b, n, d, p)
            }
        }
    }
    for b in bodies {
        if b.correction == Vec3::ZERO
            && !b.spin_changed
            && b.support.is_none()
            && b.velocity
                == b.frame.transform_vector3(
                    outcomes[b.index].body_after.momentum / outcomes[b.index].body_after.mass,
                )
        {
            continue;
        }
        let o = &mut outcomes[b.index];
        let inverse = b.frame.inverse();
        o.body_after.momentum = inverse.transform_vector3(b.velocity) * o.body_after.mass;
        o.simulated.as_mut().unwrap().position += inverse.transform_vector3(b.correction);
        if b.spin_changed {
            o.angular_after = b.angular
        }
        if b.support.is_some() {
            o.support = b.support;
            o.body_after.support = b.support
        }
    }
    Ok(())
}
