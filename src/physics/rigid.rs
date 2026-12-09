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

/// Clip a 3D convex polygon against half-space `dot(plane_normal, p - plane_origin) <= plane_dist`.
fn clip_polygon_against_plane(
    poly: &[Vec3],
    plane_origin: Vec3,
    plane_normal: Vec3,
    plane_dist: f32,
    out: &mut Vec<Vec3>,
) {
    out.clear();
    let n = poly.len();
    if n == 0 {
        return;
    }
    let mut prev = poly[n - 1];
    let mut prev_d = (prev - plane_origin).dot(plane_normal) - plane_dist;
    for &curr in poly {
        let curr_d = (curr - plane_origin).dot(plane_normal) - plane_dist;
        let prev_in = prev_d <= 1e-5;
        let curr_in = curr_d <= 1e-5;
        if prev_in != curr_in {
            let denom = prev_d - curr_d;
            if denom.abs() > 1e-9 {
                let t = (prev_d / denom).clamp(0.0, 1.0);
                out.push(prev.lerp(curr, t));
            }
        }
        if curr_in {
            out.push(curr);
        }
        prev = curr;
        prev_d = curr_d;
    }
}

/// Reduce >4 clipped face vertices to 4 maximally-spread contact points (deepest + max area quad).
fn reduce_manifold_points(pts: &[(Vec3, f32)], normal: Vec3) -> ([ContactPoint; 4], usize) {
    let dummy = ContactPoint {
        normal,
        depth: 0.0,
        point: Vec3::ZERO,
    };
    let mut out = [dummy; 4];
    if pts.len() <= 4 {
        for (slot, &(point, depth)) in out.iter_mut().zip(pts.iter()) {
            *slot = ContactPoint {
                normal,
                depth,
                point,
            };
        }
        return (out, pts.len());
    }
    // 1. Deepest point.
    let i0 = pts
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.1.total_cmp(&b.1))
        .map_or(0, |(i, _)| i);
    // 2. Farthest from i0.
    let i1 = pts
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            a.0.distance_squared(pts[i0].0)
                .total_cmp(&b.0.distance_squared(pts[i0].0))
        })
        .map_or(0, |(i, _)| i);
    // 3. Largest signed triangle area with (i0, i1).
    let edge01 = pts[i1].0 - pts[i0].0;
    let mut i2 = i0;
    let mut best_area2 = -1.0f32;
    let mut best_sign = 1.0f32;
    for (i, &(p, _)) in pts.iter().enumerate() {
        let area = edge01.cross(p - pts[i0].0).dot(normal);
        if area.abs() > best_area2 {
            best_area2 = area.abs();
            best_sign = if area >= 0.0 { 1.0 } else { -1.0 };
            i2 = i;
        }
    }
    // 4. Largest area on opposite side (or farthest from the triangle) to maximize quad footprint.
    let mut i3 = i0;
    let mut best_area3 = -1.0f32;
    let e0 = pts[i1].0 - pts[i0].0;
    let e1 = pts[i2].0 - pts[i1].0;
    let e2 = pts[i0].0 - pts[i2].0;
    for (i, &(p, _)) in pts.iter().enumerate() {
        if i == i0 || i == i1 || i == i2 {
            continue;
        }
        let s0 = -best_sign * e0.cross(p - pts[i0].0).dot(normal);
        let s1 = -best_sign * e1.cross(p - pts[i1].0).dot(normal);
        let s2 = -best_sign * e2.cross(p - pts[i2].0).dot(normal);
        let score = s0.max(s1).max(s2);
        if score > best_area3 {
            best_area3 = score;
            i3 = i;
        }
    }
    let chosen = [i0, i1, i2, i3];
    let mut count = 0usize;
    for idx in chosen {
        if (0..count).any(|k| out[k].point.distance_squared(pts[idx].0) < 1e-6) {
            continue;
        }
        out[count] = ContactPoint {
            normal,
            depth: pts[idx].1,
            point: pts[idx].0,
        };
        count += 1;
    }
    (out, count)
}

/// SAT OBB-OBB narrow-phase returning a Sutherland–Hodgman clipped contact manifold (up to 4
/// points for arbitrary rotated face-face and face-edge contacts).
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
    // Select reference face (highest alignment with separating axis) and most anti-parallel
    // incident face on the other OBB, then clip incident quad via Sutherland–Hodgman.
    let best_face = |e: &[Vec3; 3], dir: Vec3| -> (usize, f32, f32) {
        let mut best_i = 0;
        let mut best_abs = -1.0f32;
        let mut best_dot = 0.0f32;
        for (i, axis) in e.iter().enumerate() {
            let Some(u) = axis.try_normalize() else {
                continue;
            };
            let dot = u.dot(dir);
            if dot.abs() > best_abs {
                best_abs = dot.abs();
                best_dot = dot;
                best_i = i;
            }
        }
        (best_i, best_abs, if best_dot >= 0.0 { 1.0 } else { -1.0 })
    };
    let (ia, dot_a, sign_a) = best_face(&ea, normal);
    let (ib, dot_b, sign_b) = best_face(&eb, -normal);
    if dot_a.max(dot_b) > 0.7 {
        let ref_is_a = dot_a >= dot_b;
        let (ref_c, ref_e, ref_i, ref_sign, inc_c, inc_e, inc_i, inc_sign) = if ref_is_a {
            (ca, &ea, ia, sign_a, cb, &eb, ib, sign_b)
        } else {
            (cb, &eb, ib, sign_b, ca, &ea, ia, sign_a)
        };
        let ref_axis = ref_e[ref_i] * ref_sign;
        let ref_n = ref_axis.normalize_or_zero();
        let ref_u = ref_e[(ref_i + 1) % 3];
        let ref_v = ref_e[(ref_i + 2) % 3];
        let u_len = ref_u.length();
        let v_len = ref_v.length();
        if ref_n.length_squared() > 0.5 && u_len > 1e-6 && v_len > 1e-6 {
            let u_dir = ref_u / u_len;
            let v_dir = ref_v / v_len;
            let ref_center = ref_c + ref_axis;
            let inc_center = inc_c + inc_e[inc_i] * inc_sign;
            let inc_u = inc_e[(inc_i + 1) % 3];
            let inc_v = inc_e[(inc_i + 2) % 3];
            let mut poly = vec![
                inc_center - inc_u - inc_v,
                inc_center + inc_u - inc_v,
                inc_center + inc_u + inc_v,
                inc_center - inc_u + inc_v,
            ];
            let mut scratch = Vec::with_capacity(8);
            for (side_n, limit) in [
                (u_dir, u_len),
                (-u_dir, u_len),
                (v_dir, v_len),
                (-v_dir, v_len),
            ] {
                clip_polygon_against_plane(&poly, ref_center, side_n, limit, &mut scratch);
                std::mem::swap(&mut poly, &mut scratch);
                if poly.is_empty() {
                    break;
                }
            }
            let mut contacts: Vec<(Vec3, f32)> = Vec::with_capacity(poly.len());
            for p in poly {
                let pen = (ref_center - p).dot(ref_n);
                if pen >= -1e-4 {
                    let pt_depth = pen.max(0.0);
                    // Project halfway into the overlap so both bodies share symmetric lever arms.
                    let contact_pt = p + ref_n * (0.5 * pt_depth);
                    if !contacts
                        .iter()
                        .any(|(q, _)| q.distance_squared(contact_pt) < 1e-6)
                    {
                        contacts.push((contact_pt, pt_depth.max(depth.min(1e-4))));
                    }
                }
            }
            if !contacts.is_empty() {
                let (points, count) = reduce_manifold_points(&contacts, normal);
                if count > 0 {
                    return Some(ContactManifold {
                        normal,
                        points,
                        count,
                    });
                }
            }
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
    accumulated_jt: [Vec3; 4],
}

/// Deterministic sweep-and-prune broad-phase + multi-point manifold + iterative sequential-impulse
/// contact solver with accumulated-impulse clamping and sleep suppression.
pub fn solve_rigid_pairs(bodies: &mut [RigidSolverBody], friction: f32, walkable_normal_y: f32) {
    solve_rigid_pairs_inner(bodies, friction, walkable_normal_y, None, 0);
}

/// Chaos-style warm-started rigid pair solver: reuses accumulated normal/tangent impulses from
/// [`crate::physics::solver::soa::WarmContactCache`] across fixed substeps so stacked rigid
/// bodies converge faster and settle cleanly without micro-jitter.
pub fn solve_rigid_pairs_warm(
    bodies: &mut [RigidSolverBody],
    friction: f32,
    walkable_normal_y: f32,
    warm_cache: &mut crate::physics::solver::soa::WarmContactCache,
    tick: u64,
) {
    solve_rigid_pairs_inner(bodies, friction, walkable_normal_y, Some(warm_cache), tick);
}

fn solve_rigid_pairs_inner(
    bodies: &mut [RigidSolverBody],
    friction: f32,
    walkable_normal_y: f32,
    warm_cache: Option<&mut crate::physics::solver::soa::WarmContactCache>,
    tick: u64,
) {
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
                let mut accumulated_jn = [0.0f32; 4];
                let mut accumulated_jt = [Vec3::ZERO; 4];
                if let Some(cache) = warm_cache.as_deref() {
                    let key = crate::physics::solver::soa::WarmContactCache::key(a.id, b.id);
                    if let Some(entry) = cache.pairs.get(&key) {
                        let sign = if a.id < b.id { 1.0 } else { -1.0 };
                        // Match all contact points symmetrically within 4 cm; only warm-start
                        // persistent resting manifolds (not high-speed impact spikes).
                        for idx in 0..manifold.count {
                            let pt = manifold.points[idx].point;
                            let n = manifold.points[idx].normal;
                            let ra = pt - a.position;
                            let rb = pt - b.position;
                            let closing = (b.velocity_at(rb) - a.velocity_at(ra)).dot(n);
                            if closing > 0.05 {
                                continue;
                            }
                            for prev_idx in 0..entry.count {
                                if entry.points[prev_idx].distance_squared(pt) <= 0.04 * 0.04 {
                                    accumulated_jn[idx] = entry.jn[prev_idx] * 0.5;
                                    accumulated_jt[idx] = entry.jt[prev_idx] * (0.5 * sign);
                                    break;
                                }
                            }
                        }
                    }
                }
                constraints.push(PairConstraint {
                    a: i,
                    b: j,
                    manifold,
                    accumulated_jn,
                    accumulated_jt,
                });
            }
        }
    }
    if constraints.is_empty() {
        return;
    }

    // Identify bodies resting on static world floors (not on another dynamic body in this batch)
    // so the Gauss-Seidel loop enforces the static ground unilateral reaction in-place.
    let static_floor: Vec<bool> = bodies
        .iter()
        .map(|b| {
            b.support
                .is_some_and(|sid| !bodies.iter().any(|other| other.id == sid))
        })
        .collect();

    // Sort constraints bottom-up (lowest support first) for Chaos-style shock propagation.
    if warm_cache.is_some() {
        constraints.sort_by(|u, v| {
            let yu = bodies[u.a].position.y.min(bodies[u.b].position.y);
            let yv = bodies[v.a].position.y.min(bodies[v.b].position.y);
            yu.total_cmp(&yv)
        });
    }

    // 1. Positional projection, support classification & warm-start impulse seeding.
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
        let a_pinned = static_floor[c.a] && n.y >= walkable_normal_y;
        let b_pinned = static_floor[c.b] && -n.y >= walkable_normal_y;
        let inv_a = if a_pinned { 0.0 } else { a.inverse_mass };
        let inv_b = if b_pinned { 0.0 } else { b.inverse_mass };
        let total = inv_a + inv_b;
        if total > 0. {
            let depth = (max_depth - (b.correction - a.correction).dot(n)).max(0.);
            a.correction -= n * (depth * inv_a / total);
            b.correction += n * (depth * inv_b / total);
        }
        if a.parent_rotation.mul_vec3(Vec3::Y).dot(-n) >= walkable_normal_y {
            a.support = Some(b.id);
        }
        if b.parent_rotation.mul_vec3(Vec3::Y).dot(n) >= walkable_normal_y {
            b.support = Some(a.id);
        }
        if warm_cache.is_some() {
            for idx in 0..c.manifold.count {
                let cp = c.manifold.points[idx];
                let ra = cp.point - a.position;
                let rb = cp.point - b.position;
                let jn = c.accumulated_jn[idx];
                if jn > 0.0 {
                    if !a_pinned {
                        a.apply_impulse(ra, -cp.normal * jn);
                    }
                    if !b_pinned {
                        b.apply_impulse(rb, cp.normal * jn);
                    }
                }
                let jt = c.accumulated_jt[idx];
                if jt.length_squared() > 0.0 {
                    if !a_pinned {
                        a.apply_impulse(ra, jt);
                    }
                    if !b_pinned {
                        b.apply_impulse(rb, -jt);
                    }
                }
            }
        }
    }

    // 2. Iterative sequential impulse velocity solver across all contact points.
    // Chaos warm-started mode runs 8 Symmetric Gauss-Seidel passes with bottom-up Shock
    // Propagation on the final 2 passes so multi-story resting stacks converge cleanly to sleep
    // without sacrificing dynamic momentum transfer during impacts.
    let is_warm = warm_cache.is_some();
    let iterations = if is_warm { 8 } else { SOLVER_ITERATIONS };
    let num_constraints = constraints.len();
    let mut shock_grounded = static_floor.clone();
    for iter in 0..iterations {
        let shock_pass = is_warm && iter >= 6;
        if shock_pass && iter == 6 {
            for c in &constraints {
                if c.manifold.normal.y >= walkable_normal_y && shock_grounded[c.a] {
                    shock_grounded[c.b] = true;
                } else if -c.manifold.normal.y >= walkable_normal_y && shock_grounded[c.b] {
                    shock_grounded[c.a] = true;
                }
            }
        }
        let rev_constraints = is_warm && !shock_pass && (iter & 1) == 1;
        for step in 0..num_constraints {
            let c_idx = if rev_constraints {
                num_constraints - 1 - step
            } else {
                step
            };
            let c = &mut constraints[c_idx];
            let (left, right) = bodies.split_at_mut(c.b);
            let a = &mut left[c.a];
            let b = &mut right[0];
            let a_pinned = is_warm
                && c.manifold.normal.y >= walkable_normal_y
                && if shock_pass {
                    shock_grounded[c.a]
                } else {
                    static_floor[c.a]
                };
            let b_pinned = is_warm
                && -c.manifold.normal.y >= walkable_normal_y
                && if shock_pass {
                    shock_grounded[c.b]
                } else {
                    static_floor[c.b]
                };
            let e = if iter == 0 {
                a.restitution.min(b.restitution)
            } else {
                0.0
            };
            let count = c.manifold.count;
            let weight = if is_warm {
                (2.0 / (count as f32)).min(1.0)
            } else {
                1.0 / (count as f32)
            };
            for pt_step in 0..count {
                let idx = if rev_constraints {
                    count - 1 - pt_step
                } else {
                    pt_step
                };
                let cp = c.manifold.points[idx];
                let n = cp.normal;
                let ra = cp.point - a.position;
                let rb = cp.point - b.position;
                let relative = b.velocity_at(rb) - a.velocity_at(ra);
                let closing = relative.dot(n);
                let bounce = if -closing > 0.35 { e } else { 0.0 };
                let eff_a = if a_pinned {
                    0.0
                } else {
                    a.effective_mass(ra, n)
                };
                let eff_b = if b_pinned {
                    0.0
                } else {
                    b.effective_mass(rb, n)
                };
                let denom = eff_a + eff_b;
                if denom <= 1e-10 {
                    continue;
                }
                let raw_delta = -(1.0 + bounce) * closing * weight / denom;
                let prev = c.accumulated_jn[idx];
                let next = (prev + raw_delta).max(0.0);
                let jn = next - prev;
                c.accumulated_jn[idx] = next;
                if jn.abs() > 0.0 {
                    if !a_pinned {
                        a.apply_impulse(ra, -n * jn);
                    }
                    if !b_pinned {
                        b.apply_impulse(rb, n * jn);
                    }
                }
                if next > 0.0 {
                    let relative = b.velocity_at(rb) - a.velocity_at(ra);
                    let tangent_vel = relative - n * relative.dot(n);
                    if let Some(t) = tangent_vel.try_normalize() {
                        let t_a = if a_pinned {
                            0.0
                        } else {
                            a.effective_mass(ra, t)
                        };
                        let t_b = if b_pinned {
                            0.0
                        } else {
                            b.effective_mass(rb, t)
                        };
                        let t_denom = t_a + t_b;
                        if t_denom > 1e-10 {
                            let delta_jt = t * (tangent_vel.dot(t) * weight / t_denom);
                            let prev_jt = c.accumulated_jt[idx];
                            // Clamp total accumulated tangential impulse within the Coulomb friction cone.
                            let max_jt = next * friction;
                            let candidate = prev_jt + delta_jt;
                            let next_jt = candidate.clamp_length_max(max_jt);
                            let applied_jt = next_jt - prev_jt;
                            c.accumulated_jt[idx] = next_jt;
                            if applied_jt.length_squared() > 0.0 {
                                if !a_pinned {
                                    a.apply_impulse(ra, applied_jt);
                                }
                                if !b_pinned {
                                    b.apply_impulse(rb, -applied_jt);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Persist accumulated impulses into the warm-start cache for next tick.
    if let Some(cache) = warm_cache {
        for c in &constraints {
            let a = &bodies[c.a];
            let b = &bodies[c.b];
            let key = crate::physics::solver::soa::WarmContactCache::key(a.id, b.id);
            let sign = if a.id < b.id { 1.0 } else { -1.0 };
            let mut points = [Vec3::ZERO; 4];
            let mut jt = [Vec3::ZERO; 4];
            for idx in 0..c.manifold.count {
                points[idx] = c.manifold.points[idx].point;
                jt[idx] = c.accumulated_jt[idx] * sign;
            }
            cache.pairs.insert(
                key,
                crate::physics::solver::soa::WarmContactEntry {
                    points,
                    jn: c.accumulated_jn,
                    jt,
                    count: c.manifold.count,
                    last_tick: tick,
                },
            );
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

        // 45-degree yaw-rotated upper box clips its corners to the lower box footprint.
        let rotated = Mat4::from_rotation_translation(
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_4),
            Vec3::new(0., 0.9, 0.),
        );
        let rm = box_contact_manifold(a, rotated).expect("rotated stacked boxes");
        assert_eq!(rm.count, 4);
        assert!(rm.normal.y > 0.99);
        for cp in rm.slice() {
            assert!(
                cp.point.x.abs() <= 0.501 && cp.point.z.abs() <= 0.501,
                "clipped point {:?} escaped reference face",
                cp.point
            );
        }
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
