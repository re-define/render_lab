//! Continuous upright capsule against an affine box, including rounded edge/corner contacts
//! and initial overlap depenetration.
//! Separation is the segment-to-convex-hull distance minus the radius.
use super::Capsule;
use glam::{Mat4, Vec3};

pub(super) fn closest_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0. && d2 <= 0. {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0. && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0. && d1 >= 0. && d3 <= 0. {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0. && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0. && d2 >= 0. && d6 <= 0. {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0. && d4 >= d3 && d5 >= d6 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let inv = 1. / (va + vb + vc);
    a + ab * (vb * inv) + ac * (vc * inv)
}

fn closest_edge(p: Vec3, q: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let (l, r) = closest_edge_points(p, q, a, b);
    l - r
}

pub(super) fn closest_edge_points(p: Vec3, q: Vec3, a: Vec3, b: Vec3) -> (Vec3, Vec3) {
    let (u, v, r) = (q - p, b - a, p - a);
    let uu = u.length_squared();
    let vv = v.length_squared();
    let uv = u.dot(v);
    if uu < 1e-14 {
        return (p, a + v * (v.dot(p - a) / vv).clamp(0., 1.));
    }
    let denom = uu * vv - uv * uv;
    let mut s = if denom > 1e-12 * uu * vv {
        ((uv * v.dot(r) - vv * u.dot(r)) / denom).clamp(0., 1.)
    } else {
        0.
    };
    let t = (uv * s + v.dot(r)) / vv;
    if t < 0. {
        s = (-u.dot(r) / uu).clamp(0., 1.)
    }
    if t > 1. {
        s = ((uv - u.dot(r)) / uu).clamp(0., 1.)
    }
    (p + u * s, a + v * t.clamp(0., 1.))
}

fn separation(p: Vec3, q: Vec3, corners: &[Vec3; 8]) -> Vec3 {
    let mut best = Vec3::splat(f32::INFINITY);
    let mut take = |v: Vec3| {
        if v.length_squared() < best.length_squared() {
            best = v
        }
    };
    for [i, j, k, l] in [
        [0, 1, 3, 2],
        [4, 6, 7, 5],
        [0, 4, 5, 1],
        [2, 3, 7, 6],
        [0, 2, 6, 4],
        [1, 5, 7, 3],
    ] {
        let [a, b, c, d] = [i, j, k, l].map(|n| corners[n]);
        for (a, b, c) in [(a, b, c), (a, c, d)] {
            take(p - closest_triangle(p, a, b, c));
            take(q - closest_triangle(q, a, b, c));
            let n = (b - a).cross(c - a);
            let denom = n.dot(q - p);
            if denom.abs() > 1e-12 {
                let t = n.dot(a - p) / denom;
                if (0.0..=1.).contains(&t) {
                    let at = p + (q - p) * t;
                    take(at - closest_triangle(at, a, b, c));
                }
            }
        }
    }
    // 12 unique box edges (avoids testing each shared edge twice across adjacent faces).
    for (i, j) in [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ] {
        take(closest_edge(p, q, corners[i], corners[j]));
    }
    best
}

/// The signed vector from the closest point on an axis-aligned box to a vertical segment.
fn axis_separation(p: Vec3, q: Vec3, lo: Vec3, hi: Vec3) -> Vec3 {
    let mut gap = p - p.clamp(lo, hi);
    gap.y = (p.y - hi.y).max(0.) + (q.y - lo.y).min(0.);
    gap
}

/// Fast geometric classification of a box transform for upright-capsule distance queries.
enum BoxShape {
    AxisAligned {
        lo: Vec3,
        hi: Vec3,
    },
    /// Yaw-rotated box whose local Y axis is vertical: an upright capsule is rotationally
    /// symmetric around Y, so projecting `(p, q)` onto `(ux, uz)` reduces exact separation to
    /// 2D+Y clamping (~12 float ops instead of 12 triangles + 12 edges).
    UprightObb {
        center: Vec3,
        ux: Vec3,
        uz: Vec3,
        half: Vec3,
    },
    General([Vec3; 8]),
}

#[inline]
fn classify_box(box_world: Mat4) -> BoxShape {
    let [x, y, z, _] = box_world.to_cols_array_2d();
    let center = box_world.w_axis.truncate();
    if x[1] == 0. && x[2] == 0. && y[0] == 0. && y[2] == 0. && z[0] == 0. && z[1] == 0. {
        let half = Vec3::new(x[0], y[1], z[2]).abs() * 0.5;
        return BoxShape::AxisAligned {
            lo: center - half,
            hi: center + half,
        };
    }
    if x[1].abs() < 1e-5 && z[1].abs() < 1e-5 && y[0].abs() < 1e-5 && y[2].abs() < 1e-5 {
        let lx2 = x[0] * x[0] + x[2] * x[2];
        let lz2 = z[0] * z[0] + z[2] * z[2];
        let dot = x[0] * z[0] + x[2] * z[2];
        if lx2 > 1e-12 && lz2 > 1e-12 && dot * dot < 1e-8 * lx2 * lz2 {
            let lx = lx2.sqrt();
            let lz = lz2.sqrt();
            return BoxShape::UprightObb {
                center,
                ux: Vec3::new(x[0] / lx, 0., x[2] / lx),
                uz: Vec3::new(z[0] / lz, 0., z[2] / lz),
                half: Vec3::new(lx * 0.5, y[1].abs() * 0.5, lz * 0.5),
            };
        }
    }
    BoxShape::General(std::array::from_fn(|i| {
        box_world.transform_point3(Vec3::new(
            (i & 1) as f32 - 0.5,
            ((i >> 1) & 1) as f32 - 0.5,
            ((i >> 2) & 1) as f32 - 0.5,
        ))
    }))
}

#[inline]
fn shape_separation(p: Vec3, q: Vec3, shape: &BoxShape) -> Vec3 {
    match shape {
        BoxShape::AxisAligned { lo, hi } => axis_separation(p, q, *lo, *hi),
        BoxShape::UprightObb {
            center,
            ux,
            uz,
            half,
        } => {
            let d = p - *center;
            let lx = d.x * ux.x + d.z * ux.z;
            let lz = d.x * uz.x + d.z * uz.z;
            let gx = lx - lx.clamp(-half.x, half.x);
            let gz = lz - lz.clamp(-half.z, half.z);
            let gy = (p.y - (center.y + half.y)).max(0.) + (q.y - (center.y - half.y)).min(0.);
            Vec3::new(gx * ux.x + gz * uz.x, gy, gx * ux.z + gz * uz.z)
        }
        BoxShape::General(corners) => separation(p, q, corners),
    }
}

/// Compute minimum translational pushout `(outward_normal, depth)` when an upright capsule
/// at `at` overlaps `box_world`. Works both for shallow shell overlaps and deep segment overlaps.
pub(crate) fn depenetrate_capsule(
    shape: Capsule,
    at: Vec3,
    box_world: Mat4,
) -> Option<(Vec3, f32)> {
    let center = box_world.w_axis.truncate();
    let extent = (box_world.x_axis.truncate().abs()
        + box_world.y_axis.truncate().abs()
        + box_world.z_axis.truncate().abs())
        * 0.5;
    let cap_lo = Vec3::new(at.x - shape.radius, at.y, at.z - shape.radius);
    let cap_hi = Vec3::new(
        at.x + shape.radius,
        at.y + shape.height,
        at.z + shape.radius,
    );
    let tol = Vec3::splat(1e-4);
    if (cap_hi + tol).cmplt(center - extent).any() || (cap_lo - tol).cmpgt(center + extent).any() {
        return None;
    }
    if !box_world.is_finite() || box_world.determinant().abs() <= 1e-12 {
        return None;
    }
    let p = at + Vec3::Y * shape.radius;
    let q = at + Vec3::Y * (shape.height - shape.radius);
    let classified = classify_box(box_world);
    let delta = shape_separation(p, q, &classified);
    let distance = delta.length();
    if distance >= shape.radius - 1e-5 {
        return None;
    }
    if distance > 1e-6 {
        return Some((delta / distance, shape.radius - distance));
    }
    // Deep overlap: the capsule's central segment intersects the box hull.
    // Evaluate all 6 face half-spaces to find the minimum separating pushout.
    let normal_mat = box_world.inverse().transpose();
    let mut best: Option<(Vec3, f32)> = None;
    for local_n in [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::Y,
        Vec3::NEG_Y,
    ] {
        let mut n = normal_mat.transform_vector3(local_n).normalize_or_zero();
        if n == Vec3::ZERO {
            continue;
        }
        if n.dot(box_world.transform_vector3(local_n)) < 0. {
            n = -n;
        }
        let face_center = box_world.transform_point3(0.5 * local_n);
        let deepest = (p - face_center).dot(n).min((q - face_center).dot(n));
        let depth = shape.radius - deepest;
        if depth <= 0. {
            return None;
        }
        if best.is_none_or(|(_, prev_d)| depth < prev_d) {
            best = Some((n, depth));
        }
    }
    best
}

/// Cast the capsule sole from start to end. The box can translate over the substep.
/// The returned normal points out of the box in the caller's coordinate system.
pub(crate) fn sweep_capsule(
    shape: Capsule,
    start: Vec3,
    end: Vec3,
    box_end: Mat4,
    box_delta: Vec3,
) -> Option<(f32, Vec3)> {
    let s0 = start + box_delta;
    let center = box_end.w_axis.truncate();
    let extent = (box_end.x_axis.truncate().abs()
        + box_end.y_axis.truncate().abs()
        + box_end.z_axis.truncate().abs())
        * 0.5;
    let cap_lo = s0.min(end) - Vec3::new(shape.radius, 0., shape.radius);
    let cap_hi = s0.max(end) + Vec3::new(shape.radius, shape.height, shape.radius);
    let tol = Vec3::splat(1e-4);
    if (cap_hi + tol).cmplt(center - extent).any() || (cap_lo - tol).cmpgt(center + extent).any() {
        return None;
    }
    let motion = end - s0;
    if motion.length_squared() < 1e-16 {
        return depenetrate_capsule(shape, s0, box_end).map(|(n, _)| (0., n));
    }
    let classified = classify_box(box_end);
    let mut time = 0.;
    for _ in 0..24 {
        let at = s0 + time * motion;
        let p = at + Vec3::Y * shape.radius;
        let q = at + Vec3::Y * (shape.height - shape.radius);
        let delta = shape_separation(p, q, &classified);
        let distance = delta.length();
        let normal = if distance > 1e-7 {
            delta / distance
        } else if time == 0.
            && let Some((push_n, _)) = depenetrate_capsule(shape, at, box_end)
        {
            push_n
        } else {
            -motion.normalize()
        };
        let closing = -normal.dot(motion);
        let gap = distance - shape.radius;
        if time == 0. && gap < -1e-4 && closing >= -1e-5 {
            return Some((0., normal));
        }
        if closing <= 1e-7 {
            return None;
        }
        if gap <= 1e-5 {
            return Some((time, normal));
        }
        time += gap / closing;
        if time > 1. {
            return None;
        }
    }
    None
}

/// Endpoint AABBs suffice for translations. A rotating offset box sweeps around its entity
/// pivot, so include a pivot-centred bounding sphere along its complete path.
pub(super) fn swept_bounds(a: Mat4, b: Mat4, pivot: Vec3) -> super::collision::Bounds {
    use super::collision::Bounds;
    let ends = Bounds::for_box(a).union(Bounds::for_box(b));
    if a.x_axis == b.x_axis && a.y_axis == b.y_axis && a.z_axis == b.z_axis {
        return ends;
    }
    let radius = |m: Mat4| {
        (0..8)
            .map(|i| {
                let p =
                    Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32) - 0.5;
                m.transform_vector3(p - pivot).length()
            })
            .fold(0., f32::max)
    };
    let r = Vec3::splat(radius(a).max(radius(b)));
    let pa = a.transform_point3(pivot);
    let pb = b.transform_point3(pivot);
    ends.union(Bounds {
        lo: pa.min(pb) - r,
        hi: pa.max(pb) + r,
    })
}

/// Conservative advancement for TRS boxes. Time is normalised to the full fixed step;
/// the last vector is surface velocity multiplied by the full step duration.
pub(super) fn sweep_moving(
    shape: Capsule,
    start: Vec3,
    end: Vec3,
    old: Mat4,
    new: Mat4,
    pivot: Vec3,
    elapsed: f32,
) -> Option<(f32, Vec3, Vec3)> {
    let delta = (new.w_axis - old.w_axis).truncate();
    if old.x_axis == new.x_axis && old.y_axis == new.y_axis && old.z_axis == new.z_axis {
        return sweep_capsule(shape, start, end, new, delta * (1. - elapsed))
            .map(|(t, n)| (t, n, delta));
    }
    let (sa, qa, _) = old.to_scale_rotation_translation();
    let (sb, qb, _) = new.to_scale_rotation_translation();
    let a = old.transform_point3(pivot);
    let b = new.transform_point3(pivot);
    let radius = (sa.abs().max(sb.abs()) * (pivot.abs() + 0.5)).length();
    let speed = (end - start).length()
        + (1. - elapsed)
            * ((b - a).length()
                + qa.angle_between(qb).abs() * radius
                + ((sb - sa) * (pivot.abs() + 0.5)).length());
    let pose = |t: f32| {
        let mut m =
            Mat4::from_scale_rotation_translation(sa.lerp(sb, t), qa.slerp(qb, t), Vec3::ZERO);
        m.w_axis = (a.lerp(b, t) - m.transform_vector3(pivot)).extend(1.);
        m
    };
    let mut t = 0.;
    for _ in 0..crate::config::simulation::physics().rotating_sweep_iterations {
        let time = elapsed + (1. - elapsed) * t;
        let m = pose(time);
        let at = start.lerp(end, t);
        let p = at + Vec3::Y * shape.radius;
        let q = at + Vec3::Y * (shape.height - shape.radius);
        let classified = classify_box(m);
        let gap = shape_separation(p, q, &classified);
        let distance = gap.length() - shape.radius;
        if distance <= 1e-5 {
            let normal = gap
                .try_normalize()
                .or_else(|| depenetrate_capsule(shape, at, m).map(|(n, _)| n))?;
            let axis_at = p.with_y(m.w_axis.y.clamp(p.y, q.y));
            let witness = m
                .inverse()
                .transform_point3(axis_at - normal * shape.radius);
            let l = (time - 0.0005).max(0.);
            let h = (time + 0.0005).min(1.);
            let surface =
                (pose(h).transform_point3(witness) - pose(l).transform_point3(witness)) / (h - l);
            return ((end - start - surface * (1. - elapsed)).dot(normal) < 0. || distance < -1e-4)
                .then_some((t, normal, surface));
        }
        if speed <= 1e-9 {
            return None;
        }
        t += distance / speed;
        if t > 1. {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn rotating_offset_door_hits_mid_arc_with_clear_endpoints() {
        let pivot = Vec3::new(-0.5, 0., 0.);
        let m = |angle| {
            let q = Quat::from_rotation_y(angle);
            Mat4::from_scale_rotation_translation(
                Vec3::new(4., 2., 0.08),
                q,
                q * (2. * Vec3::X) + Vec3::Y,
            )
        };
        let start = m(0.);
        let end = m(std::f32::consts::FRAC_PI_2);
        let point = Vec3::new(2., 0., -2.);
        let capsule = Capsule {
            radius: 0.2,
            height: 1.5,
            ..Default::default()
        };
        assert!(
            depenetrate_capsule(capsule, point, start).is_none()
                && depenetrate_capsule(capsule, point, end).is_none()
        );
        let (t, n, surface) = sweep_moving(capsule, point, point, start, end, pivot, 0.).unwrap();
        assert!((0.35..0.5).contains(&t) && n.is_normalized() && surface.dot(n) > 0.);
        let bounds = swept_bounds(start, end, pivot);
        assert!(bounds.hi.cmpge(point).all() && bounds.lo.cmple(point).all());
    }

    #[test]
    fn swept_capsule_hits_affine_wall_and_ceiling_and_clears_rounded_corner() {
        let c = Capsule {
            radius: 0.2,
            height: 1.6,
            ..Default::default()
        };
        let wall = Mat4::from_scale_rotation_translation(
            Vec3::new(0.1, 4., 4.),
            Quat::IDENTITY,
            Vec3::new(2., 1., 0.),
        );
        let hit = sweep_capsule(c, Vec3::ZERO, Vec3::X * 100., wall, Vec3::ZERO).unwrap();
        assert!((hit.0 - 0.0175).abs() < 1e-5 && hit.1.dot(-Vec3::X) > 0.999);
        let rotation = Quat::from_rotation_y(0.73);
        let toward = rotation * Vec3::X;
        let tilted = Mat4::from_scale_rotation_translation(
            Vec3::new(0.1, 4., 4.),
            rotation,
            toward * 2. + Vec3::Y,
        );
        let hit = sweep_capsule(c, Vec3::ZERO, toward * 100., tilted, Vec3::ZERO).unwrap();
        assert!((hit.0 - 0.0175).abs() < 1e-5 && hit.1.dot(-toward) > 0.999);
        let roof = Mat4::from_scale_rotation_translation(
            Vec3::new(4., 0.2, 4.),
            Quat::IDENTITY,
            Vec3::Y * 2.,
        );
        let hit = sweep_capsule(c, Vec3::ZERO, Vec3::Y, roof, Vec3::ZERO).unwrap();
        assert!((hit.0 - 0.3).abs() < 1e-5 && hit.1.y < -0.999);
        let at = Vec3::new(0.66, 2., 0.66);
        assert!(sweep_capsule(c, at, at - Vec3::Y * 4., Mat4::IDENTITY, Vec3::ZERO).is_none());
        let hit = sweep_capsule(
            c,
            Vec3::ZERO,
            Vec3::ZERO,
            wall * Mat4::from_translation(Vec3::X * (-20.)),
            Vec3::X * (-2.),
        )
        .unwrap();
        assert!(hit.1.x < -0.999);
    }

    #[test]
    fn depenetrate_capsule_recovers_shallow_and_deep_wall_overlaps() {
        let c = Capsule {
            radius: 0.2,
            height: 1.6,
            ..Default::default()
        };
        let wall = Mat4::from_scale_rotation_translation(
            Vec3::new(0.4, 4., 4.),
            Quat::IDENTITY,
            Vec3::new(1., 1., 0.),
        );
        // Wall spans x in [0.8, 1.2]. Capsule at x = 0.65 overlaps by 0.05m.
        let (n, depth) = depenetrate_capsule(c, Vec3::new(0.65, 0., 0.), wall).unwrap();
        assert!(n.abs_diff_eq(Vec3::NEG_X, 1e-5) && (depth - 0.05).abs() < 1e-5);
        // Parallel slide along Z while initially overlapping still reports hit at t=0.
        let hit = sweep_capsule(
            c,
            Vec3::new(0.65, 0., 0.),
            Vec3::new(0.65, 0., 1.),
            wall,
            Vec3::ZERO,
        )
        .unwrap();
        assert_eq!(hit.0, 0.);
        assert!(hit.1.abs_diff_eq(Vec3::NEG_X, 1e-5));

        // Deep overlap: capsule segment at x = 0.85 is inside the wall [0.8, 1.2].
        let (deep_n, deep_d) = depenetrate_capsule(c, Vec3::new(0.85, 0., 0.), wall).unwrap();
        assert!(deep_n.abs_diff_eq(Vec3::NEG_X, 1e-5) && (deep_d - 0.25).abs() < 1e-5);
    }
}
