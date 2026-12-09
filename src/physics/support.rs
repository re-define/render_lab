//! Finite support queries shared by character dynamics, rigid bodies, and animation contact IK.
use crate::scene::Id;
use glam::{Mat4, Quat, Vec3};

const LOCAL_FACES: [(Vec3, [usize; 2]); 6] = [
    (Vec3::Y, [0, 2]),
    (Vec3::NEG_Y, [0, 2]),
    (Vec3::X, [1, 2]),
    (Vec3::NEG_X, [1, 2]),
    (Vec3::Z, [0, 1]),
    (Vec3::NEG_Z, [0, 1]),
];

#[derive(Clone, Copy, Debug)]
pub struct SupportFace {
    pub id: Id,
    pub world: Mat4,
    inverse: Mat4,
    triangular: bool,
    pub normal: Vec3,
    pub center: Vec3,
    pivot: Vec3,
    /// Linear velocity at the twist pivot in metres per second (top-face center by default).
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub(crate) rotation: Quat,
    pub(crate) local_normal: Vec3,
    tangent_axes: [usize; 2],
    min_normal_y: f32,
}

impl SupportFace {
    /// The local box spans -0.5 to 0.5 on each axis. Selects whichever of the six
    /// local faces points most upward in world space so rotated boxes remain walkable.
    pub fn from_box(id: Id, world: Mat4, min_normal_y: f32) -> Option<Self> {
        if !world.is_finite()
            || world.determinant().abs() <= 1e-12
            || !(0.0..=1.).contains(&min_normal_y)
        {
            return None;
        }
        let inverse = world.inverse();
        let normal_mat = inverse.transpose();
        let mut best: Option<(Vec3, [usize; 2], Vec3)> = None;
        for (local_n, axes) in LOCAL_FACES {
            let mut n = normal_mat.transform_vector3(local_n).normalize_or_zero();
            if n == Vec3::ZERO {
                continue;
            }
            if n.dot(world.transform_vector3(local_n)) < 0. {
                n = -n;
            }
            if best.is_none_or(|(_, _, prev_n)| n.y > prev_n.y + 1e-6) {
                best = Some((local_n, axes, n));
            }
        }
        let (local_normal, tangent_axes, normal) = best?;
        let center = world.transform_point3(0.5 * local_normal);
        Some(Self {
            id,
            min_normal_y,
            world,
            inverse,
            triangular: false,
            normal,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            rotation: world.to_scale_rotation_translation().1.normalize(),
            local_normal,
            tangent_axes,
            center,
            pivot: center,
        })
    }

    pub(crate) fn is_triangular(self) -> bool {
        self.triangular
    }

    pub(crate) fn from_triangle(
        id: Id,
        world: Mat4,
        tri: [Vec3; 3],
        min_normal_y: f32,
    ) -> Option<Self> {
        let [a, b, c] = tri;
        let x = b - a;
        let z = c - a;
        let normal = x.cross(z).try_normalize()?;
        let basis = Mat4::from_cols(x.extend(0.), normal.extend(0.), z.extend(0.), a.extend(1.));
        Some(Self {
            id,
            world,
            inverse: basis.inverse(),
            triangular: true,
            normal,
            center: a,
            pivot: a,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            rotation: world.to_scale_rotation_translation().1.normalize(),
            local_normal: Vec3::Y,
            tangent_axes: [0, 2],
            min_normal_y,
        })
    }

    pub(crate) fn rebase(&mut self, shift: Vec3) {
        self.center -= shift;
        self.pivot -= shift;
        self.world.w_axis -= shift.extend(0.);
        if self.triangular {
            let mut basis = self.inverse.inverse();
            basis.w_axis -= shift.extend(0.);
            self.inverse = basis.inverse();
        } else {
            self.inverse = self.world.inverse();
        }
    }

    /// Override the walkable slope threshold (`normal.y >= min_normal_y`) without rebuilding the face.
    pub fn with_min_normal_y(mut self, min_normal_y: f32) -> Self {
        self.min_normal_y = min_normal_y.clamp(0., 1.);
        self
    }

    /// Transform a world-space box face into an upright rigid actor parent frame
    /// (`frame = T * R_y`, `inverse = frame.inverse()`, `inv_rot = R_y.conjugate()`).
    /// Because `R_y` preserves `+Y`, the most-upward box face is invariant and neither
    /// `Mat4::inverse()` nor `to_scale_rotation_translation()` is needed.
    #[inline]
    pub(crate) fn transform_rigid_upright(
        self,
        frame: Mat4,
        inverse: Mat4,
        inv_rot: Quat,
        min_normal_y: f32,
    ) -> Self {
        let center = inverse.transform_point3(self.center);
        Self {
            id: self.id,
            world: inverse * self.world,
            inverse: self.inverse * frame,
            triangular: self.triangular,
            normal: inv_rot * self.normal,
            center,
            pivot: center,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            rotation: (inv_rot * self.rotation).normalize(),
            local_normal: self.local_normal,
            tangent_axes: self.tangent_axes,
            min_normal_y,
        }
    }

    /// Sample the center and orientation of this same material face on an earlier box transform.
    pub(crate) fn prior_pose_on(self, old_world: Mat4) -> Option<(Vec3, Quat)> {
        if !old_world.is_finite() || old_world.determinant().abs() <= 1e-12 {
            return None;
        }
        Some((
            old_world.transform_point3(0.5 * self.local_normal),
            old_world.to_scale_rotation_translation().1.normalize(),
        ))
    }

    /// Estimate the rigid twist from two simulation samples.
    pub(crate) fn set_previous(&mut self, center: Vec3, rotation: Quat, dt: f32) {
        self.pivot = self.center;
        self.velocity = (self.center - center) / dt;
        self.angular_velocity = Vec3::ZERO;
        if rotation != self.rotation {
            let delta = self.rotation * rotation.conjugate();
            let shortest = if delta.w < 0. { -delta } else { delta };
            self.angular_velocity = shortest.to_scaled_axis() / dt;
        }
    }

    /// Signed parent-Y angular drive about the owning entity origin (radians per second).
    /// Retain the sign and speed when sampling aliased poses, including on the first tick.
    pub(crate) fn set_driven_rotation(
        &mut self,
        radians_per_second: f32,
        pivot: Vec3,
        linear: Vec3,
    ) {
        self.angular_velocity = Vec3::Y * radians_per_second;
        self.pivot = pivot;
        self.velocity = linear;
    }

    /// Velocity of a material point expressed in the current world frame.
    pub fn velocity_at(self, point: Vec3) -> Vec3 {
        self.velocity + self.angular_velocity.cross(point - self.pivot)
    }

    /// Carry a point from the start pose of this rigid support to the end pose.
    pub fn carry(self, point: Vec3, dt: f32) -> Vec3 {
        let translation = self.velocity * dt;
        if self.angular_velocity == Vec3::ZERO {
            return point + translation;
        }
        let previous_pivot = self.pivot - translation;
        self.pivot + Quat::from_scaled_axis(self.angular_velocity * dt) * (point - previous_pivot)
    }

    /// Project a horizontal velocity `(vx, 0, vz)` onto this support's tangent plane
    /// while preserving its horizontal `(x, z)` components.
    pub fn project_horizontal_velocity(self, horizontal: Vec3) -> Vec3 {
        if self.normal.y <= 1e-4 {
            return horizontal;
        }
        let vy = -(horizontal.x * self.normal.x + horizontal.z * self.normal.z) / self.normal.y;
        Vec3::new(horizontal.x, vy, horizontal.z)
    }

    fn clearance(self, p: Vec3) -> f32 {
        (p - self.center).dot(self.normal)
    }

    pub fn below(self, p: Vec3) -> Option<Vec3> {
        if self.normal.y <= 0. || self.normal.y < self.min_normal_y {
            return None;
        }
        let at = p - Vec3::Y * self.clearance(p) / self.normal.y;
        let q = self.inverse.transform_point3(at).to_array();
        let [u, v] = self.tangent_axes;
        if self.triangular {
            return (q[u] >= -1e-5 && q[v] >= -1e-5 && q[u] + q[v] <= 1.00001).then_some(at);
        }
        (q[u].abs() <= 0.50001 && q[v].abs() <= 0.50001).then_some(at)
    }

    /// Predict a landing on a finite support assuming its current linear and angular velocities persist.
    /// Rotating faces refine the first descending crossing in a bounded look-ahead window.
    pub fn landing_time(self, at: Vec3, velocity: Vec3, gravity: f32) -> Option<f32> {
        if self.normal.y <= 0. || self.normal.y < self.min_normal_y {
            return None;
        }
        if self.angular_velocity.length_squared() > 1e-8 {
            let horizon = 3.;
            let slices = (self.angular_velocity.length() * horizon * 12.)
                .ceil()
                .clamp(48., 192.) as usize;
            let relative_at = |time: f32| {
                let turn = Quat::from_scaled_axis(-self.angular_velocity * time);
                let ballistic = at + (velocity - self.velocity) * time
                    - Vec3::Y * (0.5 * gravity * time * time);
                self.pivot + turn * (ballistic - self.pivot)
            };
            let mut start = 0.;
            let mut above = self.clearance(at);
            for i in 1..=slices {
                let end = horizon * i as f32 / slices as f32;
                let clearance = self.clearance(relative_at(end));
                if above >= 0. && clearance < 0. {
                    let (mut a, mut b) = (start, end);
                    for _ in 0..12 {
                        let mid = 0.5 * (a + b);
                        if self.clearance(relative_at(mid)) > 0. {
                            a = mid;
                        } else {
                            b = mid;
                        }
                    }
                    let hit = (a + b) * 0.5;
                    let normal = Quat::from_scaled_axis(self.angular_velocity * hit) * self.normal;
                    if normal.y >= self.min_normal_y && self.below(relative_at(hit)).is_some() {
                        return Some(hit);
                    }
                }
                start = end;
                above = clearance;
            }
            return None;
        }
        let relative = velocity - self.velocity;
        let gn = gravity * self.normal.y;
        let vn = relative.dot(self.normal);
        let disc = vn * vn + 2. * gn * self.clearance(at);
        if disc < 0. {
            return None;
        }
        let time = (vn + disc.sqrt()) / gn;
        if !time.is_finite() || time <= 0. {
            return None;
        }
        let point = at + relative * time - 0.5 * Vec3::Y * gravity * time * time;
        self.below(point).map(|_| time)
    }

    // Intersect the swept sole point against the finite top face in the translating support frame.
    pub fn sweep(self, start: Vec3, end: Vec3, support_delta: Vec3) -> Option<(f32, Vec3)> {
        let old = start + support_delta;
        let (a, b) = (self.clearance(old), self.clearance(end));
        if a < -1e-4 || b > 0. || a - b < 1e-7 {
            return None;
        }
        let t = (a / (a - b)).clamp(0., 1.);
        self.below(old.lerp(end, t)).map(|p| (t, p))
    }

    pub fn highest_below(p: Vec3, surfaces: &[Self], max_y: f32) -> Option<(Self, Vec3)> {
        surfaces
            .iter()
            .filter_map(|&s| s.below(p).filter(|v| v.y <= max_y).map(|v| (s, v)))
            .max_by(|a, b| a.1.y.total_cmp(&b.1.y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn driven_rotation_keeps_signed_velocity_across_whole_turns_about_the_box_origin() {
        let origin = Vec3::new(3., 2., -4.);
        let transform = Mat4::from_scale_rotation_translation(
            Vec3::splat(2.),
            Quat::from_rotation_x(0.4),
            origin,
        );
        let mut deck = SupportFace::from_box(1, transform, 0.6).unwrap();
        let dt = 1.;
        let omega = -2.5 * std::f32::consts::TAU;
        deck.set_driven_rotation(omega, deck.world.w_axis.truncate(), Vec3::ZERO);
        let point = origin + Vec3::X;
        assert!(deck.velocity_at(point).abs_diff_eq(-omega * Vec3::Z, 1e-5));
        assert!(deck.carry(point, dt).abs_diff_eq(origin - Vec3::X, 2e-5));
        assert_eq!(deck.velocity_at(origin), Vec3::ZERO);
        let pivot = origin - Vec3::X * 1.5;
        deck.set_driven_rotation(2., pivot, Vec3::X);
        assert!(
            deck.velocity_at(origin)
                .abs_diff_eq(Vec3::X - 3. * Vec3::Z, 1e-6)
        );
    }

    #[test]
    fn anticipated_landing_uses_actual_height_footprint_and_relative_motion() {
        let deck = SupportFace::from_box(
            1,
            Mat4::from_scale_rotation_translation(
                Vec3::new(2., 1., 2.),
                Quat::IDENTITY,
                Vec3::new(0., -0.5, 0.),
            ),
            0.65,
        )
        .unwrap();
        let at = Vec3::Y;
        let t = deck.landing_time(at, Vec3::ZERO, 10.).unwrap();
        assert!((t - (0.2f32).sqrt()).abs() < 1e-6);
        assert!(deck.landing_time(at, Vec3::X * 10., 10.).is_none());
        let moving = SupportFace {
            velocity: Vec3::X * 10. + Vec3::Y,
            ..deck
        };
        let landing = moving.landing_time(at, Vec3::X * 10., 10.).unwrap();
        assert!(landing < t && (1. - 5. * landing * landing - landing).abs() < 1e-5);
    }

    #[test]
    fn rotated_and_flipped_boxes_expose_their_upward_face_and_footprint() {
        // Rotate 90 deg around Z so local -X becomes world +Y, with world extents X=4, Y=0.4, Z=2.
        let rotated_z = Mat4::from_scale_rotation_translation(
            Vec3::new(0.4, 4.0, 2.0),
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            Vec3::new(0., 0.8, 0.),
        );
        let face = SupportFace::from_box(7, rotated_z, 0.65).unwrap();
        assert!(face.normal.abs_diff_eq(Vec3::Y, 1e-5));
        assert!((face.center.y - 1.0).abs() < 1e-5);
        assert!(face.below(Vec3::new(1.9, 2.0, 0.9)).is_some());
        assert!(face.below(Vec3::new(2.1, 2.0, 0.0)).is_none());
        assert!(face.below(Vec3::new(0.0, 2.0, 1.1)).is_none());

        // Flip 180 deg upside down so local -Y becomes world +Y.
        let upside_down = Mat4::from_scale_rotation_translation(
            Vec3::new(3.0, 0.6, 3.0),
            Quat::from_rotation_x(std::f32::consts::PI),
            Vec3::new(0., -0.3, 0.),
        );
        let flipped = SupportFace::from_box(8, upside_down, 0.65).unwrap();
        assert!(flipped.normal.abs_diff_eq(Vec3::Y, 1e-5));
        assert!(flipped.below(Vec3::new(1.4, 1.0, -1.4)).unwrap().y.abs() < 1e-5);
    }
}
