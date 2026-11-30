use crate::render::Camera;
use glam::Vec3;

pub const DURATION: f32 = 180.;
// Time in seconds, then eye position in metres. Extra keys bound the turning arcs to the street.
const PATH: &[(f32, [f32; 3])] = &[
    (0., [95., 172., 325.]),
    (18., [44., 130., 267.]),
    (34., [9., 70., 212.]),
    (48., [5.6, 19., 166.]),
    (58., [4.1, 2.05, 140.]),
    (78., [4.1, 2.05, 66.]),
    (81., [6.6, 2.05, 55.5]),
    (84., [17., 2.05, 52.2]),
    (103., [76., 2.05, 52.2]),
    (106., [88., 2.05, 51.]),
    (109., [91.6, 2.05, 47.]),
    (132., [91.6, 2.05, -36.]),
    (136., [91.6, 2.05, -48.]),
    (139., [87., 2.05, -52.4]),
    (142., [78., 2.05, -52.4]),
    (168., [-9., 2.05, -52.4]),
    (180., [-44., 3.9, -52.4]),
];
fn position(seconds: f32) -> Vec3 {
    let i = PATH
        .partition_point(|(t, _)| *t <= seconds)
        .saturating_sub(1)
        .min(PATH.len() - 2);
    let at = |i: usize| Vec3::from_array(PATH[i].1);
    let tangent = |i: usize| {
        let a = i.saturating_sub(1);
        let b = (i + 1).min(PATH.len() - 1);
        let mut v = (at(b) - at(a)) / (PATH[b].0 - PATH[a].0);
        if i > 0 && i + 1 < PATH.len() {
            // Leave level segments level, including the end of the aerial descent.
            for axis in 0..3 {
                if (at(i)[axis] - at(a)[axis]) * (at(b)[axis] - at(i)[axis]) <= 0. {
                    v[axis] = 0.;
                }
            }
        }
        v
    };
    let dt = PATH[i + 1].0 - PATH[i].0;
    let t = ((seconds - PATH[i].0) / dt).clamp(0., 1.);
    let t2 = t * t;
    at(i) * (2. * t2 * t - 3. * t2 + 1.)
        + at(i + 1) * (-2. * t2 * t + 3. * t2)
        + dt * (tangent(i) * (t2 * t - 2. * t2 + t) + tangent(i + 1) * (t2 * t - t2))
}
pub fn camera(progress: f32) -> Camera {
    let s = progress.clamp(0., 1.) * DURATION;
    let eye = position(s);
    let tangent = position((s + 1.4).min(DURATION)) - position((s - 0.5).max(0.));
    let front = Vec3::new(tangent.x, 0., tangent.z).normalize();
    let mut near =
        (front + Vec3::new(0., -0.019, 0.) + front.cross(Vec3::Y) * (0.12 * (s * 0.115).sin()))
            .normalize();
    // Hold a passing sidewalk, the shopfront and the market pavilion in frame during the walk.
    for (enter, leave, target) in [
        (59., 66., Vec3::new(9.35, 1.45, 117.)),
        (92., 103., Vec3::new(70., 1.55, 58.)),
        (162., 186., Vec3::new(-24., 2.45, -72.)),
    ] {
        let ramp = |t: f32| {
            let t = t.clamp(0., 1.);
            t * t * (3. - 2. * t)
        };
        let focus = 0.88 * ramp((s - enter) / 3.5) * ramp((leave - s) / 3.5);
        near = near.lerp((target - eye).normalize(), focus).normalize();
    }
    let aerial = (Vec3::new(-53., 20., -52.) - eye).normalize();
    let w = ((eye.y - 2.1) / 65.).clamp(0., 1.);
    let ahead = near.lerp(aerial, w * w * (3. - 2. * w)).normalize();
    Camera {
        target: eye + ahead * 24.,
        distance: 24.,
        yaw: (-ahead.x).atan2(-ahead.z),
        pitch: (-ahead.y).asin(),
        near_floor: 0.4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn facade_relief_survives_depth_quantization_and_close_inspection() {
        let cam = camera(0.2);
        let project = |c: Camera, z: f32| {
            let m = crate::render::perspective_reverse_rh(
                50f32.to_radians(),
                1.,
                c.near_plane(),
                c.distance * 1000.,
            );
            let clip = m * Vec3::new(0., 0., -z).extend(1.);
            clip.z / clip.w
        };
        // Under Reverse-Z, a 15 cm decoration on a block 400 metres away spans > 2,000 D32 ULPs!
        assert!(
            project(cam, 400.)
                .to_bits()
                .abs_diff(project(cam, 399.85).to_bits())
                >= 2_000
        );
        let close = Camera {
            distance: 0.1,
            ..cam
        };
        assert!(close.near_plane() < close.distance);
    }
    #[test]
    fn route_remains_continuous_and_inside_street_corridors() {
        let mut last = camera(0.);
        assert!(last.eye().y > 160.);
        for i in 1..=4320 {
            let cam = camera(i as f32 / 4320.);
            let e = cam.eye();
            assert!(e.is_finite() && e.distance(last.eye()) < 0.5);
            assert!(
                (cam.target - e)
                    .normalize()
                    .dot((last.target - last.eye()).normalize())
                    > 0.995
            );
            if e.y < 40. {
                let street = |v: f32| (v - (v / 48.).round() * 48.).abs();
                assert!(street(e.x).min(street(e.z)) < 11.2 && e.y >= 2.0);
            }
            last = cam;
        }
    }
}
