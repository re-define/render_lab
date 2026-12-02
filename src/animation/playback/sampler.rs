use super::*;
use glam::{Quat, Vec3};

pub(super) fn validate(track: &Track) -> Result<()> {
    ensure!(
        !track.times.is_empty()
            && track.times.iter().all(|t| t.is_finite() && *t >= 0.)
            && track.times.windows(2).all(|t| t[0] < t[1]),
        "invalid animation key times for {}",
        track.target
    );
    let cubic = matches!(track.interpolation, Interpolation::CubicSpline);
    let stride = if cubic { 3 } else { 1 };
    let count = track.times.len() * stride;
    let valid = match &track.values {
        TrackValues::Translation(v) | TrackValues::Scale(v) => {
            v.len() == count && v.iter().flatten().all(|n| n.is_finite())
        }
        TrackValues::Rotation(v) => {
            v.len() == count
                && v.iter().flatten().all(|n| n.is_finite())
                && v.iter()
                    .skip(usize::from(cubic))
                    .step_by(stride)
                    .all(|r| Quat::from_array(*r).length_squared() > f32::EPSILON)
        }
        TrackValues::MorphWeights(v) => {
            !v.is_empty() && v.len() % count == 0 && v.iter().all(|n| n.is_finite())
        }
    };
    ensure!(valid, "invalid animation outputs for {}", track.target);
    Ok(())
}

struct Segment {
    left: usize,
    right: usize,
    alpha: f32,
    duration: f32,
}

impl Segment {
    fn new(times: &[f32], t: f32) -> Self {
        let right = times.partition_point(|&key| key <= t);
        let left = right.saturating_sub(1);
        let right = right.min(times.len() - 1);
        let duration = times[right] - times[left];
        let alpha = if duration > 0. {
            ((t - times[left]) / duration).clamp(0., 1.)
        } else {
            0.
        };
        Self {
            left,
            right,
            alpha,
            duration,
        }
    }

    fn sample<const N: usize>(
        &self,
        mode: &Interpolation,
        get: impl Fn(usize) -> [f32; N],
    ) -> [f32; N] {
        let (l, r, t) = (self.left, self.right, self.alpha);
        match mode {
            Interpolation::Step => get(l),
            Interpolation::Linear => {
                let (a, b) = (get(l), get(r));
                std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
            }
            Interpolation::CubicSpline => {
                let (a, b) = (get(3 * l + 1), get(3 * r + 1));
                let (outgoing, incoming) = (get(3 * l + 2), get(3 * r));
                let (t2, t3) = (t * t, t * t * t);
                std::array::from_fn(|i| {
                    (2. * t3 - 3. * t2 + 1.) * a[i]
                        + (t3 - 2. * t2 + t) * self.duration * outgoing[i]
                        + (-2. * t3 + 3. * t2) * b[i]
                        + (t3 - t2) * self.duration * incoming[i]
                })
            }
        }
    }
}

pub(super) fn sample(track: &Track, t: f32, pose: &mut NodePose) -> Result<()> {
    let s = Segment::new(&track.times, t);
    match &track.values {
        TrackValues::Translation(v) => {
            pose.local.translation = Vec3::from(s.sample(&track.interpolation, |i| v[i]))
        }
        TrackValues::Scale(v) => {
            pose.local.scale = Vec3::from(s.sample(&track.interpolation, |i| v[i]))
        }
        TrackValues::Rotation(v) => {
            let q = match track.interpolation {
                Interpolation::Linear => Quat::from_array(v[s.left])
                    .normalize()
                    .slerp(Quat::from_array(v[s.right]).normalize(), s.alpha),
                _ => Quat::from_array(s.sample(&track.interpolation, |i| v[i])),
            };
            ensure!(
                q.is_finite() && q.length_squared() > f32::EPSILON,
                "degenerate rotation at {t} for {}",
                track.target
            );
            pose.local.rotation = q.normalize();
        }
        TrackValues::MorphWeights(v) => {
            let width = pose.weights.len();
            for (j, value) in pose.weights.iter_mut().enumerate() {
                *value = s.sample(&track.interpolation, |i| [v[i * width + j]])[0];
            }
        }
    }
    Ok(())
}
