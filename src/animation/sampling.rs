//! Shared clip time selection and interpolation for scene tracks and graph poses.
use glam::Quat;
use std::ops::Range;

/// Interpolation interval for a uniform motion bank or a timestamped clip.
#[derive(Clone, Copy, Debug)]
pub struct SamplePair {
    pub frame_a: usize,
    pub frame_b: usize,
    pub fraction: f32,
}

impl SamplePair {
    pub(crate) fn at_time(times: &[f32], t: f32) -> Self {
        let next = times.partition_point(|&key| key <= t);
        let frame_a = next.saturating_sub(1);
        let frame_b = next.min(times.len() - 1);
        let duration = times[frame_b] - times[frame_a];
        let fraction = if duration > 0. {
            ((t - times[frame_a]) / duration).clamp(0., 1.)
        } else {
            0.
        };
        Self {
            frame_a,
            frame_b,
            fraction,
        }
    }
    #[inline]
    pub(crate) fn rotation(self, mut key: impl FnMut(usize) -> Quat) -> Quat {
        key(self.frame_a).slerp(key(self.frame_b), self.fraction)
    }
    pub fn from_frames(
        frames: &Range<usize>,
        seconds: f64,
        hz: f32,
        speed: f32,
        sync_phase: Option<f32>,
    ) -> Self {
        let len = frames.len();
        let phase = match sync_phase {
            Some(norm) => f64::from(norm.rem_euclid(1.0)) * len as f64,
            None => (seconds * f64::from(hz) * f64::from(speed)).rem_euclid(len as f64),
        };
        let i = (phase.floor() as usize).min(len - 1);
        Self {
            frame_a: frames.start + i,
            frame_b: frames.start + (i + 1) % len,
            fraction: phase.fract() as f32,
        }
    }
}
