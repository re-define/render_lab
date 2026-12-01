//! Authoring values for an anchored two-link chain. Flexion is zero on a straight limb.
use anyhow::{Result, ensure};
use glam::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BendRange {
    pub min_degrees: f32,
    pub max_degrees: f32,
}

fn default_masses() -> [f32; 2] {
    [1., 1.]
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LimbDrive {
    /// Positional drive compliance in m/N (`1 / k`). Zero is a hard drive.
    pub compliance: f32,
    /// Exponential velocity damping in inverse seconds.
    pub damping: f32,
    /// Segment masses `[proximal, distal]` in kg (default `[1.0, 1.0]`).
    #[serde(default = "default_masses")]
    pub masses: [f32; 2],
    pub bend: Option<BendRange>,
}
impl Default for LimbDrive {
    fn default() -> Self {
        Self {
            compliance: 0.008,
            damping: 5.,
            masses: default_masses(),
            bend: None,
        }
    }
}
impl LimbDrive {
    /// Anthropometric segment-mass preset for an adult human arm (`~1.3 kg` upper arm, `~1.0 kg` forearm+hand).
    pub fn human_arm() -> Self {
        Self {
            compliance: 0.004,
            damping: 8.,
            masses: [1.3, 1.0],
            bend: None,
        }
    }

    /// Anthropometric segment-mass preset for an adult human leg (`~4.8 kg` thigh, `~2.4 kg` shank+foot).
    pub fn human_leg() -> Self {
        Self {
            compliance: 0.002,
            damping: 8.,
            masses: [4.8, 2.4],
            bend: None,
        }
    }

    pub fn validate(self) -> Result<()> {
        ensure!(
            self.compliance.is_finite()
                && self.compliance >= 0.
                && self.damping.is_finite()
                && self.damping >= 0.
                && self.masses.iter().all(|m| m.is_finite() && *m > 0.),
            "invalid limb compliance, damping, or segment mass"
        );
        if let Some(r) = self.bend {
            ensure!(
                (0. ..=180.).contains(&r.min_degrees)
                    && (r.min_degrees..=180.).contains(&r.max_degrees),
                "flexion limits require 0 <= minimum <= maximum <= 180 degrees"
            );
        }
        Ok(())
    }
}

pub(super) struct Projection {
    min: (f32, f32),
    max: (f32, f32),
}
impl BendRange {
    pub(super) fn projection(self) -> Projection {
        Projection {
            min: self.min_degrees.to_radians().sin_cos(),
            max: self.max_degrees.to_radians().sin_cos(),
        }
    }
}
impl Projection {
    pub(super) fn apply(&self, p: &mut [Vec3; 3], previous: [Vec3; 3], goals: [Vec3; 3]) {
        let Some(axis) = (p[1] - p[0]).try_normalize() else {
            return;
        };
        let distal = p[2] - p[1];
        let Some(direction) = distal.try_normalize() else {
            return;
        };
        let dot = axis.dot(direction).clamp(-1., 1.);
        let (sin, cos) = if dot > self.min.1 {
            self.min
        } else if dot < self.max.1 {
            self.max
        } else {
            return;
        };
        // A collinear arm has no bending plane. Prefer a previous or authored plane
        // before choosing a deterministic perpendicular for a perfectly straight rig.
        let tangent = [direction, previous[2] - previous[1], goals[2] - goals[1]]
            .into_iter()
            .find_map(|v| {
                let plane = v - axis * axis.dot(v);
                (plane.length_squared() > 1e-10 * v.length_squared()).then(|| plane.normalize())
            })
            .unwrap_or_else(|| axis.any_orthonormal_vector());
        p[2] = p[1] + distal.length() * (cos * axis + sin.max(0.) * tangent);
    }
}
