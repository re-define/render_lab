//! Cache-friendly decomposed TRS joint transforms for allocation-free UAF pose evaluation.
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Decomposed joint transform used throughout UAF pose evaluation to avoid repeated polar matrix decompositions.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransformTRS {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for TransformTRS {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl TransformTRS {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    #[inline]
    pub fn new(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            translation,
            rotation: rotation.normalize(),
            scale,
        }
    }

    #[inline]
    pub fn from_mat4(matrix: Mat4) -> Self {
        let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
        Self {
            translation,
            rotation: rotation.normalize(),
            scale,
        }
    }

    #[inline]
    pub fn to_mat4(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }

    #[inline]
    pub fn has_uniform_scale(self) -> bool {
        (self.scale.x - self.scale.y).abs() <= 1e-5 && (self.scale.y - self.scale.z).abs() <= 1e-5
    }

    /// Interpolate two transforms along shortest-arc quaternion rotation (`alpha` in `0.0..=1.0`).
    #[inline]
    pub fn blend(self, other: Self, alpha: f32) -> Self {
        let t = alpha.clamp(0., 1.);
        if t <= 0. {
            return self;
        }
        if t >= 1. {
            return other;
        }
        Self {
            translation: self.translation.lerp(other.translation, t),
            rotation: self.rotation.slerp(other.rotation, t).normalize(),
            scale: self.scale.lerp(other.scale, t),
        }
    }

    /// Apply a local-space additive delta (`anim * ref^-1`) scaled by `weight`.
    #[inline]
    pub fn apply_additive(self, additive: Self, reference: Self, weight: f32) -> Self {
        let w = weight.clamp(0., 1.);
        if w <= 0. {
            return self;
        }
        let mut delta_rot = (reference.rotation.conjugate() * additive.rotation).normalize();
        if delta_rot.w < 0. {
            delta_rot = -delta_rot;
        }
        let weighted_rot = Quat::IDENTITY.slerp(delta_rot, w);
        let delta_pos = (additive.translation - reference.translation) * w;
        Self {
            translation: self.translation + delta_pos,
            rotation: (self.rotation * weighted_rot).normalize(),
            scale: self.scale
                * Vec3::ONE.lerp(additive.scale / reference.scale.max(Vec3::splat(1e-6)), w),
        }
    }

    /// Combine parent and child transforms when uniform scale holds (standard skeletal hierarchies).
    #[inline]
    pub fn mul_trs(self, child: Self) -> Self {
        Self {
            translation: self.translation + self.rotation * (self.scale * child.translation),
            rotation: (self.rotation * child.rotation).normalize(),
            scale: self.scale * child.scale,
        }
    }
}
