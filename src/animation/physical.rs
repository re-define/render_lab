//! Reusable partial physical-animation layer (XPBD two-link islands with torso self-collision,
//! nearby solid-box pushout, and longitudinal bone twist preservation) for any `HumanoidRig`.
use super::rig::{HumanoidRig, RigPose};
use crate::physics::{
    SupportFace,
    articulation::{LimbDrive, LimbEnv, LimbIsland, TorsoCapsule},
};
use anyhow::{Result, ensure};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

fn default_torso_radius() -> f32 {
    0.105
}

fn is_default_torso_radius(radius: &f32) -> bool {
    (*radius - default_torso_radius()).abs() < 1e-6
}

pub fn default_drives(drives: &[LimbDrive; 3]) -> bool {
    *drives == [LimbDrive::default(); 3]
}

/// Partial physical animation across one arm and two legs. Fixed sockets follow the upstream
/// animation pose so this layer never competes with the Mover for root ownership.
#[derive(Clone, Serialize, Deserialize)]
pub struct PhysicalLimbs {
    pub weight: f32,
    pub limbs: Option<[LimbIsland; 3]>,
    #[serde(default, skip_serializing_if = "default_drives")]
    pub drives: [LimbDrive; 3],
    /// Torso capsule radius in metres for arm self-collision avoidance (default `0.105` m).
    #[serde(
        default = "default_torso_radius",
        skip_serializing_if = "is_default_torso_radius"
    )]
    pub torso_radius: f32,
}

impl Default for PhysicalLimbs {
    fn default() -> Self {
        Self {
            weight: 0.,
            limbs: None,
            drives: [LimbDrive::default(); 3],
            torso_radius: default_torso_radius(),
        }
    }
}

impl PhysicalLimbs {
    pub fn active(&self) -> bool {
        self.weight > 0.
    }

    pub fn is_default_profile(&self) -> bool {
        default_drives(&self.drives) && is_default_torso_radius(&self.torso_radius)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (0.0..=1.0).contains(&self.weight),
            "invalid physical pose weight"
        );
        ensure!(
            self.torso_radius.is_finite() && (0.0..=0.5).contains(&self.torso_radius),
            "invalid physical torso capsule radius"
        );
        for drive in self.drives {
            drive.validate()?;
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        self.limbs = None;
    }

    pub fn apply(
        &mut self,
        rig: &HumanoidRig,
        pose: &mut RigPose<'_>,
        gravity: Vec3,
        faces: &[SupportFace],
        solid_boxes: &[Mat4],
        dt: f32,
    ) -> Result<()> {
        let leg = |[thigh, knee, ankle, _]: [usize; 4]| [thigh, knee, ankle];
        let chains = [rig.arm, leg(rig.legs[0]), leg(rig.legs[1])];
        let targets = chains.map(|chain| chain.map(|joint| pose.position(joint)));
        let hip_pos = pose.position(rig.hip);
        let up = pose.rotation(0) * Vec3::Y;
        let torso = (self.torso_radius > 0.).then_some(TorsoCapsule {
            base: hip_pos + up * 0.06,
            top: hip_pos + up * 0.36,
            radius: self.torso_radius,
        });
        let limbs = self
            .limbs
            .get_or_insert_with(|| targets.map(LimbIsland::new));
        for (i, (([a, b, c], goal), limb)) in chains.into_iter().zip(targets).zip(limbs).enumerate()
        {
            let authored_rot_a = pose.rotation(a);
            let authored_rot_b = pose.rotation(b);
            let axis_a = (authored_rot_a.conjugate() * (goal[1] - goal[0])).normalize_or_zero();
            let axis_b = (authored_rot_b.conjugate() * (goal[2] - goal[1])).normalize_or_zero();
            let env = LimbEnv {
                gravity,
                faces,
                torso: (i == 0).then_some(torso).flatten(),
                solid_boxes,
                dt,
            };
            let solved = limb.advance(goal, self.drives[i], &env)?;
            pose.aim_preserving_twist(
                a,
                b,
                goal[1].lerp(solved[1], self.weight),
                authored_rot_a,
                axis_a,
            );
            pose.aim_preserving_twist(
                b,
                c,
                goal[2].lerp(solved[2], self.weight),
                authored_rot_b,
                axis_b,
            );
        }
        Ok(())
    }
}
