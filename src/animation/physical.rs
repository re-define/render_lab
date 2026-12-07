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

/// Specification for a single 3-joint physical limb chain (arm, leg, tail segment, tentacle).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ChainSpec {
    pub joints: [usize; 3],
    #[serde(default)]
    pub drive: LimbDrive,
}

/// Arbitrary-chain physical animation layer for non-humanoid or multi-limb rigs.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PhysicalChains {
    pub weight: f32,
    pub chains: Vec<ChainSpec>,
    #[serde(default)]
    pub islands: Vec<LimbIsland>,
}

impl PhysicalChains {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (0.0..=1.0).contains(&self.weight),
            "invalid physical chain weight"
        );
        for spec in &self.chains {
            spec.drive.validate()?;
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        self.islands.clear();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        pose: &mut RigPose<'_>,
        torso: Option<TorsoCapsule>,
        gravity: Vec3,
        faces: &[SupportFace],
        solid_boxes: &[Mat4],
        dt: f32,
    ) -> Result<()> {
        if self.weight <= 0.0 || self.chains.is_empty() {
            return Ok(());
        }
        let chains: Vec<[usize; 3]> = self.chains.iter().map(|c| c.joints).collect();
        let drives: Vec<LimbDrive> = self.chains.iter().map(|c| c.drive).collect();
        PhysicalLimbs::apply_chains(
            &chains,
            &drives,
            &mut self.islands,
            self.weight,
            torso,
            pose,
            gravity,
            faces,
            solid_boxes,
            dt,
        )
    }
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
        let hip_pos = pose.position(rig.hip);
        let shoulder_pos = pose.position(rig.arm[0]);
        let up = pose.rotation(0) * Vec3::Y;
        let torso_height = (shoulder_pos - hip_pos).dot(up).clamp(0.18, 0.75);
        let torso = (self.torso_radius > 0.).then_some(TorsoCapsule {
            base: hip_pos + up * (torso_height * 0.16),
            top: hip_pos + up * torso_height,
            radius: self.torso_radius,
        });
        let targets = chains.map(|chain| chain.map(|joint| pose.position(joint)));
        let limbs = self
            .limbs
            .get_or_insert_with(|| targets.map(LimbIsland::new));
        Self::solve_chain_slice(
            &chains,
            &self.drives,
            limbs,
            self.weight,
            torso,
            pose,
            gravity,
            faces,
            solid_boxes,
            dt,
        )
    }

    /// Generalized physical solver over an arbitrary list of 3-joint limb chains (arms, legs,
    /// tails, tentacles, etc.) rather than a fixed 3-limb humanoid topology.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_chains(
        chains: &[[usize; 3]],
        drives: &[LimbDrive],
        islands: &mut Vec<LimbIsland>,
        weight: f32,
        torso: Option<TorsoCapsule>,
        pose: &mut RigPose<'_>,
        gravity: Vec3,
        faces: &[SupportFace],
        solid_boxes: &[Mat4],
        dt: f32,
    ) -> Result<()> {
        ensure!(
            chains.len() == drives.len(),
            "limb chain and drive count mismatch"
        );
        if islands.len() != chains.len() {
            *islands = chains
                .iter()
                .map(|chain| LimbIsland::new(chain.map(|joint| pose.position(joint))))
                .collect();
        }
        Self::solve_chain_slice(
            chains,
            drives,
            islands,
            weight,
            torso,
            pose,
            gravity,
            faces,
            solid_boxes,
            dt,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_chain_slice(
        chains: &[[usize; 3]],
        drives: &[LimbDrive],
        limbs: &mut [LimbIsland],
        weight: f32,
        torso: Option<TorsoCapsule>,
        pose: &mut RigPose<'_>,
        gravity: Vec3,
        faces: &[SupportFace],
        solid_boxes: &[Mat4],
        dt: f32,
    ) -> Result<()> {
        for (i, ((&[a, b, c], &drive), limb)) in chains.iter().zip(drives).zip(limbs).enumerate() {
            let goal = [pose.position(a), pose.position(b), pose.position(c)];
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
            let solved = limb.advance(goal, drive, &env)?;
            pose.aim_preserving_twist(
                a,
                b,
                goal[1].lerp(solved[1], weight),
                authored_rot_a,
                axis_a,
            );
            pose.aim_preserving_twist(
                b,
                c,
                goal[2].lerp(solved[2], weight),
                authored_rot_b,
                axis_b,
            );
        }
        Ok(())
    }
}
