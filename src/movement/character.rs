//! One exchange per fixed character substep. Transforms, velocities and normals all use
//! the character parent's frame. A completed exchange is sufficient to resume from a save.
//!
//! Producers (locomotion, AI, traversal) publish a numbered `ProposedMotion`; the shared
//! `CharacterMover` (see [`install`]) consumes it exactly once and publishes `ResolvedMotion`
//! with the achieved root, support and discrete `MotionEvents` for animation and gameplay.
mod body;
mod contact;
pub mod control;
pub mod modes;
mod solve;
mod system;

use super::RootMotionRequest;
use crate::{physics::SupportFace, scene::Id};
use anyhow::{Context, Result, ensure};
pub use body::{CHARACTER_BODY, CharacterBody, MoverSettings};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
pub use system::{CharacterPhysics, install, register_collision};

pub const PROPOSED: &str = "engine.character.proposed_motion";
pub const RESOLVED: &str = "engine.character.resolved_motion";

/// The authorized fraction of the character's weight carried by a named support.
/// Visual arm placement can be disabled independently.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct GripSupport {
    pub support: Id,
    pub load: f32,
    pub fraction: f32,
}

/// A takeoff request honoured only if the body is supported at the start of the substep.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Launch {
    /// Desired horizontal velocity relative to the carrier (m/s, parent frame).
    pub horizontal_velocity: Vec3,
    /// Multiplier on `CharacterBody::jump_impulse` for the vertical push.
    pub vertical_scale: f32,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct ProposedMotion {
    pub step: u64,
    pub root: RootMotionRequest,
    pub inherited_velocity: Option<Vec3>,
    pub grip: Option<GripSupport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub launch: Option<Launch>,
    /// Request `MotionEvents::landing_eta` while airborne and widen the support query for it.
    #[serde(default)]
    pub track_landing: bool,
    /// Optional transition, processed before the numbered step.
    #[serde(default)]
    pub mode_change: Option<modes::ModeChange>,
    /// Desired three-dimensional velocity relative to a mode attachment, metres per second.
    #[serde(default)]
    pub mode_velocity: Vec3,
}

/// Discrete outcomes of one resolved substep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MotionEvents {
    /// The body was supported at the start of the substep.
    pub was_grounded: bool,
    /// Support velocity carried at the start of the substep (spring heave removed).
    pub carrier_velocity: Vec3,
    /// A requested `Launch` was applied.
    pub launched: bool,
    /// Landing contact this substep (root position at touchdown, before crowd/plate corrections).
    pub landed_at: Option<Vec3>,
    /// Seconds until ballistic touchdown on the nearest walkable face, when requested.
    pub landing_eta: Option<f32>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ResolvedMotion {
    pub step: u64,
    pub root_local: Mat4,
    /// Displacement actually achieved during the substep, divided by dt (metres/second).
    pub velocity: Vec3,
    /// Acceleration in the parent frame available to secondary limb dynamics.
    #[serde(default)]
    pub gravity: Vec3,
    pub support: Option<Id>,
    pub support_velocity: Vec3,
    pub blocking_normal: Option<Vec3>,
    /// Reconstructed by collision detection before post-physics IK, including after loading.
    #[serde(skip)]
    pub surfaces: Arc<[SupportFace]>,
    #[serde(default)]
    pub events: MotionEvents,
}

impl ProposedMotion {
    pub fn next(
        previous: Option<&ResolvedMotion>,
        root: RootMotionRequest,
        inherited_velocity: Option<Vec3>,
        grip: Option<GripSupport>,
    ) -> Result<Self> {
        let step = previous
            .map_or(0, |state| state.step)
            .checked_add(1)
            .context("character substep overflow")?;
        let proposal = Self {
            step,
            root,
            inherited_velocity,
            grip,
            launch: None,
            track_landing: false,
            mode_change: None,
            mode_velocity: Vec3::ZERO,
        };
        proposal.validate_after(previous)?;
        Ok(proposal)
    }
    pub fn remap_attachments(&mut self, map: impl Fn(Id) -> Id) {
        if let Some(grip) = &mut self.grip {
            grip.support = map(grip.support);
        }
        if let Some(modes::ModeChange::Enter { attachment, .. }) = &mut self.mode_change {
            *attachment = attachment.map(map);
        }
    }
    pub fn validate_after(&self, previous: Option<&ResolvedMotion>) -> Result<()> {
        ensure!(
            previous.map_or(0, |state| state.step).checked_add(1) == Some(self.step),
            "stale or missing character motion proposal"
        );
        ensure!(
            self.mode_velocity.is_finite()
                && self.mode_change.is_none_or(|c| c.valid())
                && self.root.target_local().is_finite()
                && self.inherited_velocity.is_none_or(|v| v.is_finite()),
            "invalid proposed motion"
        );
        ensure!(
            self.grip
                .is_none_or(|g| (0.0..=1.0).contains(&g.load) && (0.0..=1.0).contains(&g.fraction)),
            "invalid grip support"
        );
        ensure!(
            self.launch.is_none_or(|l| l.horizontal_velocity.is_finite()
                && l.vertical_scale.is_finite()
                && l.vertical_scale >= 0.),
            "invalid launch request"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolution_consumes_its_numbered_proposal_once() -> Result<()> {
        let mut previous = ResolvedMotion {
            step: 3,
            root_local: Mat4::IDENTITY,
            velocity: Vec3::ZERO,
            gravity: Vec3::NEG_Y * crate::config::simulation::physics().gravity_m_s2,
            support: None,
            support_velocity: Vec3::ZERO,
            blocking_normal: None,
            surfaces: Arc::default(),
            events: MotionEvents::default(),
        };
        let root = RootMotionRequest::new(Mat4::IDENTITY)?;
        let next = ProposedMotion::next(Some(&previous), root, None, None)?;
        assert_eq!(next.step, 4);
        assert!(next.validate_after(None).is_err());
        previous.step = 4;
        assert!(next.validate_after(Some(&previous)).is_err());
        previous.step = u64::MAX;
        assert!(ProposedMotion::next(Some(&previous), root, None, None).is_err());
        assert!(ProposedMotion::next(None, root, Some(Vec3::NAN), None).is_err());
        assert!(
            ProposedMotion::next(
                None,
                root,
                None,
                Some(GripSupport {
                    support: 1,
                    load: 0.5,
                    fraction: 1.5
                })
            )
            .is_err()
        );
        Ok(())
    }
}

#[cfg(test)]
mod mode_tests;
