//! Thin scene adapter delegating procedural Foot Placement and Hand Reach to `crate::animation::ik`,
//! plus course-specific rail palm bracing.
use super::*;
use crate::animation::{
    FootPlacement, FootPlacementConfig, MoverDataInterface,
    ik::{place_feet as core_place_feet, reach_hand as core_reach_hand},
};

pub(super) fn place_feet(
    r: &HumanoidRig,
    c: &mut Contact,
    pose: &mut RigPose<'_>,
    mover: &MoverDataInterface,
    dt: f32,
) {
    #[cfg(test)]
    let _timer = crate::cpu_probe::time("Display place feet");
    c.foot_residual = Default::default();
    let mut state = FootPlacement {
        feet: &mut c.feet,
        pelvis: &mut c.pelvis,
        enabled: c.foot_ik,
        config: FootPlacementConfig::default(),
    };
    let samples = core_place_feet(r, &mut state, pose, mover, dt);
    if c.patrol_waypoint.is_some() {
        for sample in samples.into_iter().flatten() {
            c.foot_residual.samples += 1;
            c.foot_residual.authored_sq += sample.authored_xz.distance_squared(sample.lock_xz);
            c.foot_residual.solved_sq += sample.solved_xz.distance_squared(sample.lock_xz);
        }
    }
}

pub(super) fn reach_hand(
    r: &HumanoidRig,
    c: &mut Contact,
    pose: &mut RigPose<'_>,
    rail_contact: Option<(traversal::Playback, Mat4)>,
    target: Vec3,
    dt: f32,
) {
    #[cfg(test)]
    let _timer = crate::cpu_probe::time("Display reach hand");
    if c.hand_ik
        && let Some((play, rail)) = rail_contact
    {
        traversal::brace(r, pose, play, rail);
    }
    let active = c.hand_ik
        && c.play.is_none()
        && (c.course.is_none() || !c.auto_walk || c.section == traversal::Section::Console);
    core_reach_hand(r, &mut c.reach, pose, target, active, dt);
}
