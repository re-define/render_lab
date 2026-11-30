//! Mechanical rail palm load evaluation (`grip_load`) and visual Two-Bone rail brace IK (`brace`).
use super::{Playback, Section, *};

pub(super) fn palm_goal(r: &HumanoidRig, rail: Mat4) -> Option<(Vec3, Quat)> {
    if !rail.is_finite() || rail.determinant().abs() <= 1e-12 {
        return None;
    }
    let goal = rail.transform_point3(Vec3::new(-0.18, 0.5, 0.34));
    let fingers = -rail.z_axis.truncate().normalize();
    let normal = rail
        .inverse()
        .transpose()
        .transform_vector3(Vec3::NEG_Y)
        .normalize();
    let surface = glam::Mat3::from_cols(fingers.cross(normal), fingers, normal);
    Some((
        goal,
        Quat::from_mat3(&(surface * r.palm_frame.transpose())).normalize(),
    ))
}

/// Physical palm support uses the reachable interval of the two arm segments, independent of display IK.
pub(in super::super) fn grip_load(
    r: &HumanoidRig,
    pose: &RigPose<'_>,
    play: Playback,
    rail: Mat4,
) -> f32 {
    let weight = play.action(Section::Rail).palm_weight(play.frame);
    if weight == 0. {
        return 0.;
    }
    let [shoulder, elbow, wrist] = r.arm;
    let Some((goal, orientation)) = palm_goal(r, rail) else {
        return 0.;
    };
    let palm = pose.world[wrist].transform_point3(r.palm_offset);
    let offset = orientation * pose.rotation(wrist).conjugate() * (palm - pose.position(wrist));
    let a = pose.position(shoulder).distance(pose.position(elbow));
    let b = pose.position(elbow).distance(pose.position(wrist));
    let distance = (goal - offset).distance(pose.position(shoulder));
    let miss = (distance - (a + b)).max((a - b).abs() - distance).max(0.);
    weight * (1. - miss / 0.01).clamp(0., 1.)
}

pub(in super::super) fn brace(r: &HumanoidRig, pose: &mut RigPose<'_>, play: Playback, rail: Mat4) {
    let weight = play.action(Section::Rail).palm_weight(play.frame);
    if weight == 0. {
        return;
    }
    let [shoulder, _, wrist] = r.arm;
    let Some((goal, orientation)) = palm_goal(r, rail) else {
        return;
    };
    let palm = pose.world[wrist].transform_point3(r.palm_offset);
    let offset = palm - pose.position(wrist);
    let base = pose.rotation(wrist);
    let rotation = base.slerp(orientation, weight).normalize();
    let wrist_goal = palm.lerp(goal, weight) - rotation * base.conjugate() * offset;
    let pole = (pose.position(r.arm[1]) - pose.position(shoulder))
        .normalize_or_zero()
        .lerp(Vec3::new(-0.8, 0.1, -0.5), weight);
    pose.solve(r.arm, wrist_goal, pole, rotation);
}
