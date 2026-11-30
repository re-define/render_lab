//! Procedural Two-Bone Foot Placement IK, pelvis adaptation, and Hand/Rail Brace IK.
use super::*;
use crate::physics::SupportFace;
use glam::Vec3Swizzles;

pub(super) fn place_feet(
    r: &HumanoidRig,
    c: &mut Contact,
    pose: &mut RigPose<'_>,
    solved: &ResolvedMotion,
    dt: f32,
) {
    let airborne = solved.support.is_none();
    let boxes = &solved.surfaces;
    let facing = pose.rotation(0);
    let mut goals = [None; 2];
    let mut anchors = [None; 2];
    c.foot_residual = Default::default();
    let mut height = 0.;
    let mut ceiling = f32::INFINITY;
    for (i, [a, b, ankle, toe]) in r.legs.into_iter().enumerate() {
        if airborne {
            c.feet[i] = Foot::default();
            continue;
        }
        let ball = pose.position(toe);
        let Some((hit, point)) = SupportFace::highest_below(ball, boxes, pose.position(0).y + 0.18)
        else {
            c.feet[i] = Foot::default();
            continue;
        };
        let clearance = (ball.y - pose.position(0).y - 0.024).max(0.);
        if point.y < pose.position(0).y - 0.16 {
            c.feet[i] = Foot::default();
            continue;
        }
        let foot = &mut c.feet[i];
        let animated = point + Vec3::Y * clearance;
        let mut sole = animated;
        if foot.anchor.is_none() && clearance < 0.034 {
            foot.anchor = Some((hit.id, hit.world.inverse().transform_point3(point)));
            foot.releasing = false;
            foot.weight = 0.;
        }
        if let Some((owner, p)) = foot.anchor {
            let Some(support) = boxes.iter().find(|s| s.id == owner) else {
                *foot = Foot::default();
                continue;
            };
            let lock = support.world.transform_point3(p);
            foot.releasing |=
                owner != hit.id || clearance > 0.052 || lock.xz().distance(ball.xz()) > 0.085;
            let rate = if foot.releasing { -10. } else { 12. };
            foot.weight = (foot.weight + dt * rate).clamp(0., 1.);
            if c.patrol_waypoint.is_some() && !foot.releasing && foot.weight >= 0.75 {
                anchors[i] = Some((lock.xz(), ball.xz()));
            }
            let t = foot.weight;
            sole = animated.lerp(lock, t * t * (3. - 2. * t));
            if foot.weight == 0. {
                foot.anchor = None;
            }
        }
        let tilt = Quat::from_rotation_arc(Vec3::Y, hit.normal);
        let goal = sole + Vec3::Y * 0.024 + tilt * (pose.position(ankle) - ball);
        let thigh = pose.position(b) - pose.position(a);
        let axis = (pose.position(ankle) - pose.position(a)).normalize_or_zero();
        let authored_bend = thigh - axis * thigh.dot(axis);
        let pole = authored_bend + 0.025 * (facing * Vec3::Z);
        goals[i] = Some((goal, tilt * pose.rotation(ankle), pole));
        height += 0.5 * (point.y - pose.position(0).y);
        let length = pose.position(a).distance(pose.position(b))
            + pose.position(b).distance(pose.position(ankle));
        let horiz = goal.xz().distance_squared(pose.position(a).xz());
        ceiling =
            ceiling.min(goal.y + (length * length - horiz).max(0.).sqrt() - pose.position(a).y);
    }
    if c.foot_ik {
        c.pelvis += (height - c.pelvis) * (1. - (-18. * dt).exp());
        c.pelvis = c.pelvis.min(ceiling).clamp(-0.15, 0.24);
        pose.translate_world(r.hip, Vec3::Y * c.pelvis);
        for (i, [a, b, ankle, _]) in r.legs.into_iter().enumerate() {
            if let Some((goal, rotation, pole)) = goals[i] {
                pose.solve([a, b, ankle], goal, pole, rotation);
            }
        }
    } else {
        c.pelvis = 0.;
    }
    for (i, anchor) in anchors.into_iter().enumerate() {
        if let Some((lock, authored)) = anchor {
            c.foot_residual.samples += 1;
            c.foot_residual.authored_sq += authored.distance_squared(lock);
            c.foot_residual.solved_sq += pose.position(r.legs[i][3]).xz().distance_squared(lock);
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
    let facing = pose.rotation(0);
    let [shoulder, _, wrist] = r.arm;
    let from = pose.position(shoulder);
    let tip = pose.world[r.finger].transform_point3(r.fingertip);
    let offset = tip - pose.position(wrist);
    if c.hand_ik
        && let Some((play, rail)) = rail_contact
    {
        traversal::brace(r, pose, play, rail);
    }
    let desire = if c.hand_ik
        && c.play.is_none()
        && (c.course.is_none() || !c.auto_walk || c.section == traversal::Section::Console)
    {
        ((0.77 - target.distance(from)) / 0.19).clamp(0., 1.)
    } else {
        0.
    };
    c.reach += (desire - c.reach).clamp(-3.2 * dt, 3.2 * dt);
    if c.reach > 0. {
        let direction = (target - from).try_normalize().unwrap_or(facing * Vec3::Z);
        let aim = Quat::from_rotation_arc(offset.normalize(), direction);
        let swing = Quat::IDENTITY.slerp(aim, c.reach);
        let wrist_goal = tip.lerp(target, c.reach) - swing * offset;
        let animated_pole = (pose.position(r.arm[1]) - from).normalize_or_zero();
        let elbow_pole = animated_pole.lerp(facing * Vec3::new(-0.55, -1., -0.3), c.reach);
        pose.solve(r.arm, wrist_goal, elbow_pole, swing * pose.rotation(wrist));
    }
}
