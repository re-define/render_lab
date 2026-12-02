//! Reusable humanoid procedural IK operators: two-bone foot locking with pelvis height
//! adaptation, and two-bone hand reach toward a parent-frame target.
use super::{MoverDataInterface, RigPose, rig::HumanoidRig};
use crate::{physics::SupportFace, scene::Id};
use glam::{Quat, Vec2, Vec3, Vec3Swizzles};
use serde::{Deserialize, Serialize};

/// Locked support-space foot anchor riding a moving or rotating surface.
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct FootAnchor {
    pub anchor: Option<(Id, Vec3)>,
    #[serde(default)]
    pub weight: f32,
    #[serde(default)]
    pub releasing: bool,
}

/// Tuning for analytic two-bone foot placement and pelvis height adaptation.
#[derive(Clone, Copy, Debug)]
pub struct FootPlacementConfig {
    pub sole_offset_y: f32,
    pub max_step_up: f32,
    pub max_step_down: f32,
    pub lock_clearance: f32,
    pub release_clearance: f32,
    pub max_drift: f32,
    pub lock_rate: f32,
    pub release_rate: f32,
    pub pelvis_smooth_rate: f32,
    pub pelvis_range: [f32; 2],
}

impl Default for FootPlacementConfig {
    fn default() -> Self {
        Self {
            sole_offset_y: 0.024,
            max_step_up: 0.18,
            max_step_down: 0.16,
            lock_clearance: 0.034,
            release_clearance: 0.052,
            max_drift: 0.085,
            lock_rate: 12.,
            release_rate: 10.,
            pelvis_smooth_rate: 18.,
            pelvis_range: [-0.15, 0.24],
        }
    }
}

/// Per-foot lock measurement emitted by [`place_feet`] when a foot is firmly planted.
#[derive(Clone, Copy, Debug)]
pub struct FootSample {
    pub lock_xz: Vec2,
    pub authored_xz: Vec2,
    pub solved_xz: Vec2,
}

/// Per-actor mutable foot placement state passed to [`place_feet`].
pub struct FootPlacement<'a> {
    pub feet: &'a mut [FootAnchor; 2],
    pub pelvis: &'a mut f32,
    pub enabled: bool,
    pub config: FootPlacementConfig,
}

/// Two-bone foot locking + pelvis height adaptation for any [`HumanoidRig`].
/// `state.enabled` controls whether IK actually modifies `pose` (anchor tracking still updates).
pub fn place_feet(
    rig: &HumanoidRig,
    state: &mut FootPlacement<'_>,
    pose: &mut RigPose<'_>,
    mover: &MoverDataInterface,
    dt: f32,
) -> [Option<FootSample>; 2] {
    let cfg = &state.config;
    let feet = &mut *state.feet;
    let pelvis = &mut *state.pelvis;
    let enabled = state.enabled;
    let airborne = !mover.grounded;
    let boxes = &mover.surfaces;
    let facing = pose.rotation(0);
    let mut goals = [None; 2];
    let mut anchors = [None; 2];
    let mut height = 0.;
    let mut ceiling = f32::INFINITY;
    for (i, [a, b, ankle, toe]) in rig.legs.into_iter().enumerate() {
        if airborne {
            feet[i] = FootAnchor::default();
            continue;
        }
        let ball = pose.position(toe);
        let Some((hit, point)) =
            SupportFace::highest_below(ball, boxes, pose.position(0).y + cfg.max_step_up)
        else {
            feet[i] = FootAnchor::default();
            continue;
        };
        let clearance = (ball.y - pose.position(0).y - cfg.sole_offset_y).max(0.);
        if point.y < pose.position(0).y - cfg.max_step_down {
            feet[i] = FootAnchor::default();
            continue;
        }
        let foot = &mut feet[i];
        let animated = point + Vec3::Y * clearance;
        let mut sole = animated;
        if foot.anchor.is_none() && clearance < cfg.lock_clearance {
            foot.anchor = Some((hit.id, hit.world.inverse().transform_point3(point)));
            foot.releasing = false;
            foot.weight = 0.;
        }
        if let Some((owner, p)) = foot.anchor {
            let Some(support) = boxes.iter().find(|s| s.id == owner) else {
                *foot = FootAnchor::default();
                continue;
            };
            let lock = support.world.transform_point3(p);
            foot.releasing |= owner != hit.id
                || clearance > cfg.release_clearance
                || lock.xz().distance(ball.xz()) > cfg.max_drift;
            let rate = if foot.releasing {
                -cfg.release_rate
            } else {
                cfg.lock_rate
            };
            foot.weight = (foot.weight + dt * rate).clamp(0., 1.);
            if !foot.releasing && foot.weight >= 0.75 {
                anchors[i] = Some((lock.xz(), ball.xz()));
            }
            let t = foot.weight;
            sole = animated.lerp(lock, t * t * (3. - 2. * t));
            if foot.weight == 0. {
                foot.anchor = None;
            }
        }
        let tilt = Quat::from_rotation_arc(Vec3::Y, hit.normal);
        let goal = sole + Vec3::Y * cfg.sole_offset_y + tilt * (pose.position(ankle) - ball);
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
    if enabled {
        *pelvis += (height - *pelvis) * (1. - (-cfg.pelvis_smooth_rate * dt).exp());
        *pelvis = (*pelvis)
            .min(ceiling)
            .clamp(cfg.pelvis_range[0], cfg.pelvis_range[1]);
        pose.translate_world(rig.hip, Vec3::Y * *pelvis);
        for (i, [a, b, ankle, _]) in rig.legs.into_iter().enumerate() {
            if let Some((goal, rotation, pole)) = goals[i] {
                pose.solve([a, b, ankle], goal, pole, rotation);
            }
        }
    } else {
        *pelvis = 0.;
    }
    std::array::from_fn(|i| {
        anchors[i].map(|(lock_xz, authored_xz)| FootSample {
            lock_xz,
            authored_xz,
            solved_xz: pose.position(rig.legs[i][3]).xz(),
        })
    })
}

/// Smooth two-bone fingertip reach toward a parent-frame `target` point for any [`HumanoidRig`].
pub fn reach_hand(
    rig: &HumanoidRig,
    reach: &mut f32,
    pose: &mut RigPose<'_>,
    target: Vec3,
    active: bool,
    dt: f32,
) {
    let facing = pose.rotation(0);
    let [shoulder, _, wrist] = rig.arm;
    let from = pose.position(shoulder);
    let tip = pose.world[rig.finger].transform_point3(rig.fingertip);
    let offset = tip - pose.position(wrist);
    let desire = if active {
        ((0.77 - target.distance(from)) / 0.19).clamp(0., 1.)
    } else {
        0.
    };
    *reach += (desire - *reach).clamp(-3.2 * dt, 3.2 * dt);
    if *reach > 0. {
        let direction = (target - from).try_normalize().unwrap_or(facing * Vec3::Z);
        let aim = Quat::from_rotation_arc(offset.normalize(), direction);
        let swing = Quat::IDENTITY.slerp(aim, *reach);
        let wrist_goal = tip.lerp(target, *reach) - swing * offset;
        let animated_pole = (pose.position(rig.arm[1]) - from).normalize_or_zero();
        let elbow_pole = animated_pole.lerp(facing * Vec3::new(-0.55, -1., -0.3), *reach);
        pose.solve(
            rig.arm,
            wrist_goal,
            elbow_pole,
            swing * pose.rotation(wrist),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat4;

    #[test]
    fn heightfield_multi_triangle_support_uses_entity_frame_across_subsets_and_rebase() {
        let tile_id: Id = 77;
        let terrain_frame = Mat4::from_translation(Vec3::new(64., 0., -32.));
        let tri_far = [
            Vec3::new(64., 0., -32.),
            Vec3::new(64., 0., 0.),
            Vec3::new(96., 2., -32.),
        ];
        let tri_under_foot = [
            Vec3::new(96., 2., -32.),
            Vec3::new(64., 0., 0.),
            Vec3::new(96., 4., 0.),
        ];
        let f_far = SupportFace::from_triangle(tile_id, terrain_frame, tri_far, 0.5).unwrap();
        let f_foot =
            SupportFace::from_triangle(tile_id, terrain_frame, tri_under_foot, 0.5).unwrap();
        assert_eq!(f_far.world, terrain_frame);
        assert_eq!(f_foot.world, terrain_frame);

        let foot_world = Vec3::new(90., 10., -6.);
        let (hit, planted) = SupportFace::highest_below(foot_world, &[f_far, f_foot], 20.).unwrap();
        let local_anchor = hit.world.inverse().transform_point3(planted);

        // Even when `f_far` is the first entry for `tile_id`, reconstructing from its `.world` yields `planted`.
        let reconstructed = [f_far, f_foot]
            .iter()
            .find(|s| s.id == tile_id)
            .unwrap()
            .world
            .transform_point3(local_anchor);
        assert!(reconstructed.abs_diff_eq(planted, 1e-5));

        // After a floating-origin rebase, the same tile-local anchor tracks the shifted surface with zero pop.
        let shift = Vec3::new(64., 0., -32.);
        let mut f_far_rebased = f_far;
        let mut f_foot_rebased = f_foot;
        f_far_rebased.rebase(shift);
        f_foot_rebased.rebase(shift);
        let rebased_lock = f_far_rebased.world.transform_point3(local_anchor);
        assert!(rebased_lock.abs_diff_eq(planted - shift, 1e-5));
        let (_, rebased_below) =
            SupportFace::highest_below(foot_world - shift, &[f_far_rebased, f_foot_rebased], 20.)
                .unwrap();
        assert!(rebased_below.abs_diff_eq(planted - shift, 1e-4));
    }
}
