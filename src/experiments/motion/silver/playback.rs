//! Sample selection, root extraction, TRS retargeting, SyncGroup phase publication, and inertial transitions.
use super::*;
use crate::animation::{InertialOffset, InertialState, TransformTRS, rotation_difference};

impl SilverMatcher {
    pub(super) fn step(&self, p: &mut State) -> Result<Option<(usize, usize)>> {
        let outgoing = p.sample;
        let (span, _) = self
            .clips
            .iter()
            .find(|(r, _)| r.contains(&p.sample))
            .context("invalid saved sample")?;
        let next = (p.sample + 1).min(span.end - 1);
        let predicted = &self.poses[next];
        if !p.move_root {
            let delta = predicted.heading - self.poses[p.sample].heading;
            p.yaw = (p.yaw + delta.sin().atan2(delta.cos())) % std::f32::consts::TAU;
        }
        let target = p
            .observed
            .map_or(p.target_velocity(), |m| m.allowed(p.target_velocity()));
        let speed = p.observed.map_or(p.velocity, |m| m.velocity);
        let class = if target.length_squared() < 1e-10 {
            (!p.move_root || speed.length_squared() < 0.08f32.powi(2))
                .then_some(search::Candidate::Idle)
        } else {
            (p.move_root && (speed - target).length() < target.length() * 0.26)
                .then_some(search::Candidate::Steady)
        };
        if p.search_in > 0
            && next + LOOKAHEAD < span.end
            && class.is_none_or(|candidate| candidate == self.search.candidate(p.sample))
        {
            p.sample = next;
            p.search_in -= 1;
            return Ok(None);
        }
        let raw = p.query_features(predicted);
        let hit = self
            .search
            .nearest(&raw, p.mode, next, span, &self.clips, class);
        ensure!(hit.cost.is_finite(), "motion query exceeds feature range");
        p.cost = hit.cost;
        p.sample = hit.sample;
        p.evaluated = hit.evaluated;
        let clip = self
            .clips
            .partition_point(|(range, _)| range.end <= hit.sample);
        p.clip.clone_from(&self.clips[clip].1);
        let jumped = hit.sample != next;
        let mult = p.search_stride.max(1);
        p.search_in = (if jumped { 7 } else { 4 }) * mult;
        Ok(jumped.then_some((outgoing, next)))
    }

    pub(super) fn publish_locomotion(
        &self,
        id: Id,
        p: &mut State,
        cx: &mut SystemContext<'_>,
        dt: f32,
    ) -> Result<()> {
        let root = cx.local(id)?.context("missing motion root")?;
        let inherited = if p.standalone_velocity.is_none() {
            cx.component::<crate::movement::character::ResolvedMotion>(
                id,
                crate::movement::character::RESOLVED,
            )?
            .map(|m| m.velocity)
        } else {
            None
        };
        if let Some(velocity) = inherited {
            let local = root.to_scale_rotation_translation().1.conjugate() * velocity;
            p.velocity = Vec2::new(local.x, local.z);
            p.acceleration = Vec2::ZERO;
        }
        p.observed = None;
        let (mut requested, joints_trs) = self.sample_pose_trs(p, root, dt, |_, id| {
            Ok(TransformTRS::from_mat4(
                cx.local(id)?.context("missing motion joint")?,
            ))
        })?;
        let joints: Vec<Mat4> = joints_trs.into_iter().map(TransformTRS::to_mat4).collect();
        if let Some(velocity) = inherited {
            requested.w_axis = (root.w_axis.truncate() + velocity * dt).extend(1.);
        }
        if p.layout
            .as_ref()
            .is_none_or(|layout| layout.joints() != p.bones)
        {
            p.layout = Some(crate::scene::PoseLayout::new(p.bones.iter().copied())?);
        }
        let policy = cx.motion_policy(id, MotionPolicy::KINEMATIC)?;
        let resolved = RootMotionRequest::new(requested)?.resolve(policy, root, None)?;
        p.standalone_velocity = Some((resolved.w_axis - root.w_axis).truncate() / dt);
        if resolved != root {
            cx.set_pose([(id, resolved)])?;
        }
        cx.publish_pose(id, p.layout.as_ref().unwrap().clone(), joints)
    }

    /// Data-oriented TRS pose sampling without per-bone matrix polar decompositions.
    /// When `skip_joints_if_no_cut` is true and no motion-matching cut occurred on this substep,
    /// skips the 21-joint slerp/retargeting pass and returns `None` while still advancing root
    /// motion and any active inertial transition timer identically.
    pub(super) fn sample_pose_trs_opt(
        &self,
        p: &mut State,
        root: Mat4,
        dt: f32,
        skip_joints_if_no_cut: bool,
        mut previous_local: impl FnMut(usize, Id) -> Result<TransformTRS>,
    ) -> Result<(Mat4, Option<Vec<TransformTRS>>)> {
        #[cfg(test)]
        let _timer = crate::cpu_probe::time("Intent sample_pose_trs");
        ensure!(
            p.sample < self.poses.len()
                && (0. ..1.).contains(&p.fraction)
                && p.bones.len() == self.poses[p.sample].rotations.len(),
            "invalid motion binding"
        );
        let time = dt.min(0.25);
        let scale = root.to_scale_rotation_translation().0;
        let mut root_pos = root.w_axis.truncate();
        let clip_root = p.move_root && matches!(p.root_source, profile::RootSource::Clip);
        if p.move_root {
            p.refresh_world_drive();
            let travel = p.advance(time);
            let delta = travel.displacement;
            if !clip_root {
                root_pos += Quat::from_rotation_y(p.yaw) * Vec3::new(delta.x, 0., delta.y);
                p.yaw = (p.yaw + travel.turn).rem_euclid(std::f32::consts::TAU);
            }
            p.velocity = travel.velocity;
            p.acceleration = travel.acceleration;
            p.yaw_rate = travel.yaw_rate;
        }
        let mut playback = 1.;
        if p.move_root {
            let motion = self.poses[p.sample].ground_velocity;
            let speed = motion.length();
            if speed > 0.25 && p.velocity.dot(motion) > 0. {
                playback = (p.velocity.dot(motion) / speed.powi(2)).clamp(0.85, 1.15);
            }
        }
        let mut samples = time * HZ * playback;
        let mut jump = None;
        while samples > 0. {
            let weight = samples.min(1. - p.fraction);
            if clip_root {
                let pose = &self.poses[p.sample];
                let delta = pose.root_step * weight;
                let facing = p.yaw - p.fraction * pose.turn_step;
                root_pos += Quat::from_rotation_y(facing) * Vec3::new(delta.x, 0., delta.y);
                p.yaw += pose.turn_step * weight;
            }
            samples -= weight;
            p.fraction += weight;
            if p.fraction >= 1. {
                p.fraction = 0.;
                jump = self.step(p)?.or(jump);
            }
        }
        let span = &self
            .clips
            .iter()
            .find(|(r, _)| r.contains(&p.sample))
            .unwrap()
            .0;
        p.gait_phase = (((p.sample - span.start) as f32 + p.fraction) / span.len().max(1) as f32)
            .rem_euclid(1.0);
        if skip_joints_if_no_cut && jump.is_none() {
            if let Some(active) = &mut p.transition
                && !active.advance(time, p.bones.len())
            {
                p.transition = None;
            }
            return Ok((
                Mat4::from_scale_rotation_translation(
                    scale,
                    Quat::from_rotation_y(p.yaw),
                    root_pos,
                ),
                None,
            ));
        }
        let pose = &self.poses[p.sample];
        let after = &self.poses[(p.sample + 1).min(span.end - 1)];
        let rig = p.rig.as_deref().unwrap_or(&profile::DEFAULT.rig);
        let mut transition = jump.map(|(old, next)| {
            let old = &self.poses[old];
            let old_next = &self.poses[next];
            (
                old,
                old_next,
                InertialState {
                    elapsed: 0.,
                    hip: InertialOffset {
                        value: Vec3::ZERO,
                        velocity: rig.hip_offset((old_next.hip - old.hip) - (after.hip - pose.hip))
                            * HZ,
                    },
                    joints: Vec::with_capacity(p.bones.len()),
                },
            )
        });
        if let Some(active) = &mut p.transition
            && !active.advance(time, p.bones.len())
        {
            p.transition = None;
        }
        let target_hip = p.hip_origin + rig.hip_offset(pose.hip.lerp(after.hip, p.fraction));
        let mut joints = Vec::with_capacity(p.bones.len());
        let decay_rate = crate::config::simulation::animation().inertial_decay_per_s;
        for (i, &bone) in p.bones.iter().enumerate() {
            let prev_trs = previous_local(i, bone)?;
            let previous = prev_trs.rotation;
            let mut translation = prev_trs.translation;
            let target = rig.rotation(i, pose.rotations[i].slerp(after.rotations[i], p.fraction));
            let rotation = if let Some((old, next, blend)) = &mut transition {
                blend.joints.push(InertialOffset {
                    value: rotation_difference(target, previous),
                    velocity: (rotation_difference(
                        rig.rotation(i, old.rotations[i]),
                        rig.rotation(i, next.rotations[i]),
                    ) - rotation_difference(
                        rig.rotation(i, pose.rotations[i]),
                        rig.rotation(i, after.rotations[i]),
                    )) * HZ,
                });
                previous
            } else if let Some(blend) = &p.transition {
                Quat::from_scaled_axis(blend.joints[i].at_with_rate(blend.elapsed, decay_rate))
                    * target
            } else {
                target
            };
            if i == rig.pelvis {
                if let Some((_, _, blend)) = &mut transition {
                    blend.hip.value = translation - target_hip;
                } else {
                    translation = target_hip
                        + p.transition.as_ref().map_or(Vec3::ZERO, |blend| {
                            blend.hip.at_with_rate(blend.elapsed, decay_rate)
                        });
                }
            }
            joints.push(TransformTRS::new(translation, rotation, prev_trs.scale));
        }
        if let Some((_, _, blend)) = transition {
            p.transition = Some(blend);
        }
        Ok((
            Mat4::from_scale_rotation_translation(scale, Quat::from_rotation_y(p.yaw), root_pos),
            Some(joints),
        ))
    }

    /// Data-oriented TRS pose sampling without per-bone matrix polar decompositions.
    /// Also updates `p.gait_phase` (`[0.0, 1.0)`) for UAF `SyncGroupTable` followers.
    pub(super) fn sample_pose_trs(
        &self,
        p: &mut State,
        root: Mat4,
        dt: f32,
        previous_local: impl FnMut(usize, Id) -> Result<TransformTRS>,
    ) -> Result<(Mat4, Vec<TransformTRS>)> {
        let (root_mat, joints) = self.sample_pose_trs_opt(p, root, dt, false, previous_local)?;
        Ok((root_mat, joints.expect("full pose sample")))
    }
}
