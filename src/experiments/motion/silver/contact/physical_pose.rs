use super::*;
use crate::physics::{
    SupportFace,
    articulation::{LimbDrive, LimbEnv, LimbIsland, TorsoCapsule},
};

/// Partial physical animation. The fixed root of each island follows its animation
/// socket, so this layer does not compete with the controller for root ownership.
/// Preserves longitudinal bone twist and collides against the character's torso capsule
/// and nearby solid obstacles.
#[derive(Clone, Default, Serialize, Deserialize)]
pub(super) struct PhysicalPose {
    weight: f32,
    limbs: Option<[LimbIsland; 3]>,
    #[serde(default, skip_serializing_if = "default_drives")]
    drives: [LimbDrive; 3],
}

mod controls;

fn default_drives(drives: &[LimbDrive; 3]) -> bool {
    *drives == [LimbDrive::default(); 3]
}

impl PhysicalPose {
    pub fn active(&self) -> bool {
        self.weight > 0.
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (0.0..=1.0).contains(&self.weight),
            "invalid physical pose weight"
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
        let torso = TorsoCapsule {
            base: hip_pos + up * 0.06,
            top: hip_pos + up * 0.36,
            radius: 0.075,
        };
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
                torso: (i == 0).then_some(torso),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elbow_profile_limits_the_published_skeleton_and_resumes_after_reload() -> Result<()> {
        let w = scene()?;
        let id = actor(&w).unwrap();
        let rig = rig::bind(&w, id, &children_map(&w.entities))?;
        let joints = rig.arm.map(|index| rig.ids[index]);
        let configure = |mut w: World, limited: bool| -> Result<_> {
            let mut c = w
                .typed_component::<Contact>(id, SETTING)?
                .unwrap()
                .into_owned();
            c.auto_walk = false;
            c.foot_ik = false;
            c.hand_ik = false;
            if limited {
                PhysicalPose::edit(&mut c.physical_pose, "arm", &["limit", "80", "90"])?;
                PhysicalPose::edit(&mut c.physical_pose, "arm", &["drive", "0.008", "5"])?;
                PhysicalPose::configure(&mut c.physical_pose, "off")?;
                assert!(!c.physical_pose.as_ref().unwrap().active());
            }
            PhysicalPose::configure(&mut c.physical_pose, "on")?;
            w.set_typed_component(id, SETTING, c);
            let mut schedule = Schedule::default();
            install(&w, &mut schedule)?;
            Ok((Arc::new(w), schedule))
        };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let (mut control, mut a) = configure(w.clone(), false)?;
        let (mut driven, mut b) = configure(w, true)?;
        let angle = |w: &World| -> Result<f32> {
            let m = w.transforms()?;
            let [a, b, c] = joints.map(|id| m[&id].w_axis.truncate());
            Ok((b - a).angle_between(c - b).to_degrees())
        };
        let mut ranges = [(180.0f32, 0.0f32); 2];
        for _ in 0..90 {
            a.tick(&mut control, 1. / 60., &pool)?;
            b.tick(&mut driven, 1. / 60., &pool)?;
            for (range, deg) in ranges.iter_mut().zip([angle(&control)?, angle(&driven)?]) {
                range.0 = range.0.min(deg);
                range.1 = range.1.max(deg);
            }
            assert_eq!(control.entities[&id].local, driven.entities[&id].local);
        }
        assert!(ranges[0].0 < 75. || ranges[0].1 > 95.);
        assert!(ranges[1].0 >= 79. && ranges[1].1 <= 91., "{ranges:?}");
        let c = driven.typed_component::<Contact>(id, SETTING)?.unwrap();
        let profile = c.physical_pose.as_ref().unwrap();
        assert_eq!(profile.drives[1..], [LimbDrive::default(); 2]);
        let mut edited = c.physical_pose.clone();
        assert!(PhysicalPose::edit(&mut edited, "arm", &["limit", "90", "30"]).is_err());
        assert!(Arc::ptr_eq(profile, edited.as_ref().unwrap()));
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("constrained.json");
        driven.save(&file)?;
        let mut restored = World::load(&file)?;
        crate::experiments::SceneConfiguration::restore(&mut restored)?;
        let mut replay = Schedule::default();
        install(&restored, &mut replay)?;
        replay.restore_clocks(&restored)?;
        let mut restored = Arc::new(restored);
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
        for _ in 0..12 {
            b.tick(&mut driven, 1. / 60., &pool)?;
            replay.tick(&mut restored, 1. / 60., &one)?;
            for j in joints {
                assert!(
                    driven.entities[&j]
                        .local
                        .abs_diff_eq(restored.entities[&j].local, 1e-5)
                );
            }
        }
        Ok(())
    }
}
