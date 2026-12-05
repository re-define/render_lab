//! General humanoid rig binding and TRS pose construction backed by `crate::animation::rig`.
use super::*;
use std::collections::BTreeMap;

// Most distal fully weighted index-finger vertex in the Silver Wolf asset,
// expressed in IndexFinger3_R_069 bind space (mesh "2", vertex 8702).
#[cfg(test)]
pub(super) const FINGERTIP: Vec3 = Vec3::new(-0.00573349, 0.01938251, 0.00494587);

pub(super) fn bind(w: &World, actor: Id, children: &BTreeMap<Id, Vec<Id>>) -> Result<HumanoidRig> {
    let state = player(w, actor)?;
    let semantics = state.rig.as_deref().unwrap_or(&profile::DEFAULT.rig);
    let marker = w
        .typed_component::<Contact>(actor, SETTING)?
        .and_then(|c| c.finger.clone());
    HumanoidRig::bind(
        &w.entities,
        actor,
        &state.bones,
        semantics,
        marker.as_ref(),
        children,
    )
}

pub(super) fn pose<'a>(
    rig: &'a HumanoidRig,
    cx: &SystemContext<'_>,
    source: &[TransformTRS],
    scratch: &'a mut PoseScratch,
    needs_fk: bool,
) -> Result<RigPose<'a>> {
    let reader = |_: usize, id: Id, slot: Option<usize>| match slot {
        Some(s) => Ok(*source.get(s).context("missing sampled base pose")?),
        None => Ok(TransformTRS::from_mat4(
            cx.local(id)?.context("missing bound contact joint")?,
        )),
    };
    if needs_fk {
        RigPose::from_trs(rig, scratch, reader)
    } else {
        RigPose::from_trs_local_only(rig, scratch, reader)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changed_wrist_bind_axes_preserve_sampled_orientation_and_reach_on_alternate_rig()
    -> Result<()> {
        let source = scene()?;
        let actor = actor(&source).unwrap();
        let mut alternative = source.clone();
        let (spacer, marker) = population::alternate_rig(&mut alternative, actor)?;
        let changed = bind(&alternative, actor, &children_map(&alternative.entities))?;
        let original = bind(&source, actor, &children_map(&source.entities))?;
        let wrist = changed.ids[changed.arm[2]];
        assert_eq!(changed.ids[changed.finger], marker.joint);
        let bank = SilverMatcher::load()?;
        let mut a = player(&source, actor)?.into_owned();
        let mut b = player(&alternative, actor)?.into_owned();
        let rotation = alternative.entities[&spacer]
            .local
            .to_scale_rotation_translation()
            .1;
        assert!(!rotation.abs_diff_eq(Quat::IDENTITY, 1e-3));
        let slot = a.bones.iter().position(|id| *id == wrist).unwrap();
        let sample = bank
            .clips
            .iter()
            .find(|(_, name)| name == "walk_41")
            .unwrap()
            .0
            .start
            + 19;
        a.sample = sample;
        b.sample = sample;
        let (_, left) = bank.sample_pose_trs(&mut a, Mat4::IDENTITY, 0., |_, id| {
            Ok(TransformTRS::from_mat4(source.entities[&id].local))
        })?;
        let (_, right) = bank.sample_pose_trs(&mut b, Mat4::IDENTITY, 0., |_, id| {
            Ok(TransformTRS::from_mat4(alternative.entities[&id].local))
        })?;
        let expected = left[slot].rotation;
        let corrected = right[slot].rotation;
        assert!((rotation * corrected).dot(expected).abs() > 0.99999);
        assert!(corrected.dot(expected).abs() < 0.99);
        assert_eq!(original.ids.len() + 1, changed.ids.len());
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut schedule = Schedule::default();
        install(&alternative, &mut schedule)?;
        let mut world = Arc::new(alternative);
        for _ in 0..720 {
            schedule.tick(&mut world, 1. / 60., &pool)?;
        }
        let c = world.typed_component::<Contact>(actor, SETTING)?.unwrap();
        let transforms = world.transforms()?;
        let tip = transforms[&marker.joint].transform_point3(marker.offset);
        let target = target_point(transforms[&c.target]);
        let miss = tip.distance(target);
        eprintln!("alternate bind-space fingertip distance: {miss:.7} m");
        assert!(miss < 0.001 && c.reach > 0.9);
        Ok(())
    }

    #[test]
    fn binding_rejects_disconnected_semantic_limb_chains() -> Result<()> {
        let mut w = scene()?;
        let actor = actor(&w).unwrap();
        let mut player = player(&w, actor)?.into_owned();
        let mut map = profile::DEFAULT.rig.clone();
        std::mem::swap(&mut map.right_leg[2], &mut map.left_leg[2]);
        player.rig = Some(Arc::new(map));
        w.set_typed_component(actor, PLAYER, player);
        assert!(bind(&w, actor, &children_map(&w.entities)).is_err());
        Ok(())
    }

    #[test]
    fn limb_updates_match_full_forward_kinematics() -> Result<()> {
        let world = scene()?;
        let rig = bind(
            &world,
            actor(&world).unwrap(),
            &children_map(&world.entities),
        )?;
        let mut scratch = PoseScratch::default();
        let mut pose = RigPose::from_trs(&rig, &mut scratch, |_, id, _| {
            Ok(TransformTRS::from_mat4(world.entities[&id].local))
        })?;
        let mut updated = 0;
        for chain in [
            [rig.legs[0][0], rig.legs[0][1], rig.legs[0][2]],
            [rig.legs[1][0], rig.legs[1][1], rig.legs[1][2]],
            rig.arm,
        ] {
            let tip = chain[2];
            pose.solve(
                chain,
                pose.position(tip) + Vec3::new(0.01, 0.02, 0.04),
                Vec3::Z,
                pose.rotation(tip),
            );
            let partial = pose.world.to_vec();
            pose.forward();
            assert_eq!(partial, pose.world);
            updated += chain
                .iter()
                .map(|&i| rig.descendants[i].len())
                .sum::<usize>();
        }
        eprintln!(
            "Both legs and one arm FK matrix updates: {updated} subtree vs {} full",
            9 * rig.ids.len()
        );
        assert!(updated < 9 * rig.ids.len() / 2);
        Ok(())
    }
}

#[cfg(test)]
mod evaluation_tests;
