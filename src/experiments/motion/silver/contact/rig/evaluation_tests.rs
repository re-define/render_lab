use super::*;
use crate::animation::{
    EvalTask, EvaluationPlan, LayerPhases, LayerSource, MoverDataInterface, Operation,
    ParameterBag, PoseGraph, RotationLayer, SampleCache, StackedTrait, SyncGroupTable,
    UpdateContext, blend_rotation_layers,
};

fn setup(two_layers: bool) -> Result<(World, Stage, SilverMatcher)> {
    let mut w = scene()?;
    let actor = actor(&w).unwrap();
    pose_graph::command(&mut w, actor, "upper")?;
    if two_layers {
        let asset = w
            .typed_component::<Contact>(actor, SETTING)?
            .unwrap()
            .graph
            .unwrap();
        let mut graph = w
            .typed_component::<PoseGraph>(asset, pose_graph::ASSET)?
            .unwrap()
            .into_owned();
        let mut second = graph.traits[0].clone();
        if let StackedTrait::MaskedOverlay {
            clip,
            speed,
            weight,
            window,
            ..
        } = &mut second
        {
            *clip = "walk_41".into();
            *speed = 0.8;
            *weight = 0.35;
            *window = Some([0., 0.2, 0.7, 1.]);
        }
        graph.traits.insert(1, second);
        w.set_typed_component(asset, pose_graph::ASSET, graph);
    }
    let s = bind_actor(&w, actor, &children_map(&w.entities))?;
    Ok((w, s, SilverMatcher::load()?))
}

// Independent scalar reference: sample and propagate the complete TRS pose after every layer.
fn reference(
    layers: &[RotationLayer],
    bank: &SilverMatcher,
    s: &Stage,
    pose: &mut RigPose<'_>,
    t: f64,
) {
    let map = s.binding.rig.as_deref().unwrap_or(&profile::DEFAULT.rig);
    for layer in layers {
        let envelope = layer.envelope(t);
        if envelope == 0. {
            continue;
        }
        let LayerSource::Clip { frames, speed } = &layer.source else {
            unreachable!()
        };
        let phase = (t * f64::from(HZ) * f64::from(*speed)).rem_euclid(frames.len() as f64);
        let i = phase.floor() as usize;
        let a = &bank.poses[frames.start + i];
        let b = &bank.poses[frames.start + (i + 1) % frames.len()];
        for &(channel, weight) in &layer.channels {
            let bone = s.rig.corrected[s.rig.source_slots[channel]];
            let sampled = a.rotations[channel].slerp(b.rotations[channel], phase.fract() as f32);
            pose.local[bone].rotation = pose.local[bone]
                .rotation
                .slerp(map.rotation(channel, sampled), weight * envelope)
                .normalize();
        }
        pose.forward();
    }
}

fn study(two_layers: bool) -> Result<()> {
    let (w, s, bank) = setup(two_layers)?;
    let r = &s.rig;
    let map = s.binding.rig.as_deref().unwrap_or(&profile::DEFAULT.rig);
    let Operation::Blend(layers) = &s.program.operations()[0] else {
        unreachable!()
    };
    assert_eq!(layers.len(), if two_layers { 2 } else { 1 });
    if two_layers {
        for (layer, name) in layers.iter().zip(["run_41", "walk_41"]) {
            let LayerSource::Clip { frames, .. } = &layer.source else {
                unreachable!()
            };
            assert_eq!(
                frames,
                &bank.clips.iter().find(|(_, id)| id == name).unwrap().0
            );
        }
    }
    assert_eq!(s.blend_joints.len(), 1);
    let base_trs: Vec<_> = r
        .ids
        .iter()
        .map(|id| TransformTRS::from_mat4(w.entities[id].local))
        .collect();
    let mut scratch = PoseScratch::default();
    let mut pose = RigPose::from_trs(r, &mut scratch, |i, _, _| Ok(base_trs[i]))?;
    let start_world_trs = pose.world_trs.to_vec();
    let start_world = pose.world.to_vec();
    let affected = &s.blend_joints[0];
    assert!(affected.len() < r.ids.len());
    let mut cache = SampleCache::default();
    let mut plan = EvaluationPlan::default();
    let params = ParameterBag::default();
    let mover = MoverDataInterface::default();
    let sync = SyncGroupTable::default();
    let injections = BTreeMap::new();
    for t in [0., 0.11, 0.11, 0.2, 0.71, 1., 4.33, 12.502] {
        pose.local.copy_from_slice(&base_trs);
        pose.world_trs.copy_from_slice(&start_world_trs);
        pose.world.copy_from_slice(&start_world);
        reference(layers, &bank, &s, &mut pose, t);
        let expected = (pose.local.to_vec(), pose.world.to_vec());

        pose.local.copy_from_slice(&base_trs);
        pose.world_trs.copy_from_slice(&start_world_trs);
        pose.world.copy_from_slice(&start_world);
        s.program.update(
            &mut plan,
            &mut LayerPhases::default(),
            &UpdateContext {
                seconds: t,
                dt: 0.,
                hz: HZ,
                params: &params,
                mover: &mover,
                sync_groups: &sync,
                injections: &injections,
                channels: &bank.channels,
                clips: &bank.clips,
            },
        )?;
        if let Some(EvalTask::BlendRun {
            blend_slot,
            layers: resolved_layers,
        }) = plan.tasks.first()
        {
            blend_rotation_layers(
                &mut pose,
                map,
                layers,
                resolved_layers,
                &s.blend_joints[*blend_slot],
                &mut cache,
                |frame, ch| bank.poses[frame].rotations[ch],
            );
        }
        assert_eq!(&*pose.local, expected.0);
        assert_eq!(&*pose.world, expected.1);
    }
    Ok(())
}

#[test]
fn fused_local_layers_and_sparse_fk_match_full_fk_at_each_boundary() -> Result<()> {
    study(false)?;
    study(true)
}
