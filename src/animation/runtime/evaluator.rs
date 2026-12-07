//! Generic UAF two-phase (`IUpdate -> EvaluationPlan -> IEvaluate`) pose-graph evaluator
//! and standalone core [`UafPoseGraphActor`] simulation system.
use crate::{
    animation::{
        EvalTask, FOOT_PLACEMENT, HAND_IK, HumanoidRig, InertialState, InjectedPose, LayerPhases,
        MoverDataInterface, PHYSICAL_LIMBS, PROCEDURAL_REGISTRY, ParameterBag, PoseGraph,
        PoseProgram, ProceduralContext, ProceduralRegistry, RigMap, RigPose, SampleCache, SimLod,
        TransformTRS, UpdateContext, apply_additive_rotations, apply_masked_rotations,
        blend_rotation_layers,
        runtime::pose_graph::{EvalScratch, POSE_GRAPH_ASSET, validate_operators},
    },
    scene::{Id, PoseLayout, Track, TrackValues, World},
    sim::{
        Schedule,
        SimulationData::{ClipTracks, Component, LocalTransformsById, Resource as SimResource},
        SimulationSystem, SystemAccess, SystemContext, SystemOrder, TransformBindings,
        TransformTargets,
    },
};
use anyhow::{Context, Result, ensure};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

/// Component key attaching a standalone UAF [`PoseGraph`] actor to any core engine world.
pub const UAF_POSE_GRAPH_ACTOR: &str = "engine.animation.uaf_actor";

/// Host callbacks supplied by a character rig runtime when executing built-in procedural nodes.
pub trait UafProceduralHooks {
    fn run_physical_limbs(&mut self, pose: &mut RigPose<'_>, dt: f32) -> Result<()>;
    fn run_foot_placement(&mut self, pose: &mut RigPose<'_>, dt: f32);
    fn run_hand_ik(&mut self, pose: &mut RigPose<'_>, dt: f32);
}

/// Summary of which procedural and inertialization tasks executed during [`execute_evaluation_plan`].
#[derive(Clone, Copy, Debug, Default)]
pub struct UafEvalOutcome {
    pub ran_feet: bool,
    pub ran_hand: bool,
    pub ran_limbs: bool,
    pub applied_inertialize: bool,
}

/// Execute a compiled UAF [`EvaluationPlan`](crate::animation::EvaluationPlan) in TRS space,
/// dispatching masked overlays, weighted 1D blend runs, additive layers, inertialization,
/// built-in procedural hooks, and custom [`ProceduralRegistry`] operators.
#[allow(clippy::too_many_arguments)]
pub fn execute_evaluation_plan(
    program: &PoseProgram,
    blend_joints: &[Box<[usize]>],
    tasks: &[EvalTask],
    pose: &mut RigPose<'_>,
    map: &RigMap,
    hip_index: usize,
    mover: &MoverDataInterface,
    params: &ParameterBag,
    operators: Option<&ProceduralRegistry>,
    lod_transition: &mut Option<InertialState>,
    clips_cache: &mut SampleCache,
    dt: f32,
    sample_rotation: impl Fn(usize, usize) -> Quat,
    hooks: &mut impl UafProceduralHooks,
) -> Result<UafEvalOutcome> {
    let nodes = program.procedural_nodes();
    let mut outcome = UafEvalOutcome::default();

    for task in tasks {
        match task {
            EvalTask::MaskedOverlay { source, channels } => {
                apply_masked_rotations(pose, map, source, channels, &sample_rotation);
            }
            EvalTask::BlendRun { blend_slot, layers } => {
                blend_rotation_layers(
                    pose,
                    map,
                    program.blend_layers(*blend_slot),
                    layers,
                    &blend_joints[*blend_slot],
                    clips_cache,
                    &sample_rotation,
                );
            }
            EvalTask::Additive(add_task) => {
                apply_additive_rotations(pose, map, add_task, &sample_rotation);
            }
            EvalTask::Inertialize => {
                if let Some(trans) = lod_transition {
                    if trans.advance(dt, pose.local.len()) {
                        trans.apply(pose.local, hip_index);
                        pose.forward();
                    } else {
                        *lod_transition = None;
                    }
                    outcome.applied_inertialize = true;
                }
            }
            EvalTask::Procedural { node } => match nodes[*node].as_str() {
                PHYSICAL_LIMBS => {
                    outcome.ran_limbs = true;
                    hooks.run_physical_limbs(pose, dt)?;
                }
                FOOT_PLACEMENT => {
                    outcome.ran_feet = true;
                    hooks.run_foot_placement(pose, dt);
                }
                HAND_IK => {
                    outcome.ran_hand = true;
                    hooks.run_hand_ik(pose, dt);
                }
                custom => {
                    let applied = if let Some(registry) = operators {
                        let pctx = ProceduralContext {
                            dt,
                            mover,
                            params,
                            defaults: program.defaults(),
                        };
                        registry.apply(custom, pose, &pctx)?
                    } else {
                        false
                    };
                    ensure!(
                        applied || program.optional_node(*node),
                        "missing required procedural animation node '{custom}'"
                    );
                }
            },
        }
    }

    Ok(outcome)
}

/// Apply C1 inertialized smoothing when an actor promotes between [`SimLod`] tiers
/// (e.g. `Coarse/Medium -> Full`), or advance an in-progress transition if no `Inertialize` task ran.
#[allow(clippy::too_many_arguments)]
pub fn apply_lod_transition(
    lod_transition: &mut Option<InertialState>,
    previous_published_trs: Option<Vec<TransformTRS>>,
    prior_lod_pose: Option<(u64, Arc<[TransformTRS]>)>,
    current_step: u64,
    dt: f32,
    applied_inertialize: bool,
    pose: &mut RigPose<'_>,
    hip_index: usize,
) {
    if let Some(prev_trs) = previous_published_trs {
        *lod_transition = match prior_lod_pose {
            Some((captured_step, prev_prev)) => {
                let age = current_step.saturating_sub(captured_step).max(1) as f32 * dt;
                InertialState::from_pose_cut_c1(&prev_prev, &prev_trs, pose.local, hip_index, age)
            }
            None => InertialState::from_pose_cut(&prev_trs, pose.local, hip_index),
        };
        if let Some(trans) = lod_transition {
            trans.apply(pose.local, hip_index);
            pose.forward();
        }
    } else if !applied_inertialize && let Some(trans) = lod_transition {
        if trans.advance(dt, pose.local.len()) {
            trans.apply(pose.local, hip_index);
            pose.forward();
        } else {
            *lod_transition = None;
        }
    }
}

/// Core ECS component enabling standalone UAF [`PoseGraph`] procedural evaluation on any entity
/// in a core engine world (without depending on `experiments/`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UafPoseGraphActor {
    /// Entity holding the [`PoseGraph`] component under [`POSE_GRAPH_ASSET`].
    pub graph: Id,
    /// Ordered joint entity IDs driven by the pose graph.
    pub joints: Vec<Id>,
    /// Parent joint index per joint (`None` for the root joint).
    pub parents: Vec<Option<usize>>,
    /// Rest local transforms per joint.
    pub rest_pose: Vec<TransformTRS>,
    /// Optional named glTF animation clip entities sampled by clip layers in `graph`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub clips: BTreeMap<String, Id>,
    /// Simulation LOD tier for this actor (`Full`, `Medium`, `Coarse`).
    #[serde(default)]
    pub sim_lod: SimLod,
    /// Persistent C1 inertialization state carried across ticks and LOD/pose transitions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inertial: Option<InertialState>,
    #[serde(default)]
    pub seconds: f64,
    #[serde(default)]
    pub phases: LayerPhases,
    #[serde(default)]
    pub parameters: ParameterBag,
    #[serde(default)]
    pub injections: BTreeMap<String, InjectedPose>,
}

struct CompiledActor {
    graph_id: Id,
    clip_names: Vec<String>,
    clip_ids: Vec<Id>,
    clip_ranges: Vec<(std::ops::Range<usize>, String)>,
    channels: Vec<String>,
    program: Arc<PoseProgram>,
    blend_joints: Vec<Box<[usize]>>,
    rig: HumanoidRig,
    layout: PoseLayout,
}

fn sample_track_rotation(track: &Track, seconds: f32) -> Option<Quat> {
    let TrackValues::Rotation(values) = &track.values else {
        return None;
    };
    if track.times.is_empty() || values.is_empty() {
        return None;
    }
    let last = track.times.len().min(values.len()) - 1;
    let duration = track.times[last];
    let t = if duration > 1e-6 {
        seconds.rem_euclid(duration)
    } else {
        0.0
    };
    if t <= track.times[0] || last == 0 {
        return Some(Quat::from_array(values[0]).normalize());
    }
    let hi = track.times[..=last]
        .partition_point(|&k| k < t)
        .clamp(1, last);
    let lo = hi - 1;
    let span = (track.times[hi] - track.times[lo]).max(1e-6);
    let alpha = ((t - track.times[lo]) / span).clamp(0.0, 1.0);
    let a = Quat::from_array(values[lo]).normalize();
    let b = Quat::from_array(values[hi]).normalize();
    Some(a.slerp(if a.dot(b) < 0.0 { -b } else { b }, alpha))
}

fn compile_actor(
    state: &UafPoseGraphActor,
    graph: &PoseGraph,
    clip_lengths: &[usize],
    clip_names: Vec<String>,
    clip_ids: Vec<Id>,
) -> Result<CompiledActor> {
    ensure!(
        state.joints.len() == state.parents.len()
            && state.joints.len() == state.rest_pose.len()
            && !state.joints.is_empty(),
        "UAF pose graph actor joints/parents/rest_pose length mismatch"
    );
    let channels: Vec<String> = (0..state.joints.len())
        .map(|i| format!("joint_{i}"))
        .collect();
    let mut cursor = 0usize;
    let mut clip_ranges = Vec::with_capacity(clip_names.len());
    for (name, &len) in clip_names.iter().zip(clip_lengths) {
        let count = len.max(1);
        clip_ranges.push((cursor..cursor + count, name.clone()));
        cursor += count;
    }
    let program = Arc::new(graph.compile(&channels, &clip_ranges)?);
    let rig = HumanoidRig::simple_hierarchy(state.joints.clone(), state.parents.clone())?;
    let all_joints: Box<[usize]> = (0..state.joints.len()).collect();
    let blend_slots = program
        .ops
        .iter()
        .filter(|op| matches!(op, crate::animation::Operation::Blend(_)))
        .count();
    let blend_joints = vec![all_joints; blend_slots];
    let layout = rig.published_joints.clone();
    Ok(CompiledActor {
        graph_id: state.graph,
        clip_names,
        clip_ids,
        clip_ranges,
        channels,
        program,
        blend_joints,
        rig,
        layout,
    })
}

fn track_frame_count(tracks: &[Track]) -> usize {
    tracks
        .iter()
        .filter_map(|t| t.times.last().copied())
        .reduce(f32::max)
        .map_or(1, |secs| ((secs * 30.0).round() as usize).max(1))
}

struct NoopHooks;
impl UafProceduralHooks for NoopHooks {
    fn run_physical_limbs(&mut self, _pose: &mut RigPose<'_>, _dt: f32) -> Result<()> {
        Ok(())
    }
    fn run_foot_placement(&mut self, _pose: &mut RigPose<'_>, _dt: f32) {}
    fn run_hand_ik(&mut self, _pose: &mut RigPose<'_>, _dt: f32) {}
}

struct UafPoseGraphSystem {
    compiled: Mutex<BTreeMap<Id, Arc<CompiledActor>>>,
}

impl SimulationSystem for UafPoseGraphSystem {
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder {
            key: Some(UAF_POSE_GRAPH_ACTOR),
            after: &[],
        }
    }

    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Core UAF pose graph",
            reads: &[
                ClipTracks,
                Component(UAF_POSE_GRAPH_ACTOR),
                Component(POSE_GRAPH_ASSET),
                SimResource(PROCEDURAL_REGISTRY),
                LocalTransformsById,
            ],
            writes: &[Component(UAF_POSE_GRAPH_ACTOR), LocalTransformsById],
        }
    }

    fn transform_targets(&self, bindings: &TransformBindings<'_>) -> Result<TransformTargets> {
        let mut targets = TransformTargets::default();
        for &actor in bindings.component_owners(UAF_POSE_GRAPH_ACTOR)? {
            let Some(state) =
                bindings.component::<UafPoseGraphActor>(actor, UAF_POSE_GRAPH_ACTOR)?
            else {
                continue;
            };
            targets.reads.push(actor);
            targets.reads.extend_from_slice(&state.joints);
            targets.writes.extend_from_slice(&state.joints);
        }
        Ok(targets)
    }

    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        let owners = cx.component_owners(UAF_POSE_GRAPH_ACTOR)?;
        if owners.is_empty() {
            return Ok(());
        }
        let operators = cx.resource::<ProceduralRegistry>(PROCEDURAL_REGISTRY)?;
        // Ensure all live/newly-streamed UAF actors have a cached compiled program.
        let mut entries: Vec<(Id, Arc<CompiledActor>)> = Vec::with_capacity(owners.len());
        {
            let mut cache = self.compiled.lock().expect("UAF compiled actor cache");
            for &actor_id in owners {
                let Some(state) =
                    cx.component::<UafPoseGraphActor>(actor_id, UAF_POSE_GRAPH_ACTOR)?
                else {
                    continue;
                };
                let clip_names: Vec<String> = state.clips.keys().cloned().collect();
                let clip_ids: Vec<Id> = state.clips.values().copied().collect();
                let reuse = cache.get(&actor_id).is_some_and(|c| {
                    c.graph_id == state.graph
                        && c.rig.ids == state.joints
                        && c.rig.parents == state.parents
                        && c.clip_names == clip_names
                        && c.clip_ids == clip_ids
                });
                let compiled = if reuse {
                    cache[&actor_id].clone()
                } else {
                    let graph = cx
                        .component::<PoseGraph>(state.graph, POSE_GRAPH_ASSET)?
                        .with_context(|| format!("missing pose graph asset {}", state.graph))?;
                    let clip_lengths: Vec<usize> = clip_ids
                        .iter()
                        .map(|&cid| cx.clip_tracks(cid).map(track_frame_count))
                        .collect::<Result<Vec<_>>>()?;
                    let built = Arc::new(compile_actor(
                        &state,
                        &graph,
                        &clip_lengths,
                        clip_names,
                        clip_ids,
                    )?);
                    cache.insert(actor_id, built.clone());
                    built
                };
                entries.push((actor_id, compiled));
            }
        }

        let empty_rig = RigMap {
            pelvis: 0,
            right_leg: [0; 4],
            left_leg: [0; 4],
            reach_arm: [0; 3],
            secondary_arm: None,
            fingertip_name: String::new(),
            fingertip_offset: Vec3::ZERO,
            palm: crate::animation::PalmMarker {
                offset: Vec3::ZERO,
                fingers: Vec3::Z,
                normal: Vec3::Y,
            },
            basis: Vec::new(),
        };

        // Evaluate all UAF pose-graph actors in parallel.
        let results = cx.filter_map_parallel(&entries, |(actor_id, entry), cx| {
            let mut state = cx
                .component::<UafPoseGraphActor>(*actor_id, UAF_POSE_GRAPH_ACTOR)?
                .context("missing UAF pose graph actor state")?
                .into_owned();
            state.seconds += f64::from(dt);
            let mover = MoverDataInterface {
                sim_lod: state.sim_lod,
                ..Default::default()
            };
            let mut scratch = EvalScratch::default();
            entry.program.update(
                &mut scratch.plan,
                &mut state.phases,
                &UpdateContext {
                    seconds: state.seconds,
                    dt,
                    hz: 30.0,
                    params: &state.parameters,
                    mover: &mover,
                    sync_groups: &scratch.sync,
                    injections: &state.injections,
                    channels: &entry.channels,
                    clips: &entry.clip_ranges,
                },
            )?;
            let clip_tracks: Vec<&[Track]> = entry
                .clip_ids
                .iter()
                .map(|&cid| cx.clip_tracks(cid))
                .collect::<Result<Vec<_>>>()?;
            let mut pose = RigPose::from_trs(&entry.rig, &mut scratch.pose, |i, _, _| {
                Ok(state.rest_pose[i])
            })?;
            let mut hooks = NoopHooks;
            let outcome = execute_evaluation_plan(
                &entry.program,
                &entry.blend_joints,
                &scratch.plan.tasks,
                &mut pose,
                &empty_rig,
                entry.rig.hip,
                &mover,
                &state.parameters,
                operators,
                &mut state.inertial,
                &mut scratch.clips,
                dt,
                |frame_idx, channel_idx| {
                    let Some(clip_idx) = entry
                        .clip_ranges
                        .iter()
                        .position(|(range, _)| range.contains(&frame_idx))
                    else {
                        return Quat::IDENTITY;
                    };
                    let tracks = clip_tracks[clip_idx];
                    let local_frame = frame_idx - entry.clip_ranges[clip_idx].0.start;
                    let t_secs = local_frame as f32 / 30.0;
                    let target_joint = entry
                        .rig
                        .ids
                        .get(channel_idx)
                        .copied()
                        .unwrap_or(entry.rig.ids[entry.rig.hip]);
                    tracks
                        .iter()
                        .find(|tr| tr.target == target_joint)
                        .and_then(|tr| sample_track_rotation(tr, t_secs))
                        .unwrap_or(Quat::IDENTITY)
                },
                &mut hooks,
            )?;
            apply_lod_transition(
                &mut state.inertial,
                None,
                None,
                0,
                dt,
                outcome.applied_inertialize,
                &mut pose,
                entry.rig.hip,
            );
            Ok(Some((
                *actor_id,
                entry.layout.clone(),
                pose.publish_matrices(),
                state,
            )))
        })?;

        for (actor_id, layout, matrices, state) in results {
            cx.publish_pose(actor_id, layout, matrices)?;
            cx.set_bound_state(actor_id, UAF_POSE_GRAPH_ACTOR, state)?;
        }
        Ok(())
    }
}

/// Register the core [`UafPoseGraphSystem`] when any entity (or streamable template) can carry
/// [`UAF_POSE_GRAPH_ACTOR`].
pub fn register_pose_graph_actors(world: &World, schedule: &mut Schedule) -> Result<()> {
    if !world.can_spawn_component(UAF_POSE_GRAPH_ACTOR) {
        return Ok(());
    }
    let owners = world.entities.component_owners(UAF_POSE_GRAPH_ACTOR);
    let mut compiled = BTreeMap::new();
    for &actor_id in owners {
        let state = world
            .typed_component::<UafPoseGraphActor>(actor_id, UAF_POSE_GRAPH_ACTOR)?
            .with_context(|| format!("missing UAF pose graph actor {actor_id}"))?;
        let graph = world
            .typed_component::<PoseGraph>(state.graph, POSE_GRAPH_ASSET)?
            .with_context(|| format!("missing pose graph asset {}", state.graph))?;
        let clip_names: Vec<String> = state.clips.keys().cloned().collect();
        let clip_ids: Vec<Id> = state.clips.values().copied().collect();
        let clip_lengths: Vec<usize> = clip_ids
            .iter()
            .map(|&cid| {
                world
                    .resolve_animation(cid)
                    .map_or(1, |tracks| track_frame_count(tracks))
            })
            .collect();
        let built = Arc::new(compile_actor(
            &state,
            &graph,
            &clip_lengths,
            clip_names,
            clip_ids,
        )?);
        validate_operators(world, &built.program)?;
        compiled.insert(actor_id, built);
    }
    schedule.add_fixed_system(
        crate::sim::FixedDomain::from_movement_config(
            "uaf-pose-graph",
            crate::config::simulation::movement(),
        ),
        Arc::new(UafPoseGraphSystem {
            compiled: Mutex::new(compiled),
        }),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        animation::{BaseTrait, PoseOperator, StackedTrait},
        scene::Entity,
    };
    use glam::Mat4;

    struct OffsetHipOperator;
    impl PoseOperator for OffsetHipOperator {
        fn apply(&self, pose: &mut RigPose<'_>, ctx: &ProceduralContext<'_>) -> Result<()> {
            let lift = ctx.params.float("lift", ctx.defaults).unwrap_or(0.25);
            pose.local[0].translation.y += lift;
            pose.forward();
            Ok(())
        }
    }

    #[test]
    fn core_uaf_pose_graph_actor_evaluates_custom_procedural_operator_without_experiments()
    -> Result<()> {
        let mut world = World::default();
        let mut registry = ProceduralRegistry::default();
        registry.register("test.offset_hip", Arc::new(OffsetHipOperator));
        world
            .simulation_resources
            .insert(PROCEDURAL_REGISTRY, Arc::new(registry));

        let graph_asset = world.spawn(Entity {
            name: "Core procedural UAF graph".into(),
            ..Default::default()
        });
        let graph = PoseGraph {
            parameters: BTreeMap::new(),
            base: BaseTrait::InputPose,
            traits: vec![StackedTrait::Procedural {
                node: "test.offset_hip".into(),
                max_lod: SimLod::Coarse,
            }],
        };
        world.set_typed_component(graph_asset, POSE_GRAPH_ASSET, graph);

        let root = world.spawn(Entity {
            name: "Actor root".into(),
            ..Default::default()
        });
        let hip = world.spawn(Entity {
            name: "Hip joint".into(),
            parent: Some(root),
            local: Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0)),
            ..Default::default()
        });
        let mut parameters = ParameterBag::default();
        parameters.set_float("lift", 0.5)?;
        world.set_typed_component(
            root,
            UAF_POSE_GRAPH_ACTOR,
            UafPoseGraphActor {
                graph: graph_asset,
                joints: vec![hip],
                parents: vec![None],
                rest_pose: vec![TransformTRS::new(
                    Vec3::new(0.0, 1.0, 0.0),
                    Quat::IDENTITY,
                    Vec3::ONE,
                )],
                clips: BTreeMap::new(),
                sim_lod: SimLod::Full,
                inertial: None,
                seconds: 0.0,
                phases: LayerPhases::default(),
                parameters,
                injections: BTreeMap::new(),
            },
        );
        world.validate()?;

        let mut schedule = Schedule::default();
        let mut movement = crate::engine::MovementControls::default();
        crate::engine::assembly::install_simulation(&world, &mut schedule, &mut movement, false)?;
        schedule.bind_transforms(&world)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut running = Arc::new(world);
        schedule.tick(&mut running, 1. / 60., &pool)?;
        assert!(
            (running.entities[&hip].local.w_axis.y - 1.5).abs() < 1e-5,
            "expected custom UAF operator to lift hip from 1.0 to 1.5, got {}",
            running.entities[&hip].local.w_axis.y
        );
        Ok(())
    }
}
