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
    engine::{
        Schedule,
        SimulationData::{Component, LocalTransformsById, Resource as SimResource},
        SimulationSystem, SystemAccess, SystemContext, SystemOrder, TransformTargets,
    },
    scene::{Id, PoseLayout, World},
};
use anyhow::{Context, Result, ensure};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};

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
    actor: Id,
    program: Arc<PoseProgram>,
    rig: HumanoidRig,
    layout: PoseLayout,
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
    actors: Vec<CompiledActor>,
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
                Component(UAF_POSE_GRAPH_ACTOR),
                SimResource(PROCEDURAL_REGISTRY),
                LocalTransformsById,
            ],
            writes: &[Component(UAF_POSE_GRAPH_ACTOR), LocalTransformsById],
        }
    }

    fn bound_transforms(&self) -> Option<TransformTargets> {
        let mut targets = TransformTargets::default();
        for actor in &self.actors {
            targets.reads.push(actor.actor);
            targets.reads.extend_from_slice(&actor.rig.ids);
            targets.writes.extend_from_slice(actor.layout.joints());
        }
        Some(targets)
    }

    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        let operators = cx.resource::<ProceduralRegistry>(PROCEDURAL_REGISTRY)?;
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
        let mut scratch = EvalScratch::default();
        for entry in &self.actors {
            let mut state = cx
                .component::<UafPoseGraphActor>(entry.actor, UAF_POSE_GRAPH_ACTOR)?
                .context("missing UAF pose graph actor state")?
                .into_owned();
            state.seconds += f64::from(dt);
            let mover = MoverDataInterface {
                sim_lod: SimLod::Full,
                ..Default::default()
            };
            scratch.sync.clear();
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
                    channels: &[],
                    clips: &[],
                },
            )?;
            let mut pose = RigPose::from_trs(&entry.rig, &mut scratch.pose, |i, _, _| {
                Ok(state.rest_pose[i])
            })?;
            let mut lod_transition = None;
            let mut hooks = NoopHooks;
            execute_evaluation_plan(
                &entry.program,
                &[],
                &scratch.plan.tasks,
                &mut pose,
                &empty_rig,
                entry.rig.hip,
                &mover,
                &state.parameters,
                operators,
                &mut lod_transition,
                &mut scratch.clips,
                dt,
                |_, _| Quat::IDENTITY,
                &mut hooks,
            )?;
            cx.publish_pose(entry.actor, entry.layout.clone(), pose.publish_matrices())?;
            cx.set_bound_state(entry.actor, UAF_POSE_GRAPH_ACTOR, state)?;
        }
        Ok(())
    }
}

/// Register the core [`UafPoseGraphSystem`] when any entity carries [`UAF_POSE_GRAPH_ACTOR`].
pub fn register_pose_graph_actors(world: &World, schedule: &mut Schedule) -> Result<()> {
    let owners = world.entities.component_owners(UAF_POSE_GRAPH_ACTOR);
    if owners.is_empty() {
        return Ok(());
    }
    let mut actors = Vec::with_capacity(owners.len());
    for &actor_id in owners {
        let state = world
            .typed_component::<UafPoseGraphActor>(actor_id, UAF_POSE_GRAPH_ACTOR)?
            .with_context(|| format!("missing UAF pose graph actor {actor_id}"))?;
        ensure!(
            state.joints.len() == state.parents.len()
                && state.joints.len() == state.rest_pose.len()
                && !state.joints.is_empty(),
            "UAF pose graph actor {actor_id} joints/parents/rest_pose length mismatch"
        );
        let graph = world
            .typed_component::<PoseGraph>(state.graph, POSE_GRAPH_ASSET)?
            .with_context(|| format!("missing pose graph asset {}", state.graph))?;
        let program = Arc::new(graph.compile(&[], &[])?);
        validate_operators(world, &program)?;
        let rig = HumanoidRig::simple_hierarchy(state.joints.clone(), state.parents.clone())?;
        let layout = rig.published_joints.clone();
        actors.push(CompiledActor {
            actor: actor_id,
            program,
            rig,
            layout,
        });
    }
    schedule.add_fixed_system(
        crate::engine::FixedDomain::from_movement_config(
            "uaf-pose-graph",
            crate::config::simulation::movement(),
        ),
        Arc::new(UafPoseGraphSystem { actors }),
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
