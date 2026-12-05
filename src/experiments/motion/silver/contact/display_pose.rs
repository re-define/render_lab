//! Post-physics UAF `IUpdate` + `IEvaluate` display pose graph evaluation on `character_clock()`.
use super::{
    ik::{place_feet, reach_hand},
    stage::local_mat,
    *,
};
use crate::{
    animation::{
        EvalTask, FOOT_PLACEMENT, HAND_IK, InertialState, MoverDataInterface, PHYSICAL_LIMBS,
        PROCEDURAL_REGISTRY, ProceduralContext, ProceduralRegistry, SIM_LOD_CONFIG, SimLod,
        SimLodConfig, TransformTRS, UpdateContext, apply_additive_rotations,
        apply_masked_rotations, blend_rotation_layers,
    },
    engine::SimulationData::{Component, LocalTransformsById, Resource as SimResource},
    physics::{BoxSurface, CHARACTER_COLLISION, CollisionWorld, collision::Bounds},
};

pub(super) fn register(systems: &mut CharacterSystems, bank: Arc<SilverMatcher>) {
    systems.register(move |actors| DisplayPose {
        actors: actors.values().cloned().collect(),
        bank: bank.clone(),
    });
}

struct DisplayPose {
    actors: Vec<Arc<Stage>>,
    bank: Arc<SilverMatcher>,
}

struct EvalEnv<'a> {
    bank: &'a SilverMatcher,
    lod_cfg: Option<SimLodConfig>,
    query: Option<&'a CollisionWorld>,
    operators: Option<&'a ProceduralRegistry>,
}

impl SimulationSystem for DisplayPose {
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder {
            key: Some(SETTING),
            after: &[CHARACTER_BODY],
        }
    }

    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Character display pose graph",
            reads: &[
                Component(crate::animation::playback::ragdoll::OWNER),
                Component(SETTING),
                Component(PLAYER),
                Component(CHARACTER_BODY),
                Component(RESOLVED),
                SimResource(SIM_LOD_CONFIG),
                SimResource(CHARACTER_COLLISION),
                SimResource(PROCEDURAL_REGISTRY),
                LocalTransformsById,
            ],
            writes: &[Component(SETTING), LocalTransformsById],
        }
    }

    fn bound_transforms(&self) -> Option<TransformTargets> {
        let mut targets = TransformTargets::default();
        for s in &self.actors {
            targets.reads.extend_from_slice(&s.rig.ids);
            targets.reads.extend_from_slice(&s.ancestors);
            if let Some(rail) = &s.rail {
                targets.reads.extend(rail.reads());
            }
            targets.reads.extend(s.target.reads());
            targets
                .writes
                .extend_from_slice(s.rig.published_joints.joints());
        }
        Some(targets)
    }

    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        let env = EvalEnv {
            bank: &self.bank,
            lod_cfg: cx.resource::<SimLodConfig>(SIM_LOD_CONFIG)?.copied(),
            query: cx.resource::<CollisionWorld>(CHARACTER_COLLISION)?,
            operators: cx.resource::<ProceduralRegistry>(PROCEDURAL_REGISTRY)?,
        };
        cx.for_each_parallel_init(
            &self.actors,
            pose_graph::Scratch::default,
            |scratch, s, cx| {
                if !cx.region_contact_ready(s.actor)
                    || cx
                        .component::<Id>(s.actor, crate::animation::playback::ragdoll::OWNER)?
                        .is_some()
                {
                    return Ok(());
                }
                evaluate_pose(s, cx, dt, &env, scratch)
            },
        )
    }
}

fn evaluate_pose(
    s: &Stage,
    cx: &mut SystemContext<'_>,
    dt: f32,
    env: &EvalEnv<'_>,
    scratch: &mut pose_graph::Scratch,
) -> Result<()> {
    #[cfg(test)]
    let _timer = crate::cpu_probe::time("Display evaluate_pose");
    let bank = env.bank;
    let r = &s.rig;
    let mut c = s.state(cx)?;
    let p = cx
        .component::<State>(s.actor, PLAYER)?
        .context("missing motion player")?;
    let body = cx
        .component::<CharacterBody>(s.actor, CHARACTER_BODY)?
        .context("missing character body")?;
    let solved = cx
        .component::<ResolvedMotion>(s.actor, RESOLVED)?
        .context("missing resolved motion for pose feedback")?;
    traversal::apply_motion_events(&mut c, &solved.events, body.flight_time, dt);

    let parent_world = s.parent_world(cx)?;
    let world_pos = parent_world.transform_point3(solved.root_local.w_axis.truncate());
    let lod = env
        .lod_cfg
        .map_or(SimLod::Full, |cfg| cfg.classify(s.actor, world_pos));
    let promoted = lod < c.active_lod;
    let previous_published_trs: Option<Vec<TransformTRS>> = promoted
        .then(|| {
            r.ids
                .iter()
                .map(|&id| local_mat(cx, id).map(TransformTRS::from_mat4))
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    let prior_lod_pose = c.prev_lod_pose.take();
    c.active_lod = lod;

    if s.program.uses_clips() {
        c.graph_seconds += f64::from(dt);
    }

    // Coarse LOD throttles skeletal publish to 30 Hz while keeping root motion at 60 Hz.
    if lod == SimLod::Coarse {
        c.coarse_parity = !c.coarse_parity;
        if c.coarse_parity && !c.source.is_empty() {
            if let Some((age, prev)) = prior_lod_pose {
                c.prev_lod_pose = Some((age + dt, prev));
            }
            cx.set_bound_state(s.actor, SETTING, c)?;
            return Ok(());
        }
    } else {
        c.coarse_parity = false;
    }

    let mut pose = rig::pose(r, cx, &c.source, &mut scratch.pose)?;
    if let (Some(binding), Some(play)) = (&s.action_rig, c.play) {
        binding.apply(&mut pose, c.section, play);
    }
    let rail_contact =
        if let (traversal::Section::Rail, Some(play), Some(rail)) = (c.section, c.play, &s.rail) {
            Some((play, rail.relative(|id| local_mat(cx, id))?))
        } else {
            None
        };
    c.palm_load = rail_contact.map_or(0., |(play, rail)| {
        traversal::grip_load(r, &pose, play, rail)
    });
    let target = target_point(s.target.relative(|id| local_mat(cx, id))?);

    // 1. Populate UAF MoverDataInterface & SyncGroupTable.
    let facing = TransformTRS::from_mat4(solved.root_local)
        .rotation
        .conjugate();
    let local_vel = facing * (solved.velocity - solved.support_velocity);
    let planar_vel = Vec2::new(local_vel.x, local_vel.z);
    let mover = MoverDataInterface {
        planar_velocity: planar_vel,
        planar_speed: planar_vel.length(),
        yaw_rate: p.yaw_rate,
        grounded: solved.support.is_some(),
        landing_impulse: body.landing_impulse,
        gravity: solved.gravity,
        blocking_normal: solved.blocking_normal,
        surfaces: solved.surfaces.clone(),
        sim_lod: lod,
    };
    scratch.sync.clear();
    scratch.sync.set_leader_phase("locomotion", p.gait_phase);

    // 2. UAF `IUpdate` phase -> `EvaluationPlan`.
    s.program.update(
        &mut scratch.plan,
        &mut c.graph_phases,
        &UpdateContext {
            seconds: c.graph_seconds,
            dt,
            hz: HZ,
            params: &c.parameters,
            mover: &mover,
            sync_groups: &scratch.sync,
            injections: &c.injections,
            channels: &bank.channels,
            clips: &bank.clips,
        },
    )?;

    let nodes = s.program.procedural_nodes();
    // Gather nearby solid obstacles only when physical limbs will actually run.
    scratch.solid_boxes.clear();
    if scratch
        .plan
        .tasks
        .iter()
        .any(|t| matches!(t, EvalTask::Procedural { node } if nodes[*node] == PHYSICAL_LIMBS))
        && c.physical_pose.as_ref().is_some_and(|l| l.active())
        && let Some(q) = env.query
    {
        let root_p = solved.root_local.w_axis.truncate();
        let area = Bounds {
            lo: root_p - Vec3::new(0.9, 0.2, 0.9),
            hi: root_p + Vec3::new(0.9, body.capsule.height + 0.3, 0.9),
        };
        for cand in q.near(s.actor, body.capsule, area) {
            if cand.surface == BoxSurface::Solid {
                scratch.solid_boxes.push(cand.transform);
            }
        }
    }

    let map = s.binding.rig.as_deref().unwrap_or(&profile::DEFAULT.rig);

    // 3. UAF `IEvaluate` phase: execute compiled bytecode tasks in TRS space.
    let mut ran_feet = false;
    let mut ran_hand = false;
    let mut ran_limbs = false;
    let mut applied_inertialize = false;

    for task in &scratch.plan.tasks {
        match task {
            EvalTask::MaskedOverlay { source, channels } => {
                apply_masked_rotations(&mut pose, map, source, channels, |frame, ch| {
                    bank.poses[frame].rotations[ch]
                });
            }
            EvalTask::BlendRun { blend_slot, layers } => {
                blend_rotation_layers(
                    &mut pose,
                    map,
                    s.program.blend_layers(*blend_slot),
                    layers,
                    &s.blend_joints[*blend_slot],
                    &mut scratch.clips,
                    |frame, ch| bank.poses[frame].rotations[ch],
                );
            }
            EvalTask::Additive(add_task) => {
                apply_additive_rotations(&mut pose, map, add_task, |frame, ch| {
                    bank.poses[frame].rotations[ch]
                });
            }
            EvalTask::Inertialize => {
                if let Some(trans) = &mut c.lod_transition {
                    if trans.advance(dt, pose.local.len()) {
                        trans.apply(pose.local, r.hip);
                        pose.forward();
                    } else {
                        c.lod_transition = None;
                    }
                    applied_inertialize = true;
                }
            }
            EvalTask::Procedural { node } => match nodes[*node].as_str() {
                PHYSICAL_LIMBS => {
                    ran_limbs = true;
                    if let Some(layer) = &mut c.physical_pose
                        && layer.active()
                    {
                        Arc::make_mut(layer).apply(
                            r,
                            &mut pose,
                            solved.gravity,
                            &solved.surfaces,
                            &scratch.solid_boxes,
                            dt,
                        )?;
                    }
                }
                FOOT_PLACEMENT => {
                    ran_feet = true;
                    place_feet(r, &mut c, &mut pose, &mover, dt);
                }
                HAND_IK => {
                    ran_hand = true;
                    reach_hand(r, &mut c, &mut pose, rail_contact, target, dt);
                }
                custom => {
                    let applied = if let Some(registry) = env.operators {
                        let pctx = ProceduralContext {
                            dt,
                            mover: &mover,
                            params: &c.parameters,
                            defaults: s.program.defaults(),
                        };
                        registry.apply(custom, &mut pose, &pctx)?
                    } else {
                        false
                    };
                    anyhow::ensure!(
                        applied || s.program.optional_node(*node),
                        "missing required procedural animation node '{custom}'"
                    );
                }
            },
        }
    }

    if !ran_feet {
        c.feet = Default::default();
        c.pelvis = 0.;
    }
    if !ran_hand {
        c.reach = 0.;
    }
    if !ran_limbs && let Some(layer) = &mut c.physical_pose {
        Arc::make_mut(layer).reset();
    }

    // Smooth LOD promotion (`Coarse/Medium -> Full`) with C1 Inertialization using the outgoing
    // pose velocity captured while below `Full` LOD.
    if let Some(prev_trs) = previous_published_trs {
        c.lod_transition = match prior_lod_pose {
            Some((age, prev_prev)) => {
                InertialState::from_pose_cut_c1(&prev_prev, &prev_trs, pose.local, r.hip, age)
            }
            None => InertialState::from_pose_cut(&prev_trs, pose.local, r.hip),
        };
        if let Some(trans) = &c.lod_transition {
            trans.apply(pose.local, r.hip);
            pose.forward();
        }
    } else if !applied_inertialize && let Some(trans) = &mut c.lod_transition {
        if trans.advance(dt, pose.local.len()) {
            trans.apply(pose.local, r.hip);
            pose.forward();
        } else {
            c.lod_transition = None;
        }
    }

    // Retain the previous pose only while below Full LOD so promotion has a real velocity sample
    // without allocating on Full-LOD actors.
    if lod != SimLod::Full {
        c.prev_lod_pose = Some((dt, Arc::from(pose.local.to_vec())));
    }

    c.error_m = pose.world[r.finger]
        .transform_point3(r.fingertip)
        .distance(target);
    cx.publish_pose(s.actor, r.published_joints.clone(), pose.publish_matrices())?;
    cx.set_bound_state(s.actor, SETTING, c)
}
