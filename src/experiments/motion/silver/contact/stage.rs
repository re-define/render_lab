//! Pre-physics character locomotion intent (`Prepare` stage) on `character_clock()`.
use super::*;
use crate::{
    animation::{SIM_LOD_CONFIG, SimLod, SimLodConfig},
    engine::SimulationData::{Component, LocalTransformsById, Resource as SimResource},
    physics::{CROWD_SNAPSHOT, CrowdSnapshot},
};
use traversal::SteerContext;

pub(super) fn register_motion(systems: &mut CharacterSystems, bank: Arc<SilverMatcher>) {
    systems.register(move |actors| Prepare {
        actors: actors.values().cloned().collect(),
        bank: bank.clone(),
    });
}

struct Prepare {
    actors: Vec<Arc<Stage>>,
    bank: Arc<SilverMatcher>,
}

impl Stage {
    pub(super) fn parent_world(&self, cx: &SystemContext<'_>) -> Result<Mat4> {
        let mut m = Mat4::IDENTITY;
        for &anc in &self.ancestors {
            m = local_mat(cx, anc)? * m;
        }
        Ok(m)
    }
}

pub(super) fn local_mat(cx: &SystemContext<'_>, id: Id) -> Result<Mat4> {
    cx.local(id)?.context("missing contact transform")
}

impl SimulationSystem for Prepare {
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder {
            key: Some(PLAYER),
            after: &[],
        }
    }

    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Locomotion and traversal intent",
            reads: &[
                Component(crate::animation::playback::ragdoll::OWNER),
                Component(SETTING),
                Component(PLAYER),
                Component(RESOLVED),
                Component(MOTION_POLICY),
                SimResource(CROWD_SNAPSHOT),
                SimResource(SIM_LOD_CONFIG),
                LocalTransformsById,
            ],
            writes: &[Component(SETTING), Component(PLAYER), Component(PROPOSED)],
        }
    }

    fn bound_transforms(&self) -> Option<TransformTargets> {
        let mut targets = TransformTargets::default();
        for stage in &self.actors {
            targets.reads.push(stage.actor);
            targets.reads.extend_from_slice(&stage.ancestors);
            targets.reads.extend(stage.target.reads());
            if let Some(rail) = &stage.rail {
                targets.reads.extend(rail.reads());
            }
            targets.reads.extend_from_slice(&stage.rig.ids);
        }
        Some(targets)
    }

    fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
        let crowd = cx.resource::<CrowdSnapshot>(CROWD_SNAPSHOT)?;
        let lod_cfg = cx.resource::<SimLodConfig>(SIM_LOD_CONFIG)?.copied();
        cx.for_each_parallel_init(&self.actors, PoseScratch::default, |pose_scratch, s, cx| {
            let id = s.actor;
            if !cx.region_contact_ready(id)
                || cx
                    .component::<Id>(id, crate::animation::playback::ragdoll::OWNER)?
                    .is_some()
            {
                return Ok(());
            }
            let mut p = cx
                .component::<State>(id, PLAYER)?
                .context("missing motion controller")?
                .into_owned();
            let c_ref = cx
                .component::<Contact>(id, SETTING)?
                .context("missing contact state")?;
            let inherited_velocity = p.standalone_velocity.take();
            let binding_changed = inherited_velocity.is_some()
                || c_ref
                    .source_binding
                    .as_ref()
                    .is_some_and(|old| !Arc::ptr_eq(old, &s.binding) && **old != *s.binding);
            let root = local_mat(cx, id)?;
            let parent_world = s.parent_world(cx)?;
            let world_pos = parent_world.transform_point3(root.w_axis.truncate());
            let lod = lod_cfg.map_or(SimLod::Full, |cfg| cfg.classify(id, world_pos));
            p.search_stride = match lod {
                SimLod::Full => 1,
                SimLod::Medium => 2,
                SimLod::Coarse => 4,
            };

            let previous = cx.component::<ResolvedMotion>(id, RESOLVED)?;
            if let Some(solved) = previous
                .as_deref()
                .filter(|m| !binding_changed && m.root_local.abs_diff_eq(root, 1e-4))
            {
                let baked = self
                    .bank
                    .poses
                    .get(p.sample)
                    .map_or([false; 2], |pose| pose.planted);
                let grounded = solved.support.is_some();
                let planted = std::array::from_fn(|i| {
                    let locked = c_ref.feet[i].anchor.is_some() && !c_ref.feet[i].releasing;
                    if c_ref.source.is_empty() {
                        grounded && baked[i]
                    } else {
                        locked || (grounded && baked[i] && c_ref.feet[i].weight > 0.)
                    }
                });
                p.observe_motion(
                    root,
                    solved.velocity,
                    solved.support_velocity,
                    solved.blocking_normal,
                    planted,
                );
            } else {
                p.observed = None;
            }
            let policy = cx.motion_policy(id, MotionPolicy::DYNAMIC)?;
            let next_step = previous.as_deref().map_or(1, |m| m.step + 1);
            let skip_joints = lod == SimLod::Coarse
                && c_ref.active_lod == SimLod::Coarse
                && c_ref.play.is_none()
                && !c_ref.source.is_empty()
                && ((next_step ^ id) & 1 == 1);

            // Fast path for skipped Coarse-LOD patrollers (Promenade + SpringBridge): avoid
            // cloning `Contact`, sampling 21 joint rotations, cloning `c.source`, or committing
            // `SETTING` unless a waypoint changed or a motion-matching cut fired.
            if skip_joints
                && !binding_changed
                && c_ref.source_binding.is_some()
                && c_ref.course.is_none()
                && c_ref.palm_load == 0.
                && policy.physics == PhysicsParticipation::Simulated
            {
                p.world_drive = None;
                if let Some(new_wp) = traversal::steer_patrol_readonly(
                    &c_ref,
                    &mut p,
                    &SteerContext {
                        actor_id: id,
                        root: root.w_axis.truncate(),
                        parent_world,
                        crowd,
                        target: Vec3::ZERO,
                        rail: None,
                        dt,
                    },
                ) {
                    let (proposed_root, maybe_trs) = self.bank.sample_pose_trs_opt(
                        &mut p,
                        root,
                        dt,
                        true,
                        |i, bone| match c_ref.source.get(s.rig.source_slots[i]) {
                            Some(previous) => Ok(*previous),
                            None => Ok(TransformTRS::from_mat4(local_mat(cx, bone)?)),
                        },
                    )?;
                    let proposal = ProposedMotion::next(
                        previous.as_deref(),
                        RootMotionRequest::new(proposed_root)?,
                        inherited_velocity,
                        None,
                    )?;
                    cx.set_bound_state(id, PROPOSED, proposal)?;
                    if new_wp.is_some() || maybe_trs.is_some() {
                        let mut c = c_ref.into_owned();
                        if let Some(wp) = new_wp {
                            c.patrol_waypoint = Some(wp);
                        }
                        if let Some(base_trs) = maybe_trs {
                            let source = Arc::make_mut(&mut c.source);
                            source.resize(base_trs.len(), TransformTRS::IDENTITY);
                            for (&slot, joint) in s.rig.source_slots.iter().zip(base_trs) {
                                source[slot] = joint;
                            }
                        }
                        cx.set_bound_state(id, SETTING, c)?;
                    }
                    return cx.set_bound_state(id, PLAYER, p);
                }
            }

            let mut c = c_ref.into_owned();
            if inherited_velocity.is_some() {
                c.play = None;
            }
            if binding_changed {
                c.source = Default::default();
                c.feet = Default::default();
                if let Some(layer) = &mut c.physical_pose {
                    Arc::make_mut(layer).reset();
                }
                c.lod_transition = None;
                c.prev_lod_pose = None;
                c.graph_phases.clear();
                (c.pelvis, c.reach, c.palm_load) = (0., 0., 0.);
                p.transition = None;
                p.search_in = 0;
            }
            c.source_binding = Some(s.binding.clone());
            let rail_relative = s
                .rail
                .as_ref()
                .map(|r| r.relative(|id| local_mat(cx, id)))
                .transpose()?;
            if policy.physics != PhysicsParticipation::Simulated {
                c.play = None;
            } else if c.auto_walk || c.play.is_some() {
                p.world_drive = None;
                let target = if c.patrol_waypoint.is_some() {
                    Vec3::ZERO
                } else {
                    target_point(s.target.relative(|id| local_mat(cx, id))?)
                };
                traversal::steer(
                    &mut c,
                    &mut p,
                    &SteerContext {
                        actor_id: id,
                        root: root.w_axis.truncate(),
                        parent_world,
                        crowd,
                        target,
                        rail: rail_relative,
                        dt,
                    },
                );
            }
            let actual_root = root;
            let (mut root, maybe_trs) = self.bank.sample_pose_trs_opt(
                &mut p,
                root,
                dt,
                skip_joints && c.play.is_none(),
                |i, bone| match c.source.get(s.rig.source_slots[i]) {
                    Some(previous) => Ok(*previous),
                    None => Ok(TransformTRS::from_mat4(local_mat(cx, bone)?)),
                },
            )?;
            if let Some(base_trs) = maybe_trs {
                let source = Arc::make_mut(&mut c.source);
                source.resize(base_trs.len(), TransformTRS::IDENTITY);
                for (&slot, joint) in s.rig.source_slots.iter().zip(base_trs) {
                    source[slot] = joint;
                }
            }
            if let Some(play) = c.play {
                root.w_axis = c.section.ground_goal(play).extend(1.);
            }

            // Zero-tick-lag rail palm support: evaluate authored vault pose on the current substep
            // using the character's simulated airborne height (`actual_root.y` + ballistic step).
            c.palm_load = if let (traversal::Section::Rail, Some(play), Some(rail_mat)) =
                (c.section, c.play, rail_relative)
            {
                let mut vault_root = root;
                vault_root.w_axis.y = match previous.as_deref() {
                    // Ballistic prediction with the solver's own gravity (parent frame).
                    Some(m) if m.support.is_none() => {
                        actual_root.w_axis.y + m.velocity.y * dt + 0.5 * m.gravity.y * dt * dt
                    }
                    _ => actual_root.w_axis.y,
                };
                let mut pre_pose = RigPose::from_trs(&s.rig, pose_scratch, |j, id, slot| {
                    if j == 0 {
                        Ok(TransformTRS::from_mat4(vault_root))
                    } else {
                        match slot {
                            Some(k) => Ok(c.source[k]),
                            None => Ok(TransformTRS::from_mat4(local_mat(cx, id)?)),
                        }
                    }
                })?;
                if let Some(binding) = &s.action_rig {
                    binding.apply(&mut pre_pose, c.section, play);
                }
                traversal::grip_load(&s.rig, &pre_pose, play, rail_mat)
            } else {
                0.
            };

            let grip = s
                .rail
                .as_ref()
                .filter(|_| {
                    c.section == traversal::Section::Rail
                        && c.play.is_some()
                        && c.palm_load > 0.
                        && c.grip_fraction > 0.
                })
                .map(|rail| GripSupport {
                    support: rail.id,
                    load: c.palm_load,
                    fraction: c.grip_fraction,
                });
            let mut proposal = ProposedMotion::next(
                previous.as_deref(),
                RootMotionRequest::new(root)?,
                inherited_velocity,
                grip,
            )?;
            // Authored takeoff: the mover applies it only if the body is supported this substep.
            if let Some(play) = c.play {
                proposal.launch = c.section.launch(play).map(|(speed, scale)| Launch {
                    horizontal_velocity: play.forward() * speed,
                    vertical_scale: scale,
                });
                proposal.track_landing = play.launched && !play.landed;
            }
            cx.set_bound_state(id, PROPOSED, proposal)?;
            cx.set_bound_state(id, SETTING, c)?;
            cx.set_bound_state(id, PLAYER, p)
        })
    }
}

#[cfg(test)]
mod request_tests {
    use super::*;

    #[test]
    fn sampling_only_publishes_a_request_until_the_solver_commits() -> Result<()> {
        let mut world = scene()?;
        let id = actor(&world).unwrap();
        let mut c = world
            .typed_component::<Contact>(id, SETTING)?
            .unwrap()
            .into_owned();
        c.auto_walk = false;
        world.set_typed_component(id, SETTING, c);
        set_actor_goal(&mut world, id, 0, 1)?;
        let before = world.entities[&id].local;
        let stage = Arc::new(bind_actor(&world, id, &children_map(&world.entities))?);
        let mut schedule = Schedule::default();
        schedule.add_fixed_system(
            character_clock(),
            Arc::new(Prepare {
                actors: vec![stage],
                bank: Arc::new(SilverMatcher::load()?),
            }),
        )?;
        let mut world = Arc::new(world);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
        schedule.tick(&mut world, 1. / 60., &pool)?;
        let proposal = world
            .typed_component::<ProposedMotion>(id, PROPOSED)?
            .unwrap();
        assert_eq!(before, world.entities[&id].local);
        assert!(proposal.root.target_local().w_axis.z > before.w_axis.z);
        assert!(
            world
                .typed_component::<ResolvedMotion>(id, RESOLVED)?
                .is_none()
        );
        Ok(())
    }
}
