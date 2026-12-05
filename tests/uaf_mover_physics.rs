use anyhow::Result;
use glam::{Mat4, Quat, Vec2, Vec3};
use render_lab::{
    animation::{
        AdditiveTask, BaseTrait, BlendSample1D, EvalTask, EvaluationPlan, FOOT_PLACEMENT, HAND_IK,
        HumanoidRig, InjectedPose, LayerPhases, MoverDataInterface, PHYSICAL_LIMBS, PalmMarker,
        ParamValue, ParameterBag, PoseGraph, PoseScratch, RigMap, RigPose, SamplePair, SimLod,
        StackedTrait, SyncGroupTable, TransformTRS, UpdateContext, apply_additive_rotations,
        children_map, sample_resolved_rotation,
    },
    engine::Schedule,
    experiments::motion::silver,
    movement::{
        AnalogMove, FacingMode, InputSpace, MoveContext, MoveIntent, MovementControls,
        linear::{self, LinearBody},
    },
    physics::{
        BoxCollider, BoxSurface, Spring,
        articulation::{LimbDrive, LimbEnv, LimbIsland, TorsoCapsule},
    },
    render::{Camera, SceneExtractor},
    scene::{Entity, MotionPolicy, World},
};
use std::{collections::BTreeMap, sync::Arc};

#[test]
fn uaf_trait_stack_blend_space_additive_sync_group_and_injection_vm() -> Result<()> {
    let channels = vec![
        "pelvis".to_owned(),
        "spine".to_owned(),
        "arm_r".to_owned(),
        "leg_r".to_owned(),
    ];
    let clips = vec![
        (0..10, "idle".to_owned()),
        (10..30, "walk".to_owned()),
        (30..46, "run".to_owned()),
        (46..54, "lean_add".to_owned()),
        (54..62, "hit_react".to_owned()),
    ];

    let mut spine_mask = BTreeMap::new();
    spine_mask.insert("spine".to_owned(), 1.0);

    let graph = PoseGraph {
        parameters: [("lean_weight".to_owned(), ParamValue::Float(0.5))].into(),
        base: BaseTrait::BlendSpace1D {
            parameter: "mover.speed".to_owned(),
            samples: vec![
                BlendSample1D {
                    clip: "idle".to_owned(),
                    position: 0.0,
                    speed: 1.0,
                },
                BlendSample1D {
                    clip: "walk".to_owned(),
                    position: 1.5,
                    speed: 1.0,
                },
                BlendSample1D {
                    clip: "run".to_owned(),
                    position: 3.5,
                    speed: 1.2,
                },
            ],
            sync_group: Some("locomotion".to_owned()),
        },
        traits: vec![
            StackedTrait::AdditiveLayer {
                clip: "lean_add".to_owned(),
                reference_frame: 0,
                speed: 1.0,
                weight: 1.0,
                weight_param: Some("lean_weight".to_owned()),
                sync_group: None,
                mask: spine_mask.clone(),
            },
            StackedTrait::InjectionSite {
                slot: "upper_hit".to_owned(),
            },
            StackedTrait::Inertialize,
            StackedTrait::PhysicalLimbs,
            StackedTrait::FootPlacement,
            StackedTrait::HandIk,
        ],
    };

    let program = graph.compile(&channels, &clips)?;
    let mut plan = EvaluationPlan::default();
    let mut phases = LayerPhases::default();
    let mut params = ParameterBag::default();
    let mut sync = SyncGroupTable::default();
    sync.set_leader_phase("locomotion", 0.25);

    let mut injections = BTreeMap::new();
    let mut arm_mask = BTreeMap::new();
    arm_mask.insert("arm_r".to_owned(), 0.8);
    injections.insert(
        "upper_hit".to_owned(),
        InjectedPose::MaskedClip {
            clip: "hit_react".to_owned(),
            speed: 1.0,
            weight: 1.0,
            mask: arm_mask,
            sync_group: None,
        },
    );

    let mut mover = MoverDataInterface {
        planar_speed: 2.5, // Midpoint between walk (1.5) and run (3.5) -> alpha = 0.5
        sim_lod: SimLod::Full,
        ..Default::default()
    };

    program.update(
        &mut plan,
        &mut phases,
        &UpdateContext {
            seconds: 0.4,
            dt: 1. / 60.,
            hz: 30.0,
            params: &params,
            mover: &mover,
            sync_groups: &sync,
            injections: &injections,
            channels: &channels,
            clips: &clips,
        },
    )?;

    // Full LOD emits MaskedOverlay(Blend2), Additive, MaskedOverlay(injected), Inertialize, PhysicalLimbs, FootPlacement, HandIk.
    assert_eq!(plan.tasks.len(), 7);
    match &plan.tasks[0] {
        EvalTask::MaskedOverlay { source, .. } => {
            let q = sample_resolved_rotation(source, 0, |frame, _| {
                if (10..30).contains(&frame) {
                    Quat::IDENTITY
                } else {
                    Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)
                }
            });
            // Halfway blend between IDENTITY and 90 deg Y is 45 deg Y.
            let expected = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
            assert!(q.dot(expected).abs() > 0.9999);
        }
        other => panic!("unexpected first task: {other:?}"),
    }

    // Medium LOD prunes PhysicalLimbs and HandIk while retaining FootPlacement and overlays.
    mover.sim_lod = SimLod::Medium;
    program.update(
        &mut plan,
        &mut phases,
        &UpdateContext {
            seconds: 0.4,
            dt: 1. / 60.,
            hz: 30.0,
            params: &params,
            mover: &mover,
            sync_groups: &sync,
            injections: &injections,
            channels: &channels,
            clips: &clips,
        },
    )?;
    let nodes = program.procedural_nodes();
    assert!(!plan.tasks.iter().any(|t| matches!(
        t,
        EvalTask::Procedural { node } if nodes[*node] == HAND_IK || nodes[*node] == PHYSICAL_LIMBS
    )));
    assert!(plan.tasks.iter().any(|t| matches!(
        t,
        EvalTask::Procedural { node } if nodes[*node] == FOOT_PLACEMENT
    )));

    // Coarse LOD prunes overlays, injections, FootPlacement, HandIk, and PhysicalLimbs.
    mover.sim_lod = SimLod::Coarse;
    params.set_float("lean_weight", 1.0)?;
    program.update(
        &mut plan,
        &mut phases,
        &UpdateContext {
            seconds: 0.4,
            dt: 1. / 60.,
            hz: 30.0,
            params: &params,
            mover: &mover,
            sync_groups: &sync,
            injections: &injections,
            channels: &channels,
            clips: &clips,
        },
    )?;
    assert_eq!(plan.tasks.len(), 2); // BaseOverride + Inertialize only
    Ok(())
}

#[test]
fn humanoid_rig_supports_non_21_bone_counts_secondary_arm_and_additive_trs() -> Result<()> {
    // Construct a custom 16-bone humanoid rig (not 21!) with a secondary arm.
    let mut w = World::default();
    let actor = w.spawn(Entity::default());
    let mut spawn_bone = |name: &str, parent: u64, offset: Vec3| {
        w.spawn(Entity {
            name: name.to_owned(),
            parent: Some(parent),
            local: Mat4::from_translation(offset),
            ..Default::default()
        })
    };
    let pelvis = spawn_bone("pelvis", actor, Vec3::new(0., 0.9, 0.));
    let spine = spawn_bone("spine", pelvis, Vec3::new(0., 0.25, 0.));
    let r_thigh = spawn_bone("r_thigh", pelvis, Vec3::new(0.1, -0.05, 0.));
    let r_knee = spawn_bone("r_knee", r_thigh, Vec3::new(0., -0.4, 0.));
    let r_ankle = spawn_bone("r_ankle", r_knee, Vec3::new(0., -0.4, 0.));
    let r_toe = spawn_bone("r_toe", r_ankle, Vec3::new(0., -0.05, 0.12));

    let l_thigh = spawn_bone("l_thigh", pelvis, Vec3::new(-0.1, -0.05, 0.));
    let l_knee = spawn_bone("l_knee", l_thigh, Vec3::new(0., -0.4, 0.));
    let l_ankle = spawn_bone("l_ankle", l_knee, Vec3::new(0., -0.4, 0.));
    let l_toe = spawn_bone("l_toe", l_ankle, Vec3::new(0., -0.05, 0.12));

    let r_sh = spawn_bone("r_sh", spine, Vec3::new(0.18, 0.2, 0.));
    let r_el = spawn_bone("r_el", r_sh, Vec3::new(0.25, 0., 0.));
    let r_wr = spawn_bone("r_wr", r_el, Vec3::new(0.22, 0., 0.));
    spawn_bone("tip_r", r_wr, Vec3::new(0.08, 0., 0.));

    let l_sh = spawn_bone("l_sh", spine, Vec3::new(-0.18, 0.2, 0.));
    let l_el = spawn_bone("l_el", l_sh, Vec3::new(-0.25, 0., 0.));
    let l_wr = spawn_bone("l_wr", l_el, Vec3::new(-0.22, 0., 0.));

    let bones = vec![
        pelvis, spine, r_thigh, r_knee, r_ankle, r_toe, l_thigh, l_knee, l_ankle, l_toe, r_sh,
        r_el, r_wr, l_sh, l_el, l_wr,
    ];
    assert_eq!(bones.len(), 16);

    let map = RigMap {
        pelvis: 0,
        right_leg: [2, 3, 4, 5],
        left_leg: [6, 7, 8, 9],
        reach_arm: [10, 11, 12],
        secondary_arm: Some([13, 14, 15]),
        fingertip_name: "tip_r".to_owned(),
        fingertip_offset: Vec3::ZERO,
        palm: PalmMarker {
            offset: Vec3::ZERO,
            fingers: Vec3::X,
            normal: Vec3::NEG_Y,
        },
        basis: Vec::new(),
    };

    let children = children_map(&w.entities);
    let rig = HumanoidRig::bind(&w.entities, actor, &bones, &map, None, &children)?;
    assert!(rig.secondary_arm.is_some());

    let mut scratch = PoseScratch::default();
    let mut pose = RigPose::from_trs(&rig, &mut scratch, |_, id, _| {
        Ok(TransformTRS::from_mat4(w.entities[&id].local))
    })?;

    // Apply additive pitch on spine (channel 1) and check sparse FK == full FK.
    apply_additive_rotations(
        &mut pose,
        &map,
        &AdditiveTask {
            source: SamplePair {
                frame_a: 1,
                frame_b: 1,
                fraction: 0.0,
            },
            reference_pose: 0,
            scale: 0.5,
            channels: vec![(1, 1.0)],
        },
        |frame, _| {
            if frame == 0 {
                Quat::IDENTITY
            } else {
                Quat::from_rotation_x(0.4)
            }
        },
    );
    let sparse_world = pose.world.to_vec();
    pose.forward();
    assert_eq!(sparse_world, pose.world);

    // Solve secondary arm Two-Bone IK and verify segment lengths are preserved.
    let sec = rig.secondary_arm.unwrap();
    let l1 = pose.position(sec[0]).distance(pose.position(sec[1]));
    let l2 = pose.position(sec[1]).distance(pose.position(sec[2]));
    pose.solve(
        sec,
        pose.position(sec[0]) + Vec3::new(-0.30, 0.10, 0.20),
        Vec3::NEG_Z,
        Quat::IDENTITY,
    );
    assert!((pose.position(sec[0]).distance(pose.position(sec[1])) - l1).abs() < 1e-5);
    assert!((pose.position(sec[1]).distance(pose.position(sec[2])) - l2).abs() < 1e-5);
    Ok(())
}

#[test]
fn dynamic_linear_body_collides_with_rotated_floor_wall_and_spring_plate() -> Result<()> {
    let mut w = World::default();

    // 1. Floor rotated 90 deg around Z so local -X is the walkable +Y top face at y = 0.0!
    let floor = w.spawn(Entity {
        local: Mat4::from_scale_rotation_translation(
            Vec3::new(0.4, 8.0, 8.0),
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            Vec3::new(0., -0.2, 0.),
        ),
        ..Default::default()
    });
    w.set_box_collider(
        floor,
        BoxCollider {
            surface: BoxSurface::Platform,
            ..Default::default()
        },
    )?;
    w.set_motion_policy(floor, MotionPolicy::FIXED_COLLIDER)?;

    // 2. Vertical blocking wall at x = 1.5 (half_extent x = 0.1 -> surface at x = 1.4).
    let wall = w.spawn(Entity {
        local: Mat4::from_translation(Vec3::new(1.5, 1.0, 0.)),
        ..Default::default()
    });
    w.set_box_collider(
        wall,
        BoxCollider {
            surface: BoxSurface::Solid,
            half_extents: Vec3::new(0.1, 1.5, 2.0),
            ..Default::default()
        },
    )?;
    w.set_motion_policy(wall, MotionPolicy::FIXED_COLLIDER)?;

    // 3. Falling crate starting slightly overlapping the wall (x = 1.25 with half_extent 0.2 -> 1.45 > 1.40).
    let crate_id = w.spawn(Entity {
        local: Mat4::from_translation(Vec3::new(1.25, 0.8, 0.)),
        ..Default::default()
    });
    w.set_box_collider(
        crate_id,
        BoxCollider {
            surface: BoxSurface::Solid,
            half_extents: Vec3::splat(0.2),
            ..Default::default()
        },
    )?;
    w.set_linear_body(
        crate_id,
        LinearBody {
            mass: 5.0,
            momentum: Vec3::new(10.0, 0., 0.),
            ..Default::default()
        },
    )?;
    w.set_motion_policy(crate_id, MotionPolicy::DYNAMIC)?;

    // 4. Standalone reactive Spring plate at z = 6.0 with a 20 kg dynamic crate above it.
    let plate = w.spawn(Entity {
        local: Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 0.2, 2.0),
            Quat::IDENTITY,
            Vec3::new(0., 0.10, 6.0),
        ),
        ..Default::default()
    });
    w.set_box_collider(
        plate,
        BoxCollider {
            surface: BoxSurface::Platform,
            ..Default::default()
        },
    )?;
    w.set_motion_policy(plate, MotionPolicy::DYNAMIC)?;
    w.set_spring(plate, Spring::new(0.10))?;

    let weight_id = w.spawn(Entity {
        local: Mat4::from_translation(Vec3::new(0., 0.6, 6.0)),
        ..Default::default()
    });
    w.set_box_collider(
        weight_id,
        BoxCollider {
            surface: BoxSurface::Solid,
            half_extents: Vec3::splat(0.2),
            ..Default::default()
        },
    )?;
    w.set_linear_body(
        weight_id,
        LinearBody {
            mass: 20.0,
            ..Default::default()
        },
    )?;
    w.set_motion_policy(weight_id, MotionPolicy::DYNAMIC)?;

    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut schedule = Schedule::default();
    linear::register(&mut schedule)?;
    let mut world = Arc::new(w);
    for _ in 0..180 {
        schedule.tick(&mut world, 1. / 60., &pool)?;
    }

    // Crate depenetrated out of wall (x <= 1.201) and landed cleanly on rotated floor (y == 0.2)!
    let crate_pos = world.entities[&crate_id].local.w_axis.truncate();
    assert!(
        crate_pos.x <= 1.202 && (crate_pos.y - 0.20).abs() < 1e-3,
        "unexpected crate settlement: {crate_pos:?}"
    );

    // 20 kg weight settled on the Spring plate and depressed it to static equilibrium m*g/k!
    let plate_y = world.entities[&plate].local.w_axis.y;
    let expected_deflection = 20.0 * 9.81 / 7200.0;
    assert!(
        ((0.10 - plate_y) - expected_deflection).abs() < 2e-3,
        "unexpected spring plate y={plate_y}, expected {}",
        0.10 - expected_deflection
    );
    let weight_y = world.entities[&weight_id].local.w_axis.y;
    assert!((weight_y - (plate_y + 0.10 + 0.20)).abs() < 2e-3);
    Ok(())
}

#[test]
fn camera_relative_strafe_and_impulse_preserving_linear_traction() -> Result<()> {
    // 1. Impulse-preserving LinearControl traction + CameraRelative transform.
    let mut w = World::default();
    let parent = w.spawn(Entity {
        local: Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2),
        ..Default::default()
    });
    let body_id = w.spawn(Entity {
        parent: Some(parent),
        ..Default::default()
    });
    w.set_linear_body(
        body_id,
        LinearBody {
            mass: 2.0,
            acceleration: Vec3::ZERO,
            ..Default::default()
        },
    )?;
    w.set_motion_policy(body_id, MotionPolicy::DYNAMIC)?;
    w.enable_linear_control(body_id, 4.0)?;

    // Apply an external +X impulse of 20 N*s (velocity = +10 m/s in parent X).
    w.apply_body_impulse(body_id, Vec3::new(20.0, 0., 0.), None)?;
    let controls = MovementControls::new(Some(linear::DRIVER));

    // Camera yaw = 0 looks along world -Z. Parent is rotated +90 deg Y, so world -Z is parent -X?
    // Check: parent_world * (-Z_local) = RotY(90) * (0,0,-1) = (-1,0,0) = -X_world;
    // parent_world.inverse() * (0,0,-1)_world = RotY(-90) * (0,0,-1) = (1,0,0) = +X_local!
    controls.apply_in_camera(
        &mut w,
        body_id,
        MoveIntent {
            side: 0,
            forward: 1,
        },
        0.0,
    )?;
    let after_input = w.linear_body(body_id)?.unwrap();
    // External momentum (+20.0) was NOT overwritten by `apply_in_camera`!
    assert_eq!(after_input.momentum, Vec3::new(20.0, 0., 0.));
    assert!((after_input.target_velocity - Vec3::new(4.0, 0., 0.)).length() < 1e-5);

    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let mut schedule = Schedule::default();
    linear::register(&mut schedule)?;
    let mut w_arc = Arc::new(w);
    schedule.tick(&mut w_arc, 1. / 60., &pool)?;
    // After 1/60s, bounded traction decelerates velocity from 10.0 toward 4.0 by 24.0 / 60 = 0.4 m/s -> 9.6 m/s!
    let v_after = w_arc.linear_body(body_id)?.unwrap().momentum.x / 2.0;
    assert!(
        (v_after - 9.6).abs() < 1e-4,
        "expected bounded traction v=9.6, got {v_after}"
    );

    // 2. Character FacingMode::OrientToMovement vs FacingMode::Strafe in CameraRelative space.
    let mut char_world = silver::scene()?;
    let actor = char_world.entities.component_owners(silver::PLAYER)[0];
    let mut char_controls = MovementControls::new(Some(silver::MOVEMENT));

    // Camera yaw = 0 -> camera forward is -Z. Pressing forward (+1) moves toward -Z!
    char_controls.set_facing_mode(FacingMode::OrientToMovement);
    char_controls.apply_analog_with_context(
        &mut char_world,
        actor,
        AnalogMove {
            side: 0.0,
            forward: 1.0,
        },
        MoveContext {
            space: InputSpace::CameraRelative { yaw: 0.0 },
            facing: FacingMode::OrientToMovement,
        },
    )?;

    let mut char_sched = Schedule::default();
    let mut cw = Arc::new(char_world);
    silver::install(&cw, &mut char_sched)?;
    for _ in 0..60 {
        char_sched.tick(&mut cw, 1. / 60., &pool)?;
        assert!(
            cw.entities[&actor].local.w_axis.z <= 1e-4,
            "180-deg turn-around must not walk backward in +Z before pivoting"
        );
    }
    let orient_z = cw.entities[&actor].local.w_axis.z;
    assert!(
        orient_z < -0.20,
        "character should pivot 180 deg and advance along camera forward (-Z): {orient_z}"
    );

    // Switch to Strafe facing mode and command pure left strafe (-1, 0) at camera yaw = PI (camera forward = +Z).
    let w_mut = Arc::make_mut(&mut cw);
    char_controls.apply_analog_with_context(
        w_mut,
        actor,
        AnalogMove {
            side: -1.0,
            forward: 0.0,
        },
        MoveContext {
            space: InputSpace::CameraRelative {
                yaw: std::f32::consts::PI,
            },
            facing: FacingMode::Strafe,
        },
    )?;
    let before_x = cw.entities[&actor].local.w_axis.x;
    for _ in 0..45 {
        char_sched.tick(&mut cw, 1. / 60., &pool)?;
    }
    let after_x = cw.entities[&actor].local.w_axis.x;
    // At yaw = PI, cam_right is (-1, 0, 0), so side = -1 moves toward +X while facing +Z!
    assert!(
        after_x > before_x + 0.15,
        "strafe should move laterally: {before_x} -> {after_x}"
    );
    Ok(())
}

#[test]
fn limb_island_self_collides_with_torso_capsule_and_solid_boxes() -> Result<()> {
    let torso = TorsoCapsule {
        base: Vec3::new(0., 0.8, 0.),
        top: Vec3::new(0., 1.3, 0.),
        radius: 0.12,
    };
    // Target tries to pull elbow & wrist straight through the torso center (x = 0, y = 1.05).
    let start = [
        Vec3::new(0.20, 1.20, 0.),
        Vec3::new(0.20, 1.05, 0.15),
        Vec3::new(0.20, 0.95, 0.30),
    ];
    let inside_torso = [
        Vec3::new(0.20, 1.20, 0.),
        Vec3::new(0.0, 1.05, 0.0),
        Vec3::new(-0.02, 1.00, 0.0),
    ];
    let wall = Mat4::from_scale_rotation_translation(
        Vec3::new(1.0, 1.0, 0.2),
        Quat::IDENTITY,
        Vec3::new(0., 1.0, -0.25),
    );
    let mut limb = LimbIsland::new(start);
    let walls = [wall];
    let env = LimbEnv {
        torso: Some(torso),
        solid_boxes: &walls,
        ..Default::default()
    };
    for _ in 0..30 {
        limb.advance(inside_torso, LimbDrive::default(), &env)?;
    }
    let solved = limb.advance(inside_torso, LimbDrive::default(), &env)?;
    let radial_elbow = Vec2::new(solved[1].x, solved[1].z).length();
    assert!(
        radial_elbow >= torso.radius,
        "elbow clipped inside torso capsule: r={radial_elbow}"
    );
    Ok(())
}

#[test]
fn substep_render_interpolation_eliminates_144hz_beat_judder() -> Result<()> {
    let mut w = World::demo();
    let walker = w
        .entities
        .iter()
        .find_map(|(&id, e)| e.instance.is_some().then_some(id))
        .unwrap();
    w.set_local(walker, Mat4::IDENTITY)?;
    w.set_linear_body(
        walker,
        LinearBody {
            target_velocity: 0.6 * Vec3::X,
            ..Default::default()
        },
    )?;
    w.set_motion_policy(walker, MotionPolicy::KINEMATIC)?;

    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let mut schedule = Schedule::default();
    linear::register(&mut schedule)?;
    let mut world = Arc::new(w);

    // Prime 1 full 60 Hz substep so `(prev, curr)` history is established.
    schedule.tick(&mut world, 1. / 60., &pool)?;

    let mut discrete = SceneExtractor::default();
    let mut smooth = SceneExtractor::default();
    smooth.set_substep_interpolation(true);

    let sample_x = |ext: &mut SceneExtractor, w: &World| -> Result<f32> {
        let snap = ext.snapshot(w, Camera::default(), [64, 64], Default::default())?;
        Ok(snap
            .scene
            .instances()
            .iter()
            .find(|i| i.id == walker)
            .unwrap()
            .model
            .w_axis
            .x)
    };

    let mut prev_disc = sample_x(&mut discrete, &world)?;
    let mut prev_smooth = sample_x(&mut smooth, &world)?;
    let mut zero_disc_frames = 0;
    let expected_step = 0.6 / 144.0;

    for _ in 0..24 {
        schedule.tick(&mut world, 1. / 144., &pool)?;
        let dx_disc = sample_x(&mut discrete, &world)? - prev_disc;
        let cur_smooth = sample_x(&mut smooth, &world)?;
        let dx_smooth = cur_smooth - prev_smooth;
        if dx_disc.abs() < 1e-6 {
            zero_disc_frames += 1;
        }
        assert!(
            (dx_smooth - expected_step).abs() < 1e-4,
            "144 Hz interpolated step {dx_smooth} deviated from constant {expected_step}"
        );
        prev_disc += dx_disc;
        prev_smooth = cur_smooth;
    }
    assert!(
        zero_disc_frames >= 12,
        "discrete extractor should have >50% stalled frames at 144 Hz"
    );

    // Direct teleport immediately clears substep interpolation history (zero smear).
    Arc::make_mut(&mut world).set_local(walker, Mat4::from_translation(Vec3::X * 10.0))?;
    assert!((sample_x(&mut smooth, &world)? - 10.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn standalone_character_mover_works_without_scene_specific_modules() -> Result<()> {
    use render_lab::{
        engine::{
            FixedDomain,
            SimulationData::{Component, LocalTransformsById},
            SimulationSystem, SystemAccess, SystemContext, SystemOrder, TransformBindings,
            TransformTargets,
        },
        movement::{
            RootMotionRequest,
            character::{
                CharacterBody, CharacterPhysics, Launch, MoverSettings, PROPOSED, ProposedMotion,
                RESOLVED, ResolvedMotion, install as install_character,
            },
        },
        physics::SPRING,
    };
    use std::time::Duration;

    const PRODUCER: &str = "test.custom_producer";
    struct CustomProducer {
        actor: u64,
        launch_on_step: u64,
        desired_vx: f32,
    }
    impl SimulationSystem for CustomProducer {
        fn order(&self) -> SystemOrder<'_> {
            SystemOrder {
                key: Some(PRODUCER),
                after: &[],
            }
        }
        fn access(&self) -> SystemAccess<'_> {
            SystemAccess {
                name: "Custom mover producer",
                reads: &[Component(RESOLVED), LocalTransformsById],
                writes: &[Component(PROPOSED)],
            }
        }
        fn transform_targets(&self, _: &TransformBindings<'_>) -> Result<TransformTargets> {
            Ok(TransformTargets {
                reads: vec![self.actor],
                writes: Vec::new(),
            })
        }
        fn run(&self, cx: &mut SystemContext<'_>, dt: f32) -> Result<()> {
            let prev = cx.component::<ResolvedMotion>(self.actor, RESOLVED)?;
            let local = cx.local(self.actor)?.unwrap();
            let mut target = local;
            target.w_axis.x += self.desired_vx * dt;
            let mut proposal =
                ProposedMotion::next(prev.as_deref(), RootMotionRequest::new(target)?, None, None)?;
            if proposal.step == self.launch_on_step {
                proposal.launch = Some(Launch {
                    horizontal_velocity: Vec3::new(1.5, 0., 0.),
                    vertical_scale: 1.0,
                });
                proposal.track_landing = true;
            } else if prev
                .as_deref()
                .is_some_and(|r| r.support.is_none() && r.step > self.launch_on_step)
            {
                proposal.track_landing = true;
            }
            cx.set_typed_component(self.actor, PROPOSED, proposal)
        }
    }

    let mut w = World::default();
    // Heavy custom spring plate engineered for an 80 kg character (static sag ≈ 0.056 m < 0.15 m travel).
    let plate = w.spawn(Entity {
        local: Mat4::from_scale_rotation_translation(
            Vec3::new(4.0, 0.2, 4.0),
            Quat::IDENTITY,
            Vec3::new(0., -0.1, 0.),
        ),
        ..Default::default()
    });
    w.set_box_collider(
        plate,
        BoxCollider {
            surface: BoxSurface::Platform,
            ..Default::default()
        },
    )?;
    w.set_motion_policy(plate, MotionPolicy::DYNAMIC)?;
    w.set_spring(
        plate,
        Spring {
            rest_y: -0.1,
            velocity: 0.,
            mass: 40.,
            stiffness: 14_000.,
            damping: 1_200.,
            min_travel: -0.15,
            max_travel: 0.02,
        },
    )?;

    // Steep 42° ramp (normal.y ≈ 0.743 < walkable_normal_y 0.82 -> should block, not support).
    let ramp = w.spawn(Entity {
        local: Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 0.2, 4.0),
            Quat::from_rotation_z(42f32.to_radians()),
            Vec3::new(2.2, 0.4, 0.),
        ),
        ..Default::default()
    });
    w.set_box_collider(ramp, BoxCollider::default())?;
    w.set_motion_policy(ramp, MotionPolicy::FIXED_COLLIDER)?;

    let actor = w.spawn(Entity {
        local: Mat4::from_translation(Vec3::new(0., 0.01, 0.)),
        ..Default::default()
    });
    let mut body = CharacterBody::new(Vec3::new(0., 0.01, 0.));
    body.particle.mass = 80.;
    body.jump_impulse = 80. * 2.8;
    body.settings = MoverSettings {
        walkable_normal_y: 0.82,
        air_control: 0.25,
        ..Default::default()
    };
    w.set_character_body(actor, body)?;
    w.set_motion_policy(actor, MotionPolicy::DYNAMIC)?;
    w.validate()?;

    let domain = FixedDomain {
        name: "custom-char",
        step: Duration::from_secs_f64(1. / 60.),
        max_steps: 4,
    };
    let mut schedule = Schedule::default();
    schedule.add_fixed_system(
        domain,
        Arc::new(CustomProducer {
            actor,
            launch_on_step: 45,
            desired_vx: 0.,
        }),
    )?;
    install_character(
        &w,
        &mut schedule,
        CharacterPhysics::new(domain, &[PRODUCER]),
    )?;

    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut world = Arc::new(w);
    let mut saw_launch = false;
    let mut saw_eta = false;
    let mut saw_land = false;
    let mut sag_at_settle = 0f32;
    for step in 1..=90 {
        schedule.tick(&mut world, 1. / 60., &pool)?;
        let resolved = world.resolved_motion(actor)?.unwrap();
        if step == 40 {
            sag_at_settle = -0.1 - world.entities[&plate].local.w_axis.y;
        }
        saw_launch |= resolved.events.launched;
        saw_eta |= resolved.events.landing_eta.is_some();
        saw_land |= resolved.events.landed_at.is_some();
    }
    assert!(
        (0.045..0.070).contains(&sag_at_settle),
        "80 kg character should settle near 0.056 m without bottoming out: sag={sag_at_settle}"
    );
    assert!(
        saw_launch && saw_eta && saw_land,
        "launch={saw_launch} eta={saw_eta} land={saw_land}"
    );
    assert!(world.entities.has_component(plate, SPRING));
    Ok(())
}

#[test]
fn blend_space_phase_is_continuous_and_custom_pose_operator_runs_by_lod() -> Result<()> {
    use render_lab::animation::{PoseOperator, ProceduralContext, ProceduralRegistry};

    let channels = vec!["pelvis".to_owned(), "head".to_owned()];
    let clips = vec![(0..20, "walk".to_owned()), (20..36, "run".to_owned())];
    let graph = PoseGraph {
        parameters: Default::default(),
        base: BaseTrait::BlendSpace1D {
            parameter: "mover.speed".to_owned(),
            samples: vec![
                BlendSample1D {
                    clip: "walk".to_owned(),
                    position: 1.5,
                    speed: 1.0,
                },
                BlendSample1D {
                    clip: "run".to_owned(),
                    position: 3.5,
                    speed: 1.2,
                },
            ],
            sync_group: None,
        },
        traits: vec![StackedTrait::Procedural {
            node: "head_nod".to_owned(),
            max_lod: SimLod::Medium,
        }],
    };
    let program = graph.compile(&channels, &clips)?;
    let mut plan = EvaluationPlan::default();
    let mut phases = LayerPhases::default();
    let params = ParameterBag::default();
    let sync = SyncGroupTable::default();
    let injections = BTreeMap::new();
    let mut mover = MoverDataInterface {
        planar_speed: 1.5,
        sim_lod: SimLod::Medium,
        ..Default::default()
    };

    // Advance 600 steps (10.0 s) at walk speed, then jump abruptly to run speed.
    let dt = 1. / 60.;
    for i in 0..600 {
        program.update(
            &mut plan,
            &mut phases,
            &UpdateContext {
                seconds: f64::from(i) * f64::from(dt),
                dt,
                hz: 30.0,
                params: &params,
                mover: &mover,
                sync_groups: &sync,
                injections: &injections,
                channels: &channels,
                clips: &clips,
            },
        )?;
    }
    let phase_before = phases.slots[0];
    mover.planar_speed = 3.5;
    program.update(
        &mut plan,
        &mut phases,
        &UpdateContext {
            seconds: 10.0 + f64::from(dt),
            dt,
            hz: 30.0,
            params: &params,
            mover: &mover,
            sync_groups: &sync,
            injections: &injections,
            channels: &channels,
            clips: &clips,
        },
    )?;
    let phase_after = phases.slots[0];
    let delta = (phase_after - phase_before).rem_euclid(1.0);
    let expected = dt * 30.0 * 1.2 / 16.0;
    assert!(
        (delta - expected).abs() < 1e-4,
        "BlendSpace1D jumped phase on speed change: before={phase_before} after={phase_after} delta={delta} expected={expected}"
    );

    // Custom ProceduralRegistry operator runs at Medium LOD and is pruned at Coarse LOD.
    struct HeadNod;
    impl PoseOperator for HeadNod {
        fn apply(&self, pose: &mut RigPose<'_>, _ctx: &ProceduralContext<'_>) -> Result<()> {
            pose.local[0].rotation = Quat::from_rotation_x(0.25);
            pose.forward();
            Ok(())
        }
    }
    let mut registry = ProceduralRegistry::default();
    registry.register("head_nod", Arc::new(HeadNod));
    assert!(plan.tasks.iter().any(|t| matches!(
        t,
        EvalTask::Procedural { node } if program.procedural_nodes()[*node] == "head_nod"
    )));
    assert!(registry.get("head_nod").is_some());

    mover.sim_lod = SimLod::Coarse;
    program.update(
        &mut plan,
        &mut phases,
        &UpdateContext {
            seconds: 10.0 + 2.0 * f64::from(dt),
            dt,
            hz: 30.0,
            params: &params,
            mover: &mover,
            sync_groups: &sync,
            injections: &injections,
            channels: &channels,
            clips: &clips,
        },
    )?;
    assert!(!plan.tasks.iter().any(|t| matches!(
        t,
        EvalTask::Procedural { node } if program.procedural_nodes()[*node] == "head_nod"
    )));
    Ok(())
}

#[test]
fn c1_inertialization_matches_outgoing_pose_and_velocity() -> Result<()> {
    use render_lab::animation::InertialState;

    let dt = 1. / 60.;
    let omega = 3.0f32;
    let prev_prev = [TransformTRS::new(
        Vec3::new(0., 0.90, 0.),
        Quat::from_rotation_y(0.2),
        Vec3::ONE,
    )];
    let prev = [TransformTRS::new(
        Vec3::new(0., 0.90 + 1.2 * dt, 0.),
        Quat::from_rotation_y(0.2 + omega * dt),
        Vec3::ONE,
    )];
    let target = [TransformTRS::new(
        Vec3::new(0., 1.00, 0.),
        Quat::from_rotation_y(0.8),
        Vec3::ONE,
    )];

    let state = InertialState::from_pose_cut_c1(&prev_prev, &prev, &target, 0, dt).unwrap();
    // C0 check at t = 0: applying the offset reproduces `prev` exactly.
    let mut at_zero = target;
    state.apply(&mut at_zero, 0);
    assert!(at_zero[0].rotation.dot(prev[0].rotation).abs() > 0.99999);
    assert!((at_zero[0].translation - prev[0].translation).length() < 1e-5);

    // C1 check at t = 0+: initial derivative matches outgoing angular & linear velocity.
    let eps = 1e-4f32;
    let dv_rot = (state.joints[0].at(eps) - state.joints[0].at(0.)) / eps;
    let dv_hip = (state.hip.at(eps) - state.hip.at(0.)) / eps;
    assert!(
        (dv_rot.y - omega).abs() < 0.05,
        "joint angular velocity derivative mismatch: got {} expected {omega}",
        dv_rot.y
    );
    assert!(
        (dv_hip.y - 1.2).abs() < 0.05,
        "hip linear velocity derivative mismatch: got {} expected 1.2",
        dv_hip.y
    );
    Ok(())
}

#[test]
fn linear_body_air_control_restitution_and_mass_weighted_xpbd() -> Result<()> {
    // 1. Airborne LinearBody with default air_control=0 ignores horizontal input under gravity.
    let mut w = World::default();
    let floor = w.spawn(Entity {
        local: Mat4::from_scale_rotation_translation(
            Vec3::new(10., 0.2, 10.),
            Quat::IDENTITY,
            Vec3::new(0., -0.1, 0.),
        ),
        ..Default::default()
    });
    w.set_box_collider(floor, BoxCollider::default())?;
    w.set_motion_policy(floor, MotionPolicy::FIXED_COLLIDER)?;

    let airborne = w.spawn(Entity {
        local: Mat4::from_translation(Vec3::new(0., 5.0, 0.)),
        ..Default::default()
    });
    w.set_linear_body(airborne, LinearBody::default())?;
    w.set_motion_policy(airborne, MotionPolicy::DYNAMIC)?;
    w.enable_linear_control(airborne, 6.0)?;

    // 2. Bouncy body (restitution = 0.7) rebounds upward off the floor.
    let ball = w.spawn(Entity {
        local: Mat4::from_translation(Vec3::new(2., 1.2, 0.)),
        ..Default::default()
    });
    w.set_box_collider(
        ball,
        BoxCollider {
            half_extents: Vec3::splat(0.15),
            ..Default::default()
        },
    )?;
    w.set_linear_body(
        ball,
        LinearBody {
            restitution: 0.7,
            ..Default::default()
        },
    )?;
    w.set_motion_policy(ball, MotionPolicy::DYNAMIC)?;

    let controls = MovementControls::new(Some(linear::DRIVER));
    controls.apply(
        &mut w,
        airborne,
        MoveIntent {
            side: 1,
            forward: 0,
        },
    )?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut schedule = Schedule::default();
    linear::register(&mut schedule)?;
    let mut world = Arc::new(w);
    let mut max_rebound_vy = 0f32;
    for _ in 0..35 {
        schedule.tick(&mut world, 1. / 60., &pool)?;
        let vy = world.linear_body(ball)?.unwrap().momentum.y;
        max_rebound_vy = max_rebound_vy.max(vy);
    }
    assert!(
        world.entities[&airborne].local.w_axis.x.abs() < 1e-5,
        "airborne linear body should remain ballistic with air_control=0: x={}",
        world.entities[&airborne].local.w_axis.x
    );
    assert!(
        max_rebound_vy > 1.5,
        "bouncy linear body should rebound upward: max_vy={max_rebound_vy}"
    );

    // 3. Mass-weighted XPBD LimbIsland: heavier segments sag proportionally more at the same SI compliance.
    let pose = [Vec3::ZERO, Vec3::X * 0.3, Vec3::X * 0.6];
    let mut light = LimbIsland::new(pose);
    let mut heavy = LimbIsland::new(pose);
    let light_drive = LimbDrive {
        compliance: 0.004,
        damping: 10.,
        masses: [1.0, 1.0],
        bend: None,
    };
    let heavy_drive = LimbDrive {
        masses: [3.0, 3.0],
        ..light_drive
    };
    let env = LimbEnv::default();
    for _ in 0..90 {
        light.advance(pose, light_drive, &env)?;
        heavy.advance(pose, heavy_drive, &env)?;
    }
    let light_sag = -light.advance(pose, light_drive, &env)?[2].y;
    let heavy_sag = -heavy.advance(pose, heavy_drive, &env)?[2].y;
    assert!(
        heavy_sag > light_sag * 2.0,
        "3x segment mass should sag >2x more at equal SI compliance: light={light_sag} heavy={heavy_sag}"
    );
    Ok(())
}
