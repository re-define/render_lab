use super::*;
use glam::{Mat4, Quat, Vec3};

fn pose() -> NodePose {
    NodePose {
        local: TransformTRS::IDENTITY,
        weights: vec![],
    }
}

#[test]
fn interpolation_uses_real_key_spacing_and_shortest_quaternion_arc() -> Result<()> {
    let mut p = pose();
    let mut track = Track {
        target: 0,
        times: vec![1., 3.],
        interpolation: Interpolation::CubicSpline,
        values: TrackValues::Translation(vec![
            [0.; 3],
            [0.; 3],
            [2., 0., 0.],
            [0.; 3],
            [4., 0., 0.],
            [0.; 3],
        ]),
    };
    sampler::validate(&track)?;
    sampler::sample(&track, 2., &mut p)?;
    assert_eq!(p.local.translation.x, 2.5);
    track.interpolation = Interpolation::Step;
    track.values = TrackValues::Scale(vec![[1.; 3], [2.; 3]]);
    sampler::sample(&track, 2.99, &mut p)?;
    assert_eq!(p.local.scale, Vec3::ONE);
    sampler::sample(&track, 3., &mut p)?;
    assert_eq!(p.local.scale, Vec3::splat(2.));
    track.interpolation = Interpolation::Linear;
    track.values = TrackValues::Rotation(vec![
        Quat::IDENTITY.to_array(),
        (-Quat::from_rotation_z(1.)).to_array(),
    ]);
    sampler::sample(&track, 2., &mut p)?;
    assert!(p.local.rotation.dot(Quat::from_rotation_z(0.5)).abs() > 0.99999);
    track.times[1] = 1.;
    assert!(sampler::validate(&track).is_err());
    Ok(())
}

#[test]
fn singular_joint_can_start_hidden_and_restore_its_authored_rotation_during_a_fade() -> Result<()> {
    let mut w = World::default();
    let rotation = Quat::from_rotation_z(0.8);
    let local = Mat4::from_scale_rotation_translation(Vec3::ZERO, rotation, Vec3::X);
    let joint = w.spawn(Entity {
        local,
        ..Default::default()
    });
    store_singular_rest(
        &mut w,
        joint,
        Vec3::X.to_array(),
        rotation.to_array(),
        [0.; 3],
    );
    let clip = w.spawn(Entity {
        animation: Some(Arc::new(vec![Track {
            target: joint,
            times: vec![0., 1.],
            interpolation: Interpolation::Linear,
            values: TrackValues::Scale(vec![[0.; 3], [1.; 3]]),
        }])),
        ..Default::default()
    });
    let player = attach(&mut w, &[clip])?;
    switch(&mut w, player, clip, 0.5)?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("hidden.world");
    w.save(&path)?;
    let mut w = World::load(&path)?;
    restore(&mut w)?;
    let mut schedule = Schedule::default();
    register(&w, &mut schedule)?;
    let mut w = Arc::new(w);
    schedule.tick(&mut w, 0.25, &rayon::ThreadPoolBuilder::new().build()?)?;
    let sampled = TransformTRS::from_mat4(w.entities[&joint].local);
    assert!(sampled.scale.abs_diff_eq(Vec3::splat(0.125), 1e-6));
    assert!(sampled.rotation.dot(rotation).abs() > 0.99999);
    Ok(())
}

#[test]
fn rejected_duplicate_binding_and_missing_ragdoll_joint_preserve_the_live_player() -> Result<()> {
    let mut w = World::default();
    let actor = w.spawn(Entity::default());
    let joint = w.spawn(Entity {
        parent: Some(actor),
        ..Default::default()
    });
    let clip = w.spawn(Entity {
        animation: Some(Arc::new(vec![Track {
            target: joint,
            times: vec![0.],
            values: TrackValues::Translation(vec![[0.; 3]]),
            interpolation: Interpolation::Step,
        }])),
        ..Default::default()
    });
    let player = attach(&mut w, &[clip])?;
    let count = w.entities.len();
    assert!(attach(&mut w, &[clip]).is_err());
    assert_eq!(w.entities.len(), count);
    assert!(
        ragdoll::begin(
            &mut w,
            player,
            ragdoll::Profile {
                actor,
                joints: vec![
                    ragdoll::Joint {
                        entity: joint,
                        radius: 0.2,
                        mass: 1.
                    },
                    ragdoll::Joint {
                        entity: u64::MAX,
                        radius: 0.2,
                        mass: 1.
                    }
                ],
                colliders: vec![]
            },
            Vec3::ZERO
        )
        .is_err()
    );
    assert!(!w.entities.has_component(actor, ragdoll::OWNER));
    assert_eq!(state(&w, player)?.clip, clip);
    assert!(ragdoll::recover(&mut w, player, 0.2).is_err());
    Ok(())
}

fn glb(path: &std::path::Path) -> Result<()> {
    use serde_json::json;
    let floats = [0f32, 1., 0., 0., 0., 2., 0., 0., 1., 1., 1., 3., 3., 3.];
    let binary: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
    let mut doc = serde_json::to_vec(&json!({
        "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0]}],
        "nodes":[{"name":"Arm","children":[1]},{"name":"Gear","children":[2]},{"name":"Tool"}],
        "buffers":[{"byteLength":binary.len()}],
        "bufferViews":[{"buffer":0,"byteLength":8},{"buffer":0,"byteOffset":8,"byteLength":24},{"buffer":0,"byteOffset":32,"byteLength":24}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]},
                     {"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"},
                     {"bufferView":2,"componentType":5126,"count":2,"type":"VEC3"}],
        "animations":[{"name":"slide","samplers":[{"input":0,"output":1}],"channels":[{"sampler":0,"target":{"node":1,"path":"translation"}}]},
                      {"name":"open","samplers":[{"input":0,"output":2}],"channels":[{"sampler":0,"target":{"node":2,"path":"scale"}}]}]
    }))?;
    while doc.len() % 4 != 0 {
        doc.push(b' ');
    }
    let size = (28 + doc.len() + binary.len()) as u32;
    let mut bytes = b"glTF".to_vec();
    for v in [2, size, doc.len() as u32, 0x4E4F534A] {
        bytes.extend(v.to_le_bytes());
    }
    bytes.extend(doc);
    bytes.extend((binary.len() as u32).to_le_bytes());
    bytes.extend(0x004E4942_u32.to_le_bytes());
    bytes.extend(binary);
    std::fs::write(path, bytes)?;
    Ok(())
}

#[test]
fn imported_glb_plays_two_clips_on_an_arbitrary_hierarchy_and_resumes_mid_fade() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("arm.glb");
    glb(&path)?;
    let mut w = World::default();
    crate::import::import(&mut w, &path)?;
    assert_eq!(w.entities.component_owners(PLAYER).len(), 1);
    let id = w.entities.component_owners(PLAYER)[0];
    let named = |s: &str| *w.entities.iter().find(|(_, e)| e.name == s).unwrap().0;
    let (gear, tool, slide, open) = (named("Gear"), named("Tool"), named("slide"), named("open"));
    let cfg = |clip| ClipState {
        clip,
        speed: 1.,
        looping: true,
    };
    let edge = |from: &str, on: &str, to: &str| Transition {
        from: from.into(),
        on: on.into(),
        to: to.into(),
        fade_seconds: 0.5,
        sync_markers: false,
    };
    attach_machine(
        &mut w,
        id,
        Machine {
            initial: "idle".into(),
            states: [
                ("idle".into(), cfg(slide)),
                ("walk".into(), cfg(open)),
                ("stop".into(), cfg(slide)),
            ]
            .into(),
            transitions: vec![edge("idle", "go", "walk"), edge("walk", "halt", "stop")],
        },
    )?;
    for clip in [slide, open] {
        set_markers(
            &mut w,
            id,
            clip,
            vec![
                Marker {
                    name: "left".into(),
                    time: 0.,
                },
                Marker {
                    name: "right".into(),
                    time: if clip == slide { 0.5 } else { 0.75 },
                },
            ],
        )?;
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut schedule = Schedule::default();
    register(&w, &mut schedule)?;
    let mut w = Arc::new(w);
    schedule.tick(&mut w, 0.25, &pool)?;
    assert!((w.entities[&gear].local.w_axis.x - 0.5).abs() < 1e-5);
    set_paused(Arc::make_mut(&mut w), id, true)?;
    schedule.tick(&mut w, 0.25, &pool)?;
    assert_eq!(state(&w, id)?.time, 0.25);
    set_paused(Arc::make_mut(&mut w), id, false)?;
    assert!(trigger(Arc::make_mut(&mut w), id, "go")?);
    schedule.tick(&mut w, 0.25, &pool)?;
    assert!((w.entities[&gear].local.w_axis.x - 0.25).abs() < 1e-5);
    assert!((w.entities[&tool].local.x_axis.x - 1.25).abs() < 1e-5);
    let saved = dir.path().join("arm.world");
    w.save(&saved)?;
    let mut loaded = World::load(&saved)?;
    restore(&mut loaded)?;
    let mut copy = Arc::new(loaded);
    let mut other = Schedule::default();
    register(&copy, &mut other)?;
    other.tick(&mut copy, 0.25, &pool)?;
    schedule.tick(&mut w, 0.25, &pool)?;
    assert_eq!(copy.entities[&tool].local, w.entities[&tool].local);
    assert!(trigger(Arc::make_mut(&mut w), id, "halt")?);
    schedule.tick(&mut w, 0.25, &pool)?;
    switch_synced(Arc::make_mut(&mut w), id, open, 0.)?;
    assert_eq!(state(&w, id)?.time, 0.375);
    set_rate(Arc::make_mut(&mut w), id, 10., true)?;
    schedule.tick(&mut w, 0.25, &pool)?;
    let s = state(&w, id)?;
    assert_eq!(s.events.iter().find(|e| e.name == "left").unwrap().count, 2);
    assert_eq!(
        s.events.iter().find(|e| e.name == "right").unwrap().count,
        3
    );
    assert_eq!(w.entities[&gear].local, Mat4::IDENTITY);
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device"]
fn import_console_installs_clip_playback_in_a_running_scene() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("arm.glb");
    glb(&path)?;
    let mut engine = crate::engine::Engine::open(World::demo())?;
    let mut console = crate::console::Console::default();
    console.execute(&mut engine, &[], &format!("import {}", path.display()))?;
    let list = console.execute(&mut engine, &[], "clip list")?;
    assert!(list.contains("slide") && list.contains("open"));
    let player = engine.world.entities.component_owners(PLAYER)[0];
    engine
        .schedule
        .tick(&mut engine.world, 0.25, &engine.tasks)?;
    assert_eq!(state(&engine.world, player)?.time, 0.25);
    console.execute(&mut engine, &[], &format!("clip pause {player}"))?;
    engine
        .schedule
        .tick(&mut engine.world, 0.25, &engine.tasks)?;
    assert_eq!(state(&engine.world, player)?.time, 0.25);
    Ok(())
}

#[test]
fn weight_track_deforms_only_its_mesh_instance_before_skinning() -> Result<()> {
    use crate::scene::Mesh;
    let mut w = World::default();
    let base = w.spawn(Entity {
        mesh: Some(Arc::new(Mesh {
            positions: vec![[0.; 3]],
            normals: vec![],
            indices: vec![],
            uv: vec![],
            joints: vec![],
            weights: vec![],
        })),
        ..Default::default()
    });
    morph::store(
        &mut w,
        base,
        vec![morph::Delta {
            positions: vec![[0., 4., 0.]],
            normals: vec![],
        }],
    )?;
    let (a, b) = (w.spawn(Entity::default()), w.spawn(Entity::default()));
    let output = morph::instantiate(&mut w, a, base, None)?;
    let untouched = morph::instantiate(&mut w, b, base, None)?;
    let clip = w.spawn(Entity {
        animation: Some(Arc::new(vec![Track {
            target: a,
            times: vec![0., 1.],
            values: TrackValues::MorphWeights(vec![0., 1.]),
            interpolation: Interpolation::Linear,
        }])),
        ..Default::default()
    });
    attach(&mut w, &[clip])?;
    let mut schedule = Schedule::default();
    register(&w, &mut schedule)?;
    let mut w = Arc::new(w);
    schedule.tick(&mut w, 0.25, &rayon::ThreadPoolBuilder::new().build()?)?;
    assert_eq!(
        w.entities[&output].mesh.as_ref().unwrap().positions[0],
        [0., 1., 0.]
    );
    assert_eq!(
        w.entities[&untouched].mesh.as_ref().unwrap().positions[0],
        [0.; 3]
    );
    Ok(())
}

#[test]
fn ragdoll_owns_root_until_recovery_and_roundtrips_while_in_flight() -> Result<()> {
    use crate::movement::character::{self, CharacterBody, CharacterPhysics};
    let mut w = World::default();
    let actor = w.spawn(Entity {
        local: Mat4::from_translation(Vec3::Y),
        ..Default::default()
    });
    w.set_character_body(actor, CharacterBody::new(Vec3::Y))?;
    w.set_motion_policy(actor, crate::scene::MotionPolicy::DYNAMIC)?;
    let pelvis = w.spawn(Entity {
        parent: Some(actor),
        ..Default::default()
    });
    let head = w.spawn(Entity {
        parent: Some(pelvis),
        local: Mat4::from_translation(Vec3::Y * 0.4),
        ..Default::default()
    });
    let floor = w.spawn(Entity {
        local: Mat4::from_scale_rotation_translation(
            Vec3::new(6., 0.2, 6.),
            Quat::IDENTITY,
            Vec3::NEG_Y * 0.1,
        ),
        ..Default::default()
    });
    w.set_box_collider(floor, crate::physics::BoxCollider::default())?;
    let clip = w.spawn(Entity {
        animation: Some(Arc::new(vec![Track {
            target: head,
            times: vec![0.],
            values: TrackValues::Rotation(vec![Quat::IDENTITY.to_array()]),
            interpolation: Interpolation::Linear,
        }])),
        ..Default::default()
    });
    let player = attach(&mut w, &[clip])?;
    ragdoll::begin(
        &mut w,
        player,
        ragdoll::Profile {
            actor,
            joints: vec![
                ragdoll::Joint {
                    entity: pelvis,
                    mass: 4.,
                    radius: 0.15,
                },
                ragdoll::Joint {
                    entity: head,
                    mass: 1.,
                    radius: 0.1,
                },
            ],
            colliders: vec![floor],
        },
        Vec3::X,
    )?;
    let setup = |w: &World| -> Result<Schedule> {
        let mut schedule = Schedule::default();
        register(w, &mut schedule)?;
        character::install(
            w,
            &mut schedule,
            CharacterPhysics::new(
                crate::engine::FixedDomain {
                    name: "test_mover",
                    step: std::time::Duration::from_secs_f64(1. / 60.),
                    max_steps: 8,
                },
                &[],
            ),
        )?;
        Ok(schedule)
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut schedule = setup(&w)?;
    let mut w = Arc::new(w);
    for _ in 0..12 {
        schedule.tick(&mut w, 1. / 60., &pool)?;
    }
    assert!(w.entities[&actor].local.w_axis.y < 0.9 && w.entities[&actor].local.w_axis.x > 0.1);
    assert!(w.resolved_motion(actor)?.is_none());
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("doll.world");
    w.save(&path)?;
    let mut copy = Arc::new(World::load(&path)?);
    let mut resumed = setup(&copy)?;
    for _ in 0..40 {
        schedule.tick(&mut w, 1. / 60., &pool)?;
        resumed.tick(&mut copy, 1. / 60., &pool)?;
    }
    assert!(
        w.entities[&actor]
            .local
            .abs_diff_eq(copy.entities[&actor].local, 1e-5)
    );
    assert!((w.entities[&actor].local.w_axis.y - 0.15).abs() < 0.005);
    let before = w.entities[&actor].local;
    let velocity = ragdoll::recover(Arc::make_mut(&mut w), player, 0.2)?;
    assert_eq!(before, w.entities[&actor].local);
    assert!(velocity.x > 0.9);
    assert!(
        w.character_body(actor)?
            .unwrap()
            .particle
            .velocity()
            .abs_diff_eq(velocity, 1e-5)
    );
    schedule.tick(&mut w, 1. / 60., &pool)?;
    assert!(w.resolved_motion(actor)?.is_some());
    Ok(())
}
