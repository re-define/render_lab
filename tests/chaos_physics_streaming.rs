//! End-to-end integration tests verifying Unreal Engine Chaos-inspired dedicated physics
//! thread (`PhysicsScene` SoA + 32 m cell-partitioned spatial acceleration) coupled to
//! World Partition (`WorldIndex` + `Residency`) asynchronous cell streaming, zero-restart
//! floating-origin rebase, Main-Thread frame-system decoupling, and atomic world transitions.

use anyhow::{Context, Result};
use glam::{Mat4, Vec2, Vec3};
use render_lab::{
    engine::{Engine, SimulationThreadingMode},
    movement::{
        AnalogMove, MoveContext, MovementInput,
        character::CharacterBody,
        linear::{LINEAR_BODY, LinearBody},
    },
    physics::{BoxCollider, BoxSurface, COLLIDER, GRAVITY_VOLUME, GravityVolume, HeightField},
    scene::{
        Entity, MOTION_POLICY, MotionPolicy, World,
        regions::{CELL, Placement, Prototype, Residency, WorldIndex},
    },
    sim::{SimulationData, SimulationSystem, SystemAccess, SystemContext},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

#[test]
fn world_partition_streams_cells_heightfields_and_low_g_into_native_physics_thread() -> Result<()> {
    let dir = tempfile::tempdir()?;

    // Prototype 0: Static 32x32 m floor deck slab (top at y = 0).
    let mut deck_entity = Entity {
        name: "streamed_deck".into(),
        ..Default::default()
    };
    deck_entity.components.insert(
        MOTION_POLICY.into(),
        serde_json::to_value(MotionPolicy::FIXED_COLLIDER)?,
    );
    deck_entity.components.insert(
        COLLIDER.into(),
        serde_json::to_value(BoxCollider {
            surface: BoxSurface::Solid,
            half_extents: Vec3::new(16.0, 0.5, 16.0),
            ..Default::default()
        })?,
    );

    // Prototype 1: Streamed 0.25g Low-Gravity Volume sensor covering cell [2, 0].
    let mut lowg_entity = Entity {
        name: "streamed_low_g_zone".into(),
        ..Default::default()
    };
    lowg_entity.components.insert(
        MOTION_POLICY.into(),
        serde_json::to_value(MotionPolicy::FIXED_COLLIDER)?,
    );
    lowg_entity.components.insert(
        COLLIDER.into(),
        serde_json::to_value(BoxCollider {
            surface: BoxSurface::Sensor,
            half_extents: Vec3::new(14.0, 8.0, 14.0),
            ..Default::default()
        })?,
    );
    lowg_entity.components.insert(
        GRAVITY_VOLUME.into(),
        serde_json::to_value(GravityVolume::scaled(0.25))?,
    );

    // Prototype 2: Dynamic rigid crate streamed inside cells.
    let mut crate_entity = Entity {
        name: "streamed_crate".into(),
        ..Default::default()
    };
    crate_entity.components.insert(
        MOTION_POLICY.into(),
        serde_json::to_value(MotionPolicy::DYNAMIC)?,
    );
    crate_entity.components.insert(
        COLLIDER.into(),
        serde_json::to_value(BoxCollider {
            surface: BoxSurface::Solid,
            half_extents: Vec3::splat(0.5),
            ..Default::default()
        })?,
    );
    crate_entity.components.insert(
        LINEAR_BODY.into(),
        serde_json::to_value(LinearBody {
            mass: 8.0,
            ..Default::default()
        })?,
    );

    // Prototype 3: Streamed heightfield terrain patch.
    let hf = HeightField {
        size: [5, 5],
        spacing: Vec2::splat(4.0),
        heights: Arc::from(vec![0.0; 25]),
        layers: u32::MAX,
    };
    let terrain_proto = Prototype::heightfield(dir.path(), "streamed_terrain".into(), &hf)?;

    let prototypes = vec![
        Prototype {
            mesh: 0,
            interactive: true,
            entity: deck_entity,
        },
        Prototype {
            mesh: 0,
            interactive: true,
            entity: lowg_entity,
        },
        Prototype {
            mesh: 0,
            interactive: true,
            entity: crate_entity,
        },
        terrain_proto,
    ];

    // Lay out 4 consecutive 32 m cells along +X: cells [0,0], [1,0], [2,0] (Low-G!), [3,0].
    let mut placements = Vec::new();
    let mut next_id = 0u64;
    for cx in 0..4i64 {
        let base_x = cx as f32 * CELL;
        // Floor deck centered at cell center (x = base_x + 16, y = -0.5, z = 16).
        placements.push(Placement::identified(
            next_id,
            0,
            Mat4::from_translation(Vec3::new(base_x + 16.0, -0.5, 16.0)),
        ));
        next_id += 1;
        // Dynamic crate resting at (base_x + 12, 0.6, 12).
        placements.push(Placement::identified(
            next_id,
            2,
            Mat4::from_translation(Vec3::new(base_x + 12.0, 0.6, 12.0)),
        ));
        next_id += 1;
        // Heightfield patch inside cell [1, 0].
        if cx == 1 {
            placements.push(Placement::identified(
                next_id,
                3,
                Mat4::from_translation(Vec3::new(base_x + 4.0, -0.02, 4.0)),
            ));
            next_id += 1;
        }
        // Low-Gravity 0.25g volume inside cell [2, 0]!
        if cx == 2 {
            placements.push(Placement::identified(
                next_id,
                1,
                Mat4::from_translation(Vec3::new(base_x + 16.0, 4.0, 16.0)),
            ));
            next_id += 1;
        }
    }

    let index = WorldIndex::cook(dir.path(), prototypes, placements)?;
    let mut world = World::default();
    world.regions = Some(Arc::new(index));

    // Spawn persistent player character at cell [0, 0] center (16, 0.05, 16).
    let hero = world.spawn(Entity {
        name: "explorer".into(),
        local: Mat4::from_translation(Vec3::new(16.0, 0.05, 16.0)),
        ..Default::default()
    });
    world.set_motion_policy(hero, MotionPolicy::DYNAMIC)?;
    let mut body = CharacterBody::new(Vec3::new(16.0, 0.05, 16.0));
    body.jump_impulse = 420.0;
    world.set_character_body(hero, body)?;
    world.enable_character_control(hero, 12.0)?;

    let mut engine = Engine::open_headless(world)?;
    engine.residency = Residency::open(&engine.world)?;
    engine.camera.target = Vec3::new(16.0, 1.0, 16.0);
    engine.set_physics_step_hz(120.0)?;
    engine.set_threading_mode(SimulationThreadingMode::Async)?;

    // CRITICAL: verify lab-physics launched in Native Chaos SoA mode (ZERO World owned by PT!).
    assert!(
        engine.is_native_physics_running(),
        "streamed world with standard physics must run on Native Chaos PhysicsScene (zero World)"
    );

    // 1. Let World Partition stream initial cell [0, 0] into Native lab-physics and settle hero.
    let t0 = Instant::now();
    loop {
        engine.advance_world(1.0 / 60.0, None)?;
        let snap = engine.physics_snapshot();
        if snap.metrics.streaming.cells_streamed_in >= 1
            && snap.actor(hero).is_some_and(|a| a.grounded)
        {
            break;
        }
        anyhow::ensure!(
            t0.elapsed() < Duration::from_secs(8),
            "timed out waiting for initial streamed cell [0, 0] to load into lab-physics"
        );
        thread::sleep(Duration::from_millis(4));
    }

    // 2. Drive hero eastward along +X across cell [1, 0] into cell [2, 0] (the streamed 0.25g Low-G cell!).
    let t1 = Instant::now();
    let mut reached_low_g = false;
    while t1.elapsed() < Duration::from_secs(12) {
        engine.apply_movement_input(
            hero,
            MovementInput {
                planar: AnalogMove {
                    side: 1.0,
                    forward: 0.0,
                },
                ..Default::default()
            },
            MoveContext::default(),
        )?;
        if let Some(pos) = engine.physics_snapshot().world_position(hero) {
            engine.camera.target = pos + Vec3::Y;
        }
        engine.advance_world(1.0 / 60.0, None)?;
        let snap = engine.physics_snapshot();
        if let Some(a) = snap.actor(hero)
            && a.curr_local.w_axis.x > 2.0 * CELL + 6.0
            && (a.gravity_scale - 0.25).abs() < 1e-3
        {
            reached_low_g = true;
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    assert!(
        reached_low_g,
        "hero must cross into streamed cell [2, 0] and automatically enter its streamed 0.25g GravityVolume! pos={:?} grav={:?} metrics={:?}",
        engine.physics_snapshot().world_position(hero),
        engine
            .physics_snapshot()
            .actor(hero)
            .map(|a| a.gravity_scale),
        engine.physics_metrics().streaming,
    );

    // Stop moving horizontally and verify streamed-in cells + heightfield + gravity volumes arrived!
    engine.apply_movement_input(hero, MovementInput::default(), MoveContext::default())?;
    let stream_metrics = engine.physics_metrics().streaming;
    assert!(stream_metrics.native_solver);
    assert!(
        stream_metrics.cells_streamed_in >= 2,
        "expected multiple cells streamed in incrementally, got {:?}",
        stream_metrics
    );
    assert!(
        stream_metrics.gravity_volumes >= 1,
        "streamed GravityVolume must be resident in GravityVolumeSoA"
    );

    // 3. Perform a ZERO-RESTART floating-origin rebase while lab-physics is live!
    let pos_before_rebase = engine
        .physics_snapshot()
        .world_position(hero)
        .context("missing hero before rebase")?;
    let shift = engine.rebase_regions([2, 0])?;
    assert!((shift.x - 2.0 * CELL).abs() < 1e-3);
    assert!(
        engine.is_native_physics_running(),
        "floating-origin rebase must keep native lab-physics alive without teardown/respawn"
    );

    let t2 = Instant::now();
    loop {
        engine.advance_world(1.0 / 60.0, None)?;
        if engine.physics_metrics().streaming.rebases >= 1 {
            break;
        }
        anyhow::ensure!(
            t2.elapsed() < Duration::from_secs(5),
            "timed out waiting for in-place rebase on lab-physics"
        );
        thread::sleep(Duration::from_millis(3));
    }
    let pos_after_rebase = engine
        .physics_snapshot()
        .world_position(hero)
        .context("missing hero after rebase")?;
    assert!(
        (pos_after_rebase.x - (pos_before_rebase.x - shift.x)).abs() < 2.0,
        "rebased actor position must shift continuously: before={pos_before_rebase:?} after={pos_after_rebase:?} shift={shift:?}"
    );

    // 4. Non-stopping save_scene in Async mode writes authoritative physics state cleanly!
    let save_path = dir.path().join("async_streamed_save.json");
    engine.save_scene(&save_path)?;
    assert!(save_path.exists());
    let loaded = World::load(&save_path)?;
    let saved_x = loaded.entities[&hero].local.w_axis.x;
    assert!(
        (saved_x - pos_after_rebase.x).abs() < 2.5,
        "save_scene in Async mode must capture authoritative lab-physics position (saved={saved_x}, live={})",
        pos_after_rebase.x
    );

    Ok(())
}

struct CountingFrameSystem(Arc<AtomicU32>);

impl SimulationSystem for CountingFrameSystem {
    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "CountingFrameSystem",
            reads: &[],
            writes: &[SimulationData::Resource("test.frame_counter")],
        }
    }

    fn run(&self, _cx: &mut SystemContext<'_>, _dt: f32) -> Result<()> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

#[test]
fn frame_systems_continue_running_on_main_thread_while_native_physics_runs_async() -> Result<()> {
    let mut world = World::default();
    let floor = world.spawn(Entity {
        name: "floor".into(),
        local: Mat4::from_scale_rotation_translation(
            Vec3::new(10.0, 1.0, 10.0),
            glam::Quat::IDENTITY,
            Vec3::new(0.0, -0.5, 0.0),
        ),
        ..Default::default()
    });
    world.set_motion_policy(floor, MotionPolicy::FIXED_COLLIDER)?;
    world.set_box_collider(floor, BoxCollider::default())?;

    let mut engine = Engine::open_headless(world)?;
    let counter = Arc::new(AtomicU32::new(0));
    engine
        .schedule
        .add_frame_system("test_frame", Arc::new(CountingFrameSystem(counter.clone())))?;

    engine.set_threading_mode(SimulationThreadingMode::Async)?;
    assert!(engine.is_native_physics_running());

    for _ in 0..10 {
        engine.advance_world(1.0 / 60.0, None)?;
    }
    assert_eq!(
        counter.load(Ordering::Relaxed),
        10,
        "frame/render systems (DayNight, Wind, SurfaceEffects, Players) must keep executing on Main Thread while lab-physics runs asynchronously"
    );
    Ok(())
}

#[test]
fn replace_world_does_not_clobber_new_world_when_async_physics_is_running() -> Result<()> {
    let mut world_a = World::default();
    let old_marker = world_a.spawn(Entity {
        name: "old_world_marker".into(),
        local: Mat4::IDENTITY,
        ..Default::default()
    });
    world_a.set_motion_policy(old_marker, MotionPolicy::DYNAMIC)?;
    world_a.set_character_body(old_marker, CharacterBody::new(Vec3::ZERO))?;
    world_a.enable_character_control(old_marker, 4.0)?;

    let mut engine = Engine::open_headless(world_a)?;
    engine.set_threading_mode(SimulationThreadingMode::Async)?;
    assert!(engine.is_native_physics_running());
    engine.advance_world(1.0 / 60.0, None)?;

    // Build a completely distinct World B and replace_world while Async physics is live!
    let mut world_b = World::default();
    let new_marker = world_b.spawn(Entity {
        name: "new_world_marker".into(),
        local: Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)),
        ..Default::default()
    });
    world_b.set_motion_policy(new_marker, MotionPolicy::FIXED_COLLIDER)?;
    world_b.set_box_collider(new_marker, BoxCollider::default())?;

    engine.replace_world(world_b)?;
    assert!(
        engine
            .world
            .entities
            .values()
            .any(|e| e.name == "new_world_marker"),
        "replace_world must preserve the newly loaded world when Async physics was running"
    );
    assert!(
        !engine
            .world
            .entities
            .values()
            .any(|e| e.name == "old_world_marker"),
        "old lab-physics world must NEVER clobber the replaced world"
    );
    Ok(())
}
