//! Clean, high-visibility `motion-gym` test arena for Animation (UAF async workers + Motion
//! Warping + Foot/Hand IK + Physical Limbs), Physics (`lab-physics` thread + `GravityVolume`
//! low-gravity fields + Rigid Bodies + Springs + Turntables), and Mover (`VAULT_MANTLE`,
//! Coyote/Buffered jumping, slopes, obstacle geometry probing).

pub mod controller;
pub mod overlay;
pub mod uaf_eval;

use crate::{
    assets::primitives,
    engine::{Engine, SimulationThreadingMode},
    experiments::{assembly::Registration as SceneModule, cartoon, inspect::ControlGroup},
    movement::character::{CharacterBody, CharacterPhysics, MoverSettings},
    movement::linear::LinearBody,
    physics::{AngularBody, BoxCollider, BoxSurface, GravityVolume, SensorTracker, Spring},
    render::{
        Camera,
        accel::interface::{AccelSettings, SETTING as ACCEL_SETTING},
        denoise::{Denoise, DenoiserSettings, SETTING as DENOISE_SETTING},
        lighting::{
            diffuse_gi::{DiffuseGi, DiffuseGiSettings, SETTING as GI_SETTING},
            direct::{DirectSettings, SETTING as DIRECT_SETTING},
            ibl::{self, Source as IblSource},
            restir::{LightSource, RayBackend, Sampling},
        },
        post,
    },
    scene::{
        AlphaMode, Entity, Id, Instance, Light, LightKind, Material, MotionPolicy, ORDINARY,
        Shading, World,
    },
};
use anyhow::{Context, Result, bail, ensure};
use controller::{GYM_ACTOR, GYM_DRIVER, GymActor, GymController, GymRole, shared_state};
use glam::{Mat4, Quat, Vec3};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
use uaf_eval::{GymMotionBank, GymUafEvaluator};

pub(in crate::experiments) use overlay::OVERLAY;
pub use overlay::SETTING;

pub const DEFAULT_NPCS: usize = 4;
pub const MAX_NPCS: usize = 128;

pub(in crate::experiments) const MODULE: SceneModule = SceneModule {
    root_writers: &[crate::scene::RootWriter::new(
        GYM_ACTOR,
        MotionPolicy::DYNAMIC,
    )],
    key: SETTING,
    restore: Some(hydrate),
    install: |world, a| {
        let shared = shared_state();
        if let Ok(mut st) = shared.write() {
            st.actors.clear();
            st.focus_actor = world
                .entities
                .component_owners(GYM_ACTOR)
                .iter()
                .copied()
                .find(|&id| {
                    world
                        .typed_component::<GymActor>(id, GYM_ACTOR)
                        .ok()
                        .flatten()
                        .is_some_and(|act| act.role == GymRole::Player)
                });
        }
        let domain = controller::clock();
        a.movement.register(GYM_DRIVER)?;
        a.schedule.add_fixed_system(
            domain,
            Arc::new(GymController {
                shared: shared.clone(),
            }),
        )?;
        crate::movement::character::install(
            world,
            &mut a.schedule,
            CharacterPhysics::new(domain, &[GYM_ACTOR]).with_actor_component(GYM_ACTOR),
        )?;
        // Register native Chaos PhysicsSimCallback so `motion-gym` runs 100% on dedicated
        // PhysicsScene SoA + Cell-Partitioned BVH (ZERO `World` on `lab-physics` in Async mode!).
        let shared_cb = shared.clone();
        a.physics_callbacks.push(Arc::new(move |w| {
            Ok(Box::new(controller::GymPhysicsCallback::from_world(
                w,
                shared_cb.clone(),
            )?))
        }));
        a.native_replaced_fixed_keys.push(GYM_ACTOR);

        // Bind off-main-thread UAF worker evaluators for every GymActor in the world!
        let mut evaluators: Vec<Box<dyn crate::animation::UafActorEvaluator>> = Vec::new();
        for &id in world.entities.component_owners(GYM_ACTOR) {
            if let Some(actor) = world.typed_component::<GymActor>(id, GYM_ACTOR)? {
                let eval = GymUafEvaluator::bind(world, id, &actor.bones, shared.clone())?;
                evaluators.push(Box::new(eval));
            }
        }
        a.uaf_evaluators.extend(evaluators);

        // Clean elevated third-person camera looking across Hero + Vault Gallery + Low-G Zone.
        a.camera = Some(Camera {
            target: Vec3::new(0.0, 1.15, 1.5),
            distance: 9.2,
            yaw: 0.42,
            pitch: 0.34,
            near_floor: 0.08,
        });
        a.custom_camera = true;
        Ok(())
    },
};

fn hydrate(world: &mut World) -> Result<()> {
    world.hydrate_components::<GymActor>(GYM_ACTOR)?;
    Ok(())
}

/// Default `motion-gym` scene: 1 player-controlled Hero + 4 showcase demo NPCs
/// (Vault Gallery, Mantle Tower, 0.25g Low-Gravity Zone, Slopes & Turntable).
pub fn scene() -> Result<World> {
    scene_with_npcs(DEFAULT_NPCS)
}

/// Build `motion-gym` with 1 Hero + `npcs` additional showcase / crowd UAF actors (`0..=128`).
pub fn scene_with_npcs(npcs: usize) -> Result<World> {
    ensure!(
        npcs <= MAX_NPCS,
        "motion-gym supports 0..={MAX_NPCS} extra NPCs (requested {npcs})"
    );
    let mut w = cartoon::scene()?;
    let bank = GymMotionBank::shared()?;

    // Bind the initial imported Silver Wolf skeleton into the Hero root actor.
    let proto_bones: Vec<Id> = bank
        .bone_names
        .iter()
        .map(|name| {
            w.entities
                .iter()
                .find_map(|(&id, e)| (&e.name == name).then_some(id))
                .with_context(|| format!("missing Silver Wolf bone {name}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut skel_root = proto_bones[0];
    while let Some(parent) = w.entities[&skel_root].parent {
        skel_root = parent;
    }

    let hero_spawn = Vec3::new(0.0, 0.0, 1.5);
    let hero_yaw = std::f32::consts::FRAC_PI_2; // Facing East (+X) toward the Vault Gallery!
    let hero = w.spawn(Entity {
        name: "Gym Hero (Player)".into(),
        local: Mat4::from_rotation_translation(Quat::from_rotation_y(hero_yaw), hero_spawn),
        ..Default::default()
    });
    w.entities.get_mut(&skel_root).unwrap().parent = Some(hero);
    attach_gym_character(
        &mut w,
        hero,
        GymRole::Player,
        proto_bones.clone(),
        hero_spawn,
        hero_yaw,
    )?;

    // Record prototype actor subgraph nodes for zero-mesh-duplication crowd cloning.
    let proto_subgraph = collect_actor_subgraph(&w, hero);

    // Spawn showcase demo NPCs + optional scalable crowd runners for UAF multi-thread stress tests.
    let demo_specs: [(GymRole, Vec3, f32, &str); 4] = [
        (
            GymRole::VaultDemo,
            Vec3::new(5.2, 0.0, 0.0),
            std::f32::consts::FRAC_PI_2,
            "Demo: Motion-Warp Vault",
        ),
        (
            GymRole::MantleDemo,
            Vec3::new(8.0, 0.0, -7.2),
            std::f32::consts::PI,
            "Demo: Mantle Ledge Tower",
        ),
        (
            GymRole::LowGDemo,
            Vec3::new(-9.5, 0.0, -2.5),
            0.0,
            "Demo: 0.25g Low-Gravity",
        ),
        (
            GymRole::SlopeDemo,
            Vec3::new(0.5, 0.0, 5.5),
            0.0,
            "Demo: Slope Foot IK",
        ),
    ];

    for i in 0..npcs {
        let (role, pos, yaw, label) = if i < demo_specs.len() {
            let (r, p, y, n) = demo_specs[i];
            (r, p, y, n.to_string())
        } else {
            let lane = (i - demo_specs.len()) as u32;
            let angle = lane as f32 * 0.71;
            let radius = 15.5 + (lane % 4) as f32 * 1.4;
            let p = Vec3::new(angle.cos() * radius, 0.0, angle.sin() * radius);
            (
                GymRole::CrowdRunner { lane },
                p,
                angle + std::f32::consts::FRAC_PI_2,
                format!("UAF Crowd Runner #{lane}"),
            )
        };
        let (clone_root, clone_bones) = clone_silver_actor(
            &mut w,
            hero,
            &proto_subgraph,
            &proto_bones,
            &label,
            pos,
            yaw,
        )?;
        attach_gym_character(&mut w, clone_root, role, clone_bones, pos, yaw)?;
    }

    // Build clean, high-contrast Gym Arena geometry, colliders, gravity zones & rigid bodies.
    build_gym_arena(&mut w)?;

    // Configure clean, high-FPS lighting (bright procedural sky IBL + crisp sun + SIGMA/ReLAX + TAA).
    configure_gym_lighting(&mut w)?;

    // Marker settings entity activating `motion_gym::MODULE` and 3D `OVERLAY`.
    w.spawn(Entity {
        name: "Motion Gym settings".into(),
        components: [(
            SETTING.into(),
            serde_json::json!({
                "version": 1,
                "npcs": npcs,
            }),
        )]
        .into(),
        ..Default::default()
    });

    // Select Hero as default controlled actor.
    w.select_control_target(Some(hero));
    w.validate()?;
    Ok(w)
}

fn attach_gym_character(
    w: &mut World,
    id: Id,
    role: GymRole,
    bones: Vec<Id>,
    spawn_pos: Vec3,
    facing_yaw: f32,
) -> Result<()> {
    w.set_motion_policy(id, MotionPolicy::DYNAMIC)?;
    let mut body = CharacterBody::new(spawn_pos);
    // Crisp, fun jump impulse (~1.38 m in 1.0g, ~5.5 m in 0.25g Low-Gravity Zone).
    body.jump_impulse = body.particle.mass * 5.2;
    body.settings = MoverSettings {
        air_control: 0.42,
        coyote_window: 0.12,
        ..MoverSettings::default()
    };
    body.sensors = Some(SensorTracker::default());
    w.set_character_body(id, body)?;
    w.set_typed_component(
        id,
        GYM_ACTOR,
        GymActor::new(role, bones, spawn_pos, facing_yaw),
    );
    Ok(())
}

fn collect_actor_subgraph(w: &World, root: Id) -> Vec<Id> {
    let mut set = BTreeSet::new();
    for (&id, ent) in &w.entities {
        let mut cur = Some(id);
        while let Some(node) = cur {
            if node == root {
                set.insert(id);
                break;
            }
            cur = w.entities.get(&node).and_then(|e| e.parent);
        }
        if ent.skin.is_some() || ent.skin_binding.is_some() {
            set.insert(id);
        }
    }
    set.into_iter().collect()
}

fn clone_silver_actor(
    w: &mut World,
    proto_root: Id,
    subgraph: &[Id],
    proto_bones: &[Id],
    name: &str,
    pos: Vec3,
    yaw: f32,
) -> Result<(Id, Vec<Id>)> {
    let mut map: BTreeMap<Id, Id> = BTreeMap::new();
    for &old_id in subgraph {
        let mut ent = w.entities[&old_id].clone();
        ent.components = Default::default();
        if old_id == proto_root {
            ent.name = name.into();
            ent.local = Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), pos);
        }
        let new_id = w.spawn(ent);
        map.insert(old_id, new_id);
    }
    for &old_id in subgraph {
        let new_id = map[&old_id];
        let ent = w.entities.get_mut(&new_id).unwrap();
        if let Some(p) = ent.parent
            && let Some(&mapped) = map.get(&p)
        {
            ent.parent = Some(mapped);
        }
        if let Some(skin) = &mut ent.skin {
            for j in &mut skin.joints {
                if let Some(&mapped) = map.get(j) {
                    *j = mapped;
                }
            }
        }
        if let Some(binding) = &mut ent.skin_binding
            && let Some(&mapped) = map.get(binding)
        {
            *binding = mapped;
        }
    }
    let new_root = map[&proto_root];
    let new_bones: Vec<Id> = proto_bones.iter().map(|id| map[id]).collect();
    Ok((new_root, new_bones))
}

fn build_gym_arena(w: &mut World) -> Result<()> {
    let cube = primitives::spawn_mesh(w, "gym_cube", primitives::cube());
    let cyl = primitives::spawn_mesh(w, "gym_cylinder", primitives::taper(0.5));
    let floor_quad = primitives::spawn_mesh(w, "gym_floor_quad", uv_floor_mesh(48.0, 12.0));

    // 1 m ruler grid floor material (4 m tile repeated 12x across 48 m -> exact 1 m minor + 4 m major grid).
    let floor_mat = primitives::spawn_solid_material(
        w,
        "gym_floor_mat",
        Shading::Pbr,
        [0.92, 0.93, 0.95],
        0.0,
        0.86,
    );
    primitives::surface_texture(w, floor_mat, "gym_ruler_grid_tex", |u, v| {
        let gx = (u * 4.0).fract();
        let gz = (v * 4.0).fract();
        let major = !(0.014..=0.986).contains(&u) || !(0.014..=0.986).contains(&v);
        let minor = !(0.025..=0.975).contains(&gx) || !(0.025..=0.975).contains(&gz);
        let checker = (((u * 4.0).floor() as i32 + (v * 4.0).floor() as i32) & 1) == 0;
        if major {
            [86, 98, 114]
        } else if minor {
            [138, 146, 158]
        } else if checker {
            [202, 207, 214]
        } else {
            [184, 190, 198]
        }
    });

    let vault_mat = primitives::spawn_solid_material(
        w,
        "gym_vault_mat",
        Shading::Pbr,
        [0.16, 0.56, 0.78],
        0.05,
        0.48,
    );
    let stripe_mat = primitives::spawn_solid_material(
        w,
        "gym_stripe_mat",
        Shading::Pbr,
        [0.95, 0.96, 0.98],
        0.0,
        0.35,
    );
    let mantle_mat = primitives::spawn_solid_material(
        w,
        "gym_mantle_mat",
        Shading::Pbr,
        [0.85, 0.56, 0.18],
        0.05,
        0.52,
    );
    let danger_mat = primitives::spawn_solid_material(
        w,
        "gym_blocked_mat",
        Shading::Pbr,
        [0.82, 0.24, 0.24],
        0.05,
        0.50,
    );
    let slope_mat = primitives::spawn_solid_material(
        w,
        "gym_slope_mat",
        Shading::Pbr,
        [0.24, 0.68, 0.48],
        0.0,
        0.62,
    );
    let lowg_plat_mat = primitives::spawn_solid_material(
        w,
        "gym_lowg_plat_mat",
        Shading::Pbr,
        [0.22, 0.72, 0.86],
        0.15,
        0.35,
    );
    let rigid_mat = primitives::spawn_solid_material(
        w,
        "gym_rigid_mat",
        Shading::Pbr,
        [0.90, 0.42, 0.22],
        0.05,
        0.45,
    );
    let spring_mat = primitives::spawn_solid_material(
        w,
        "gym_spring_mat",
        Shading::Pbr,
        [0.92, 0.80, 0.20],
        0.2,
        0.35,
    );
    let turntable_mat = primitives::spawn_solid_material(
        w,
        "gym_turntable_mat",
        Shading::Pbr,
        [0.54, 0.44, 0.82],
        0.15,
        0.42,
    );
    let wall_mat = primitives::spawn_solid_material(
        w,
        "gym_wall_mat",
        Shading::Pbr,
        [0.64, 0.67, 0.72],
        0.0,
        0.82,
    );

    // Translucent cyan boundary volume marking the 0.25g Low-Gravity Zone.
    let lowg_vol_mat = w.spawn(Entity {
        name: "gym_lowg_volume_mat".into(),
        material: Some(Box::new(Material {
            base_color: [0.10, 0.78, 0.96, 0.16],
            metallic: 0.0,
            roughness: 0.25,
            alpha_mode: AlphaMode::Blend,
            ..Default::default()
        })),
        ..Default::default()
    });

    let spawn_solid = |w: &mut World,
                       name: &str,
                       center: Vec3,
                       size: Vec3,
                       rot: Quat,
                       mat: Id,
                       surface: BoxSurface|
     -> Result<Id> {
        let id = w.spawn(Entity {
            name: name.into(),
            local: Mat4::from_scale_rotation_translation(size, rot, center),
            instance: Some(Instance::new(cube, Some(mat))),
            components: [(ORDINARY.into(), true.into())].into(),
            ..Default::default()
        });
        w.set_motion_policy(id, MotionPolicy::FIXED_COLLIDER)?;
        w.set_box_collider(
            id,
            BoxCollider {
                surface,
                ..Default::default()
            },
        )?;
        Ok(id)
    };

    // Main 48m x 48m gym floor: UV-mapped visual ruler grid at y = 0 + solid collision slab below.
    let floor_collider = w.spawn(Entity {
        name: "Gym Floor Collider".into(),
        local: Mat4::from_scale_rotation_translation(
            Vec3::new(48.0, 1.0, 48.0),
            Quat::IDENTITY,
            Vec3::new(0.0, -0.5, 0.0),
        ),
        ..Default::default()
    });
    w.set_motion_policy(floor_collider, MotionPolicy::FIXED_COLLIDER)?;
    w.set_box_collider(floor_collider, BoxCollider::default())?;
    w.spawn(Entity {
        name: "Gym Floor Grid".into(),
        local: Mat4::IDENTITY,
        instance: Some(Instance::new(floor_quad, Some(floor_mat))),
        components: [(ORDINARY.into(), true.into())].into(),
        ..Default::default()
    });

    // Low perimeter curb walls (0.5 m tall) keeping rigid bodies inside the arena.
    for (name, c, s) in [
        (
            "North Curb",
            Vec3::new(0.0, 0.25, -23.75),
            Vec3::new(48.0, 0.5, 0.5),
        ),
        (
            "South Curb",
            Vec3::new(0.0, 0.25, 23.75),
            Vec3::new(48.0, 0.5, 0.5),
        ),
        (
            "East Curb",
            Vec3::new(23.75, 0.25, 0.0),
            Vec3::new(0.5, 0.5, 48.0),
        ),
        (
            "West Curb",
            Vec3::new(-23.75, 0.25, 0.0),
            Vec3::new(0.5, 0.5, 48.0),
        ),
    ] {
        spawn_solid(w, name, c, s, Quat::IDENTITY, wall_mat, BoxSurface::Solid)?;
    }

    // -------------------------------------------------------------------------
    // Zone A (North-Center): Auto-step stairs (0.14m) & Jump distance pads
    // -------------------------------------------------------------------------
    for step in 0..5 {
        let h = (step + 1) as f32 * 0.14;
        spawn_solid(
            w,
            &format!("Auto-Step #{step}"),
            Vec3::new(-1.5, h * 0.5, -5.0 - step as f32 * 0.55),
            Vec3::new(2.6, h, 0.55),
            Quat::IDENTITY,
            wall_mat,
            BoxSurface::Solid,
        )?;
    }
    // Elevated landing deck at the top of the stairs + 2.5m jump gap to second deck.
    spawn_solid(
        w,
        "Jump Deck A",
        Vec3::new(-1.5, 0.35, -8.8),
        Vec3::new(3.0, 0.70, 2.2),
        Quat::IDENTITY,
        wall_mat,
        BoxSurface::Platform,
    )?;
    spawn_solid(
        w,
        "Jump Deck B (2.5m gap)",
        Vec3::new(-1.5, 0.35, -13.5),
        Vec3::new(3.0, 0.70, 2.4),
        Quat::IDENTITY,
        vault_mat,
        BoxSurface::Platform,
    )?;

    // -------------------------------------------------------------------------
    // Zone B (East): Motion Warping Vault Gallery (0.65m / 0.95m / 1.20m)
    // -------------------------------------------------------------------------
    let vault_barriers = [
        ("Vault Barrier 0.65m (Low)", 7.0f32, 0.65f32, 0.35f32),
        ("Vault Barrier 0.95m (Standard)", 10.5f32, 0.95f32, 0.60f32),
        ("Vault Barrier 1.20m (Wide Skew)", 14.0f32, 1.20f32, 1.00f32),
    ];
    for (name, x, h, depth) in vault_barriers {
        spawn_solid(
            w,
            name,
            Vec3::new(x, h * 0.5, 0.0),
            Vec3::new(depth, h, 5.2),
            Quat::IDENTITY,
            vault_mat,
            BoxSurface::Solid,
        )?;
        // Bright top alignment strip (visual only, non-colliding) to verify Hand IK palm contact!
        w.spawn(Entity {
            name: format!("{name} Top Marker"),
            local: Mat4::from_scale_rotation_translation(
                Vec3::new(depth + 0.01, 0.025, 5.22),
                Quat::IDENTITY,
                Vec3::new(x, h + 0.012, 0.0),
            ),
            instance: Some(Instance::new(cube, Some(stripe_mat))),
            components: [(ORDINARY.into(), true.into())].into(),
            ..Default::default()
        });
    }

    // -------------------------------------------------------------------------
    // Zone C (North-East): Mantle Ledge Stair Tower (1.10m / 1.55m / 2.05m)
    //                      + Low-Ceiling Blocked Clearance Test
    // -------------------------------------------------------------------------
    spawn_solid(
        w,
        "Mantle Ledge 1.10m",
        Vec3::new(8.0, 0.55, -10.0),
        Vec3::new(3.6, 1.10, 2.8),
        Quat::IDENTITY,
        mantle_mat,
        BoxSurface::Platform,
    )?;
    spawn_solid(
        w,
        "Mantle Ledge 1.55m",
        Vec3::new(8.0, 0.775, -13.0),
        Vec3::new(3.6, 1.55, 2.8),
        Quat::IDENTITY,
        mantle_mat,
        BoxSurface::Platform,
    )?;
    spawn_solid(
        w,
        "Mantle Ledge 2.05m",
        Vec3::new(12.2, 1.025, -11.5),
        Vec3::new(3.4, 2.05, 4.0),
        Quat::IDENTITY,
        mantle_mat,
        BoxSurface::Platform,
    )?;
    // Headroom-blocked ledge (1.40m tall, ceiling only 0.85m above -> scanner rejects mantle!).
    spawn_solid(
        w,
        "Blocked Ledge (Headroom Test)",
        Vec3::new(13.2, 0.70, -6.5),
        Vec3::new(3.0, 1.40, 2.4),
        Quat::IDENTITY,
        danger_mat,
        BoxSurface::Platform,
    )?;
    spawn_solid(
        w,
        "Low Ceiling (0.85m Clearance)",
        Vec3::new(13.2, 2.45, -6.5),
        Vec3::new(3.2, 0.40, 2.6),
        Quat::IDENTITY,
        danger_mat,
        BoxSurface::Solid,
    )?;

    // -------------------------------------------------------------------------
    // Zone D (West): 0.25g Low-Gravity Zone + High Jump Platforms + Rigid Boxes
    // -------------------------------------------------------------------------
    let lowg_center = Vec3::new(-9.5, 4.5, 0.0);
    let lowg_size = Vec3::new(9.0, 9.0, 12.0);
    let lowg_zone = w.spawn(Entity {
        name: "Low-Gravity Zone (0.25g)".into(),
        local: Mat4::from_scale_rotation_translation(lowg_size, Quat::IDENTITY, lowg_center),
        instance: Some(Instance::new(cube, Some(lowg_vol_mat))),
        components: [(ORDINARY.into(), true.into())].into(),
        ..Default::default()
    });
    w.set_motion_policy(lowg_zone, MotionPolicy::FIXED_COLLIDER)?;
    w.set_box_collider(
        lowg_zone,
        BoxCollider {
            surface: BoxSurface::Sensor,
            ..Default::default()
        },
    )?;
    w.set_gravity_volume(
        lowg_zone,
        GravityVolume {
            gravity_scale: 0.25,
            gravity_override: None,
            air_drag: 0.04,
            air_control_override: Some(0.55),
            jump_impulse_scale: 1.0,
            priority: 10,
        },
    )?;

    // High platforms inside the 0.25g field (only reachable under low gravity!).
    spawn_solid(
        w,
        "Low-G Platform 2.6m",
        Vec3::new(-11.5, 2.45, -3.2),
        Vec3::new(3.2, 0.30, 3.2),
        Quat::IDENTITY,
        lowg_plat_mat,
        BoxSurface::Platform,
    )?;
    spawn_solid(
        w,
        "Low-G Platform 4.2m",
        Vec3::new(-11.5, 4.05, 2.6),
        Vec3::new(3.4, 0.30, 3.4),
        Quat::IDENTITY,
        lowg_plat_mat,
        BoxSurface::Platform,
    )?;

    // Dynamic rigid cubes inside the 0.25g Low-Gravity Zone (kick them to observe slow float!).
    for (i, pos) in [
        Vec3::new(-8.2, 1.2, -1.6),
        Vec3::new(-7.4, 2.2, 0.6),
        Vec3::new(-8.6, 1.6, 2.4),
        Vec3::new(-10.8, 3.2, -3.2),
    ]
    .into_iter()
    .enumerate()
    {
        spawn_dynamic_cube(
            w,
            &format!("Low-G Cube #{i}"),
            cube,
            rigid_mat,
            pos,
            0.58,
            12.0,
        )?;
    }

    // Reactive Spring pad inside Low-G zone!
    let lowg_spring = w.spawn(Entity {
        name: "Low-G Spring Pad".into(),
        local: Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 0.22, 2.0),
            Quat::IDENTITY,
            Vec3::new(-6.6, 0.11, 0.0),
        ),
        instance: Some(Instance::new(cube, Some(spring_mat))),
        components: [(ORDINARY.into(), true.into())].into(),
        ..Default::default()
    });
    w.set_motion_policy(lowg_spring, MotionPolicy::DYNAMIC)?;
    w.set_box_collider(lowg_spring, BoxCollider::default())?;
    w.set_spring(
        lowg_spring,
        Spring {
            rest_y: 0.11,
            mass: 22.0,
            stiffness: 6800.0,
            damping: 620.0,
            min_travel: -0.08,
            max_travel: 0.02,
            ..Default::default()
        },
    )?;

    // Rotating Turntable platform (south-west edge, 0.45 rad/s).
    let turntable = w.spawn(Entity {
        name: "Rotating Turntable".into(),
        local: Mat4::from_scale_rotation_translation(
            Vec3::new(3.6, 0.26, 3.6),
            Quat::IDENTITY,
            Vec3::new(-6.0, 0.13, 8.8),
        ),
        instance: Some(Instance::new(cyl, Some(turntable_mat))),
        components: [(ORDINARY.into(), true.into())].into(),
        ..Default::default()
    });
    w.set_motion_policy(turntable, MotionPolicy::MOVING_COLLIDER)?;
    w.set_box_collider(
        turntable,
        BoxCollider {
            surface: BoxSurface::Platform,
            ..Default::default()
        },
    )?;
    w.set_turntable(turntable, 0.45)?;

    // -------------------------------------------------------------------------
    // Zone E (South): Slopes (18° / 30° / 44° Walkable vs 58° Steep) + 1g Rigid Cubes
    // -------------------------------------------------------------------------
    let slopes = [
        ("Walkable Ramp 18 deg", -2.2f32, 18.0f32, slope_mat),
        ("Walkable Ramp 30 deg", 0.5f32, 30.0f32, slope_mat),
        ("Walkable Ramp 44 deg", 3.2f32, 44.0f32, slope_mat),
        ("Steep Unwalkable 58 deg", 6.0f32, 58.0f32, danger_mat),
    ];
    for (name, x, deg, mat) in slopes {
        let rad = deg.to_radians();
        let len = 4.2f32;
        let y = (len * 0.5) * rad.sin() - 0.08;
        spawn_solid(
            w,
            name,
            Vec3::new(x, y, 8.8),
            Vec3::new(2.2, 0.24, len),
            Quat::from_rotation_x(-rad),
            mat,
            BoxSurface::Solid,
        )?;
    }

    // Pushable 1.0g rigid cube pyramid for two-way Character <-> RigidBody impulse testing.
    for (i, pos) in [
        Vec3::new(9.5, 0.35, 7.5),
        Vec3::new(10.2, 0.35, 7.5),
        Vec3::new(9.85, 1.05, 7.5),
    ]
    .into_iter()
    .enumerate()
    {
        spawn_dynamic_cube(
            w,
            &format!("Normal-G Cube #{i}"),
            cube,
            rigid_mat,
            pos,
            0.65,
            18.0,
        )?;
    }

    Ok(())
}

fn uv_floor_mesh(size_m: f32, tile_repeats: f32) -> crate::scene::Mesh {
    let h = size_m * 0.5;
    let t = tile_repeats;
    crate::scene::Mesh {
        positions: vec![[-h, 0.0, -h], [-h, 0.0, h], [h, 0.0, h], [h, 0.0, -h]],
        normals: vec![[0.0, 1.0, 0.0]; 4],
        uv: vec![[0.0, 0.0], [0.0, t], [t, t], [t, 0.0]],
        indices: vec![0, 1, 2, 0, 2, 3],
        ..Default::default()
    }
}

fn spawn_dynamic_cube(
    w: &mut World,
    name: &str,
    mesh: Id,
    mat: Id,
    pos: Vec3,
    edge: f32,
    mass: f32,
) -> Result<Id> {
    let id = w.spawn(Entity {
        name: name.into(),
        local: Mat4::from_scale_rotation_translation(Vec3::splat(edge), Quat::IDENTITY, pos),
        instance: Some(Instance::new(mesh, Some(mat))),
        components: [(ORDINARY.into(), true.into())].into(),
        ..Default::default()
    });
    w.set_motion_policy(id, MotionPolicy::DYNAMIC)?;
    w.set_box_collider(id, BoxCollider::default())?;
    let i_diag = mass * edge * edge / 6.0;
    w.set_linear_body(
        id,
        LinearBody {
            mass,
            restitution: 0.25,
            ..LinearBody::default()
        },
    )?;
    w.set_angular_body(
        id,
        AngularBody {
            inertia: Vec3::splat(i_diag),
            momentum: Vec3::ZERO,
            torque: Vec3::ZERO,
        },
    )?;
    Ok(id)
}

fn configure_gym_lighting(w: &mut World) -> Result<()> {
    // Crisp high-angle sun for clear contact shadows under boots, barriers, and low-G cubes.
    let sun_dir = Vec3::new(-0.45, -0.82, -0.35).normalize();
    w.spawn(Entity {
        name: "Gym Sun".into(),
        local: Light::aiming(sun_dir)?,
        light: Some(Box::new(Light {
            color: [1.0, 0.97, 0.92],
            intensity: 4.0,
            angular_radius_degrees: 0.65,
            sky_fraction: 0.0,
            kind: LightKind::Directional,
            enabled: true,
        })),
        ..Default::default()
    });

    // Subtle cool cyan fill light inside the Low-Gravity Zone for clear visual identity.
    w.spawn(Entity {
        name: "Low-G Zone Glow".into(),
        local: Mat4::from_translation(Vec3::new(-9.5, 3.8, 0.0)),
        light: Some(Box::new(Light {
            color: [0.35, 0.85, 1.0],
            intensity: 95.0,
            angular_radius_degrees: 0.0,
            sky_fraction: 0.0,
            kind: LightKind::Point {
                range: 12.0,
                radius: 0.35,
            },
            enabled: true,
        })),
        ..Default::default()
    });

    w.spawn(Entity {
        name: "Gym Sky IBL".into(),
        components: [(
            ibl::SETTING.into(),
            serde_json::to_value(ibl::Settings {
                source: IblSource::Sky,
                sky: true,
                exposure: 0.72,
                turbidity: 2.2,
                ground_albedo: [0.36, 0.38, 0.40],
                ..ibl::Settings::default()
            })?,
        )]
        .into(),
        ..Default::default()
    });

    w.spawn(Entity {
        name: "Gym Direct Lighting".into(),
        components: [(
            DIRECT_SETTING.into(),
            serde_json::to_value(DirectSettings {
                enabled: true,
                sampling: Sampling::Restir,
                light_source: LightSource::Scene,
                candidates: 8,
                ..DirectSettings::default()
            })?,
        )]
        .into(),
        ..Default::default()
    });

    w.spawn(Entity {
        name: "Gym GI".into(),
        components: [(
            GI_SETTING.into(),
            serde_json::to_value(DiffuseGiSettings {
                mode: DiffuseGi::Single,
                ..DiffuseGiSettings::default()
            })?,
        )]
        .into(),
        ..Default::default()
    });

    w.spawn(Entity {
        name: "Gym Denoiser".into(),
        components: [(
            DENOISE_SETTING.into(),
            serde_json::to_value(DenoiserSettings {
                mode: Denoise::Relax,
            })?,
        )]
        .into(),
        ..Default::default()
    });

    w.spawn(Entity {
        name: "Gym Accel".into(),
        components: [(
            ACCEL_SETTING.into(),
            serde_json::to_value(AccelSettings {
                rays: RayBackend::Auto,
                mega_shadows: false,
                prefer_mega_shadows: true,
            })?,
        )]
        .into(),
        ..Default::default()
    });

    w.spawn(Entity {
        name: "Gym Temporal AA".into(),
        components: [(post::POST_MODE.into(), serde_json::json!("taa"))].into(),
        ..Default::default()
    });

    Ok(())
}

/// Interactive console commands: `gym status|debug [on|off]|jump|vault|tp <zone>|crowd <N>|reset`
pub(in crate::experiments) fn command(engine: &mut Engine, arg: &str) -> Result<String> {
    let mut parts = arg.split_whitespace();
    let sub = parts.next().unwrap_or("status");
    match sub {
        "status" => {
            let pm = engine.physics_metrics();
            let um = engine.uaf_metrics();
            let mode = match engine.threading_mode() {
                SimulationThreadingMode::Async => "Async (lab-physics)",
                SimulationThreadingMode::Lockstep => "Lockstep",
            };
            let actor_info = shared_state()
                .read()
                .ok()
                .and_then(|s| s.focus_actor.and_then(|id| s.actors.get(&id).cloned()))
                .map_or_else(
                    || "no active actor".to_string(),
                    |a| {
                        format!(
                            "{} · speed {:.2} m/s · vy {:.2} · {:.2}g · warp {:?}",
                            a.action.label(),
                            Vec3::new(a.velocity.x, 0.0, a.velocity.z).length(),
                            a.velocity.y,
                            a.gravity_scale,
                            a.active_warp_name
                        )
                    },
                );
            Ok(format!(
                "Motion Gym · Physics {mode} ({:.1} Hz, {:.3} ms) · UAF Main {:.3} ms / Workers {:.3} ms ({} actors) · {actor_info}",
                pm.actual_hz,
                pm.step_us as f64 / 1000.0,
                um.main_submit_us as f64 / 1000.0,
                um.worker_eval_us as f64 / 1000.0,
                um.actors_evaluated,
            ))
        }
        "debug" => {
            let st = shared_state();
            let mut guard = st.write().unwrap_or_else(|e| e.into_inner());
            let next = match parts.next() {
                Some("on") => true,
                Some("off") => false,
                None => !guard.debug_overlay,
                _ => bail!("gym debug [on|off]"),
            };
            guard.debug_overlay = next;
            Ok(format!(
                "Motion Gym 3D debug gizmos {}",
                if next { "on" } else { "off" }
            ))
        }
        "jump" => {
            let id = engine
                .movement
                .target(&engine.world)
                .context("no controlled gym actor")?;
            let world = Arc::make_mut(&mut engine.world);
            let mut actor = world
                .typed_component::<GymActor>(id, GYM_ACTOR)?
                .context("target is not a GymActor")?
                .into_owned();
            actor.jump_queued = true;
            world.set_typed_component(id, GYM_ACTOR, actor);
            Ok("Queued jump".into())
        }
        "vault" => {
            let id = engine
                .movement
                .target(&engine.world)
                .context("no controlled gym actor")?;
            let world = Arc::make_mut(&mut engine.world);
            let mut actor = world
                .typed_component::<GymActor>(id, GYM_ACTOR)?
                .context("target is not a GymActor")?
                .into_owned();
            actor.vault_queued = true;
            world.set_typed_component(id, GYM_ACTOR, actor);
            Ok("Queued obstacle Vault/Mantle probe".into())
        }
        "tp" | "reset" => {
            let zone = if sub == "reset" {
                "center"
            } else {
                parts.next().unwrap_or("center")
            };
            let (pos, yaw) = match zone {
                "center" => (Vec3::new(0.0, 0.0, 1.5), std::f32::consts::FRAC_PI_2),
                "vault" => (Vec3::new(5.8, 0.0, 0.0), std::f32::consts::FRAC_PI_2),
                "mantle" => (Vec3::new(8.0, 0.0, -7.8), std::f32::consts::PI),
                "lowg" => (Vec3::new(-9.5, 0.0, 0.0), 0.0),
                "slope" => (Vec3::new(0.5, 0.0, 5.5), 0.0),
                _ => bail!("gym tp [center|vault|mantle|lowg|slope]"),
            };
            let id = engine
                .movement
                .target(&engine.world)
                .context("no controlled gym actor")?;
            let world = Arc::make_mut(&mut engine.world);
            world.set_local(
                id,
                Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), pos),
            )?;
            if let Some(mut body) = world.character_body(id)? {
                body.reset_motion(pos);
                world.set_character_body(id, body)?;
            }
            if let Some(mut actor) = world
                .typed_component::<GymActor>(id, GYM_ACTOR)?
                .map(|a| a.into_owned())
            {
                actor.facing_yaw = yaw;
                actor.action = controller::GymAction::Locomotion;
                actor.warp.clear();
                world.set_typed_component(id, GYM_ACTOR, actor);
            }
            engine.camera.target = pos + Vec3::Y * 1.15;
            Ok(format!("Teleported hero to zone '{zone}' ({pos:?})"))
        }
        "crowd" => {
            let count: usize = parts
                .next()
                .context("gym crowd N (0..=128)")?
                .parse()
                .context("expected integer NPC count")?;
            let world = scene_with_npcs(count)?;
            engine.replace_world(world)?;
            Ok(format!("Rebuilt motion-gym with 1 hero + {count} UAF NPCs"))
        }
        _ => bail!(
            "gym [status|debug [on|off]|jump|vault|tp center|vault|mantle|lowg|slope|crowd N|reset]"
        ),
    }
}

/// Top scene toolbar buttons rendered in GPUI whenever `motion-gym` is active.
pub(in crate::experiments) fn controls(world: &World) -> Vec<ControlGroup> {
    if world.first_raw_component(SETTING).is_none() {
        return Vec::new();
    }
    let debug_on = shared_state().read().map_or(true, |s| s.debug_overlay);
    vec![
        ControlGroup {
            label: "Gym Actions".into(),
            buttons: vec![
                ("Jump", "gym jump".into(), false),
                ("Vault / Mantle", "gym vault".into(), false),
                (
                    "3D Gizmos",
                    format!("gym debug {}", if debug_on { "off" } else { "on" }),
                    debug_on,
                ),
            ],
        },
        ControlGroup {
            label: "Zones".into(),
            buttons: vec![
                ("Center", "gym tp center".into(), false),
                ("Vaults", "gym tp vault".into(), false),
                ("Mantle", "gym tp mantle".into(), false),
                ("Low-G 0.25g", "gym tp lowg".into(), false),
                ("Slopes", "gym tp slope".into(), false),
            ],
        },
        ControlGroup {
            label: "Threading & UAF".into(),
            buttons: vec![
                ("Async Physics", "physics async".into(), false),
                ("Lockstep", "physics lockstep".into(), false),
                ("5 Actors", "gym crowd 4".into(), false),
                ("17 Actors", "gym crowd 16".into(), false),
                ("65 Actors", "gym crowd 64".into(), false),
            ],
        },
    ]
}

/// Live telemetry lines displayed in Inspector -> Telemetry -> Scene Details.
pub(in crate::experiments) fn details(world: &World, target: Option<Id>) -> Vec<String> {
    if world.first_raw_component(SETTING).is_none() {
        return Vec::new();
    }
    let shared = shared_state();
    let Ok(guard) = shared.read() else {
        return Vec::new();
    };
    let actor_id = target.or(guard.focus_actor);
    let Some(a) = actor_id.and_then(|id| guard.actors.get(&id)) else {
        return vec![format!(
            "Motion Gym · {} UAF actors active",
            guard.actors.len()
        )];
    };
    let speed_xz = Vec3::new(a.velocity.x, 0.0, a.velocity.z).length();
    let warp_str = a
        .active_warp_name
        .as_deref()
        .unwrap_or(if a.apex_target.is_some() {
            "ready (press Space/F)"
        } else {
            "none"
        });
    vec![
        format!(
            "Gym · {} ({:.0}%) · {} · {:.2}g",
            a.action.label(),
            a.action_progress * 100.0,
            if a.grounded { "Grounded" } else { "Airborne" },
            a.gravity_scale,
        ),
        format!(
            "Vel XZ {:.2} m/s · Vy {:.2} m/s · Warp: {warp_str} · Obstacle {:.2} m",
            speed_xz, a.velocity.y, a.obstacle_height,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiments::assembly::SceneConfiguration;
    use crate::render::SceneExtractor;
    use crate::rhi::RayCapabilities;
    use rayon::ThreadPoolBuilder;

    #[test]
    fn motion_gym_builds_compiles_rdg_and_runs_vault_and_low_g_off_main_thread() -> Result<()> {
        let mut world = scene()?;
        world.validate()?;
        SceneConfiguration::restore(&mut world)?;
        let pool = Arc::new(ThreadPoolBuilder::new().num_threads(4).build()?);
        let mut cfg = SceneConfiguration::prepare(&world, &pool, RayCapabilities::default())?;
        assert_eq!(cfg.uaf_evaluators.len(), 1 + DEFAULT_NPCS);

        // Verify SceneExtractor + RDG graph compilation including Motion Gym debug overlay.
        let mut extractor = SceneExtractor::from_registry(cfg.snapshot_registry.clone());
        let mut uaf = crate::animation::UafAsyncRuntime::new();
        uaf.set_evaluators(std::mem::take(&mut cfg.uaf_evaluators));

        let mut arc_world = Arc::new(world);
        // Step 120 fixed ticks (2 seconds) so VaultDemo vaults over Barrier 1 and LowGDemo jumps!
        let mut saw_vault = false;
        let mut saw_low_g = false;
        let mut low_g_apex = 0.0f32;
        for step in 0..120 {
            cfg.schedule.tick(&mut arc_world, 1.0 / 60.0, &pool)?;
            if let Ok(st) = shared_state().read() {
                for a in st.actors.values() {
                    if a.role == GymRole::VaultDemo && a.action == controller::GymAction::Vaulting {
                        saw_vault = true;
                    }
                    if a.role == GymRole::LowGDemo {
                        if a.gravity_scale < 0.35 {
                            saw_low_g = true;
                        }
                        low_g_apex = low_g_apex.max(a.position.y);
                    }
                }
            }
            if step == 30 || step == 119 {
                let phys_snap = crate::engine::physics_thread::capture_physics_snapshot(
                    &arc_world,
                    1,
                    step as u64 + 1,
                    1.0 / 60.0,
                    Default::default(),
                    &BTreeMap::new(),
                );
                let batch = uaf.evaluate_sync(
                    &phys_snap,
                    crate::animation::SimLodConfig::default(),
                    1.0 / 60.0,
                    &pool,
                );
                assert_eq!(batch.actors_evaluated, 1 + DEFAULT_NPCS);

                let overrides = crate::render::RenderPoseOverrides {
                    revision: step as u64 + 1,
                    locals: Vec::new(),
                    poses: batch
                        .poses
                        .iter()
                        .map(|p| (p.revision, p.layout.clone(), p.locals.clone()))
                        .collect(),
                };
                let snap = extractor.snapshot_with_overrides(
                    &arc_world,
                    cfg.camera,
                    [320, 180],
                    cfg.materials.clone(),
                    Some(&overrides),
                )?;
                let plan = cfg.technique.build(&snap)?.compile()?;
                assert!(!plan.graph.passes.is_empty());
            }
        }
        assert!(
            saw_vault,
            "VaultDemo should execute a Motion-Warped vault over the East barrier"
        );
        assert!(
            saw_low_g,
            "LowGDemo should be inside the 0.25g GravityVolume"
        );
        assert!(
            low_g_apex > 2.0,
            "LowGDemo should soar high (>2.0m) in 0.25g low gravity, reached {low_g_apex:.2}m"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan GPU"]
    fn motion_gym_renders_cleanly_and_offloads_main_thread_on_gpu() -> Result<()> {
        let save_png = |path: &std::path::Path, w: u32, h: u32, bgra: &[u8]| -> Result<()> {
            let mut rgba = vec![0u8; (w * h * 4) as usize];
            for (dst, src) in rgba.chunks_exact_mut(4).zip(bgra.chunks_exact(4)) {
                dst[0] = src[2];
                dst[1] = src[1];
                dst[2] = src[0];
                dst[3] = 255;
            }
            image::save_buffer(path, &rgba, w, h, image::ColorType::Rgba8)?;
            Ok(())
        };

        let out_dir = std::env::var("MOTION_GYM_CAPTURE_DIR").ok();
        let extent = [1280, 720];

        // 1. Default 5-actor overview + Vault + Low-G captures on RTX 5070 in Async mode!
        let mut engine = crate::experiments::open(scene()?)?;
        engine.set_threading_mode(SimulationThreadingMode::Async)?;
        engine.set_substep_interpolation(true);

        // Let Async lab-physics + UAF workers advance ~1.2s so demos are mid-Vault & mid-Low-G jump.
        let mut last_frame = None;
        for _ in 0..45 {
            assert!(engine.tick(1.0 / 60.0, extent)?);
            let frame = engine
                .wait_frame(std::time::Duration::from_secs(15))
                .context("overview frame timeout")?
                .map_err(anyhow::Error::msg)?;
            last_frame = Some(frame);
            std::thread::sleep(std::time::Duration::from_millis(16));
        }
        let overview = last_frame.take().context("missing overview frame")?;
        let mean_luma: f64 = overview
            .pixels
            .chunks_exact(4)
            .map(|p| 0.2126 * f64::from(p[2]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[0]))
            .sum::<f64>()
            / (extent[0] as f64 * extent[1] as f64);
        assert!(
            mean_luma > 25.0 && mean_luma < 245.0,
            "unexpected motion-gym brightness {mean_luma:.1}"
        );
        if let Some(dir) = &out_dir {
            let dir = std::path::Path::new(dir);
            std::fs::create_dir_all(dir)?;
            save_png(
                &dir.join("motion_gym_overview.png"),
                extent[0],
                extent[1],
                &overview.pixels,
            )?;

            // Close-up on East Vault Gallery!
            engine.camera = Camera {
                target: Vec3::new(9.5, 1.0, 0.0),
                distance: 8.2,
                yaw: 0.48,
                pitch: 0.26,
                near_floor: 0.08,
            };
            for _ in 0..12 {
                assert!(engine.tick(1.0 / 60.0, extent)?);
                let frame = engine
                    .wait_frame(std::time::Duration::from_secs(15))
                    .context("vault frame timeout")?
                    .map_err(anyhow::Error::msg)?;
                last_frame = Some(frame);
                std::thread::sleep(std::time::Duration::from_millis(16));
            }
            save_png(
                &dir.join("motion_gym_vault.png"),
                extent[0],
                extent[1],
                &last_frame.as_ref().unwrap().pixels,
            )?;

            // Close-up on West 0.25g Low-Gravity Zone + rigid boxes + high platforms!
            engine.camera = Camera {
                target: Vec3::new(-9.5, 2.0, 0.0),
                distance: 11.5,
                yaw: -0.65,
                pitch: 0.24,
                near_floor: 0.08,
            };
            for _ in 0..12 {
                assert!(engine.tick(1.0 / 60.0, extent)?);
                let frame = engine
                    .wait_frame(std::time::Duration::from_secs(15))
                    .context("lowg frame timeout")?
                    .map_err(anyhow::Error::msg)?;
                last_frame = Some(frame);
                std::thread::sleep(std::time::Duration::from_millis(16));
            }
            save_png(
                &dir.join("motion_gym_lowg.png"),
                extent[0],
                extent[1],
                &last_frame.as_ref().unwrap().pixels,
            )?;
        }
        drop(engine);

        // 2. 65-actor (1 Hero + 64 UAF Crowd) Main-Thread offload benchmark: Lockstep vs Async!
        let bench_mode = |mode: SimulationThreadingMode| -> Result<(f64, f64, f64, f64)> {
            let mut e = crate::experiments::open(scene_with_npcs(64)?)?;
            e.set_threading_mode(mode)?;
            let mut main_samples = Vec::new();
            let mut extract_samples = Vec::new();
            for i in 0..48 {
                assert!(e.tick(1.0 / 60.0, [1280, 720])?);
                let f = e
                    .wait_frame(std::time::Duration::from_secs(15))
                    .context("bench timeout")?
                    .map_err(anyhow::Error::msg)?;
                if i >= 12 {
                    main_samples.push(f.profile.main_ms);
                    extract_samples.push(f.profile.extract_ms);
                }
            }
            main_samples.sort_by(f64::total_cmp);
            extract_samples.sort_by(f64::total_cmp);
            let p50_main = main_samples[main_samples.len() / 2];
            let p50_ext = extract_samples[extract_samples.len() / 2];
            let pm = e.physics_metrics();
            let um = e.uaf_metrics();
            let st = pm.streaming;
            if mode == SimulationThreadingMode::Async {
                assert!(
                    e.is_native_physics_running(),
                    "motion-gym Async mode must run on dedicated Chaos Native PhysicsScene (zero World)"
                );
                assert!(
                    st.native_solver,
                    "PhysicsSnapshot telemetry must report native_solver=true"
                );
                assert!(
                    e.physics_snapshot().spatial.is_some(),
                    "Native PhysicsScene must publish PartitionedSpatialSnapshot"
                );
            }
            eprintln!(
                "MOTION_GYM_65_ACTORS mode={mode:?} native={} main_p50={p50_main:.3}ms extract_p50={p50_ext:.3}ms phys_step={:.3}ms phys_hz={:.1} cells={} static={}(over {}) dyn={}(sleep {}) uaf_main_submit={:.3}ms uaf_worker={:.3}ms actors={}",
                st.native_solver,
                pm.step_us as f64 / 1000.0,
                pm.actual_hz,
                st.resident_cells,
                st.static_boxes,
                st.oversized_boxes,
                st.dynamic_bodies,
                st.sleeping_bodies,
                um.main_submit_us as f64 / 1000.0,
                um.worker_eval_us as f64 / 1000.0,
                um.actors_evaluated,
            );
            Ok((
                p50_main,
                p50_ext,
                um.main_submit_us as f64 / 1000.0,
                um.worker_eval_us as f64 / 1000.0,
            ))
        };

        let (lock_main, _, _, _) = bench_mode(SimulationThreadingMode::Lockstep)?;
        let (async_main, _, uaf_submit, _) = bench_mode(SimulationThreadingMode::Async)?;
        assert!(
            async_main < lock_main,
            "Async mode should reduce Main Thread time vs Lockstep for 65 actors: async={async_main:.3}ms vs lockstep={lock_main:.3}ms"
        );
        assert!(
            uaf_submit < 1.0,
            "UAF Main Thread submit must remain sub-millisecond, got {uaf_submit:.3}ms"
        );
        Ok(())
    }
}
