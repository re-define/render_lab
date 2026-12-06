use super::*;
use crate::{
    assets::primitives::cube,
    render::{
        Camera, Forward, MaterialPrograms, Snapshot,
        pipeline::{
            build_frame_with_modules,
            modules::{NullParticleAlgorithm, PipelineModules},
        },
    },
    rhi::Backend,
    scene::{Entity, Instance, Material, Shading, World},
};
use glam::Quat;

fn particle_world(emitter: ParticleEmitter, origin: Vec3) -> Result<World> {
    let mut world = World::default();
    let mut entity = Entity {
        name: "Test Particle Emitter".into(),
        local: Mat4::from_translation(origin),
        ..Default::default()
    };
    entity
        .components
        .insert(PARTICLE_EMITTER.into(), serde_json::to_value(&emitter)?);
    world.spawn(entity);
    world.validate()?;
    Ok(world)
}

#[test]
fn particle_presets_and_validation_work() -> Result<()> {
    for preset in [
        ParticlePreset::Fireflies,
        ParticlePreset::Sparks,
        ParticlePreset::Embers,
        ParticlePreset::Snow,
        ParticlePreset::Fountain,
    ] {
        let emitter = ParticleEmitter::from_preset(preset);
        emitter.validate()?;
    }
    let mut bad = ParticleEmitter {
        max_particles: 4,
        ..Default::default()
    };
    assert!(bad.validate().is_err());
    bad.max_particles = 1024;
    bad.lifetime = [2.0, 1.0];
    assert!(bad.validate().is_err());
    Ok(())
}

#[test]
fn particle_algorithm_interface_can_be_swapped_in_pipeline_modules() -> Result<()> {
    let mut emitter = ParticleEmitter::from_preset(ParticlePreset::Sparks);
    emitter.burst = 64;
    emitter.burst_revision = 1;
    let world = particle_world(emitter, Vec3::ZERO)?;
    let camera = Camera {
        target: Vec3::ZERO,
        distance: 5.0,
        yaw: 0.0,
        pitch: 0.0,
        near_floor: 0.1,
    };
    let snap = Snapshot::new(
        &world,
        camera,
        [64, 64],
        Arc::new(MaterialPrograms::default()),
    )?;

    let gpu_modules = PipelineModules::default();
    let g_gpu = build_frame_with_modules(
        &snap,
        crate::render::Atlas::cached(&snap.scene)?,
        &gpu_modules,
        |_, _| Ok(()),
        |_, _| Ok(Default::default()),
        |_, _| Ok(()),
        |_, _| Ok(()),
    )?;
    assert!(
        g_gpu
            .passes
            .iter()
            .any(|p| p.name == "GPU particles: simulate")
    );
    assert!(
        g_gpu
            .passes
            .iter()
            .any(|p| p.name == "GPU particles: soft HDR shade")
    );
    assert!(g_gpu.blackboard.contains::<ParticleStatsSlot>());

    let null_modules = PipelineModules::default().with_particles(Arc::new(NullParticleAlgorithm));
    let g_null = build_frame_with_modules(
        &snap,
        crate::render::Atlas::cached(&snap.scene)?,
        &null_modules,
        |_, _| Ok(()),
        |_, _| Ok(Default::default()),
        |_, _| Ok(()),
        |_, _| Ok(()),
    )?;
    assert!(
        !g_null
            .passes
            .iter()
            .any(|p| p.name.starts_with("GPU particles:"))
    );
    assert!(!g_null.blackboard.contains::<ParticleStatsSlot>());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
fn gpu_particles_emit_simulate_render_and_occlude_on_gpu() -> Result<()> {
    let mut emitter = ParticleEmitter::from_preset(ParticlePreset::Fireflies);
    emitter.shape = EmitterShape::Sphere { radius: 0.35 };
    emitter.max_particles = 2048;
    emitter.emit_rate = 0.0;
    emitter.burst = 256;
    emitter.burst_revision = 1;
    emitter.lifetime = [0.25, 0.25];
    emitter.speed = [0.1, 0.25];
    emitter.size_start = 0.22;
    emitter.size_end = 0.22;
    emitter.color_start = [6.0, 4.0, 1.0, 1.0];
    emitter.color_end = [6.0, 4.0, 1.0, 1.0];
    emitter.fixed_dt = 0.05;

    let world = particle_world(emitter.clone(), Vec3::ZERO)?;
    let camera = Camera {
        target: Vec3::ZERO,
        distance: 4.5,
        yaw: 0.0,
        pitch: 0.0,
        near_floor: 0.1,
    };
    let extent = [128, 128];
    let materials = Arc::new(MaterialPrograms::default());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut gpu = Backend::open()?;
    let modules = PipelineModules::default();

    let mut run_frame = |w: &World| -> Result<(u64, usize)> {
        let snap = Snapshot::new(w, camera, extent, materials.clone())?;
        let graph = build_frame_with_modules(
            &snap,
            crate::render::Atlas::cached(&snap.scene)?,
            &modules,
            |g, t| Forward::default().draw_subset(g, t, &snap, |_| true),
            |_, _| Ok(Default::default()),
            |_, _| Ok(()),
            |_, _| Ok(()),
        )?;
        let frame = gpu.execute(graph.compile()?, &pool)?;
        let alive = frame
            .counters
            .iter()
            .find(|(label, _)| *label == &"Active particles")
            .map(|(_, count)| *count)
            .unwrap_or(0);
        // Count bright warm pixels rendered above the dark background (0x090d13).
        let lit = frame
            .pixels
            .chunks_exact(4)
            .filter(|px| px[2] > 40 && px[1] > 25)
            .count();
        Ok((alive, lit))
    };

    // Frame 0: burst spawns 256 GPU particles and composites visible HDR glow.
    let (alive0, lit0) = run_frame(&world)?;
    assert_eq!(
        alive0, 256,
        "burst should spawn exactly 256 particles on GPU"
    );
    assert!(
        lit0 > 20,
        "expected visible HDR particles, found {lit0} lit pixels"
    );

    // Frame 1: particles survive simulation and remain visible.
    let (alive1, lit1) = run_frame(&world)?;
    assert_eq!(
        alive1, 256,
        "particles should survive after 0.05s simulation step"
    );
    assert!(lit1 > 20, "simulated particles should remain visible");

    // Advance past 0.25s lifetime -> all particles must expire and compact to 0.
    let mut alive_after = alive1;
    for _ in 0..8 {
        let (a, _) = run_frame(&world)?;
        alive_after = a;
    }
    assert_eq!(
        alive_after, 0,
        "expired particles must compact down to 0 alive on GPU"
    );

    // Depth occlusion check: place an opaque wall directly between the camera and the emitter.
    let mut occluded_world = particle_world(
        ParticleEmitter {
            burst_revision: 2,
            ..emitter
        },
        Vec3::ZERO,
    )?;
    let wall_mesh = occluded_world.spawn(Entity {
        mesh: Some(Arc::new(cube())),
        ..Default::default()
    });
    let dark_mat = occluded_world.spawn(Entity {
        material: Some(Box::new(Material {
            shading: Shading::Pbr,
            base_color: [0.02, 0.02, 0.02, 1.0],
            roughness: 1.0,
            ..Default::default()
        })),
        ..Default::default()
    });
    occluded_world.spawn(Entity {
        local: Mat4::from_scale_rotation_translation(
            Vec3::new(8.0, 8.0, 0.2),
            Quat::IDENTITY,
            Vec3::new(0.0, 0.0, 2.0),
        ),
        instance: Some(Instance::new(wall_mesh, Some(dark_mat))),
        ..Default::default()
    });
    occluded_world.validate()?;

    let (alive_occ, lit_occ) = run_frame(&occluded_world)?;
    assert_eq!(alive_occ, 256);
    assert_eq!(
        lit_occ, 0,
        "opaque geometry in front of particles must occlude them via reverse-Z depth"
    );
    Ok(())
}
