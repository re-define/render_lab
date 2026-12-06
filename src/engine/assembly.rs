//! Install built-in simulation systems for live entities and streamable templates.
use super::{MovementControls, Schedule};
use crate::scene::World;
use anyhow::Result;
use std::sync::Arc;

/// Hydrate built-in components before a loader binds runtime systems.
pub(crate) fn restore(world: &mut World) -> Result<()> {
    register_core_scene_hooks();
    world.install_motion_providers(&[])?;
    restore_with(world, |_| None)
}
pub(crate) fn register_core_scene_hooks() {
    crate::physics::register_scene_hooks();
    crate::movement::register_scene_hooks();
    crate::animation::playback::register_scene_hooks();
    crate::render::clusters::archive::register_scene_cluster_loader();
}
pub(crate) fn restore_with(
    world: &mut World,
    resolve: impl Fn(&str) -> Option<Result<crate::render::clusters::archive::CookedAsset>>,
) -> Result<()> {
    crate::animation::playback::restore(world)?;
    crate::animation::runtime::hydrate(world)?;
    crate::render::clusters::archive::restore_with(world, resolve)?;
    super::transition::hydrate_portals(world)
}

pub(crate) fn prewarm(
    technique: &dyn crate::render::Technique,
    materials: &crate::render::MaterialPrograms,
    pipelines: &crate::rhi::PipelineLibrary,
    tasks: &rayon::ThreadPool,
) -> Result<crate::rhi::PipelineWarmup> {
    let mut shaders = Vec::new();
    technique.prewarm_shaders(&mut shaders);
    materials.prewarm_shaders(&mut shaders);
    pipelines.warm_shaders(&shaders, tasks)
}

pub(crate) fn install_simulation(
    world: &World,
    schedule: &mut Schedule,
    movement: &mut MovementControls,
    external_turntables: bool,
) -> Result<()> {
    register_core_scene_hooks();
    use crate::movement::{character::control, linear};
    let planar = world.can_spawn_component(control::CONTROL)
        || world.can_spawn_component(control::PLANAR_INTENT);
    let eager_linear = !world
        .entities
        .component_owners(linear::LINEAR_BODY)
        .is_empty();
    if eager_linear {
        linear::register(schedule)?;
        movement.register(linear::DRIVER)?;
    }
    if world.can_spawn_component(crate::physics::TURNTABLE) && !planar && !external_turntables {
        schedule.add_fixed_system(
            crate::engine::FixedDomain::from_movement_config(
                linear::CLOCK,
                crate::config::simulation::movement(),
            ),
            Arc::new(crate::physics::Turntables),
        )?;
    }
    crate::animation::playback::register(world, schedule)?;
    crate::animation::runtime::register_pose_graph_actors(world, schedule)?;
    if planar {
        control::install(world, schedule, control::clock())?;
        if world.can_spawn_component(control::CONTROL) {
            movement.register(control::DRIVER)?;
        }
    } else if world.can_spawn_component(crate::engine::MAP_PORTAL) {
        crate::physics::world::queries::register_queries(schedule, control::clock())?;
    }
    // Keep the established order of character contacts followed by dormant regional cargo.
    if !eager_linear && world.can_spawn_component(linear::LINEAR_BODY) {
        linear::register(schedule)?;
        movement.register(linear::DRIVER)?;
    }
    Ok(())
}
