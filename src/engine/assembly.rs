//! Install built-in simulation systems for live entities and streamable templates, and
//! provide an extensible [`SceneModuleRegistry`] for downstream scene modules.
use super::{MovementControls, Schedule};
use crate::scene::World;
use anyhow::Result;
use std::sync::Arc;

/// Pluggable engine assembly module registering scene hooks, hydrating authored components,
/// and installing fixed/frame simulation systems into a [`Schedule`].
pub trait SceneModule: Send + Sync {
    fn name(&self) -> &'static str;
    fn register_scene_hooks(&self) {}
    fn hydrate(&self, _world: &mut World) -> Result<()> {
        Ok(())
    }
    fn install_simulation(
        &self,
        _world: &World,
        _schedule: &mut Schedule,
        _movement: &mut MovementControls,
    ) -> Result<()> {
        Ok(())
    }
}

/// Ordered collection of [`SceneModule`] implementations assembled when loading or restoring
/// a scene. Engine core registers its built-in modules by default while allowing callers
/// to append custom modules without editing engine assembly code.
#[derive(Default)]
pub struct SceneModuleRegistry {
    modules: Vec<Arc<dyn SceneModule>>,
}

impl SceneModuleRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_core_modules(external_turntables: bool) -> Self {
        let mut reg = Self::new();
        reg.register(Arc::new(CoreSimulationModule {
            external_turntables,
            spring_owner: SpringOwner::Auto,
        }));
        reg
    }

    pub fn register(&mut self, module: Arc<dyn SceneModule>) -> &mut Self {
        self.modules.push(module);
        self
    }

    pub fn modules(&self) -> &[Arc<dyn SceneModule>] {
        &self.modules
    }

    pub fn register_hooks(&self) {
        for module in &self.modules {
            module.register_scene_hooks();
        }
    }

    pub fn hydrate_all(&self, world: &mut World) -> Result<()> {
        self.register_hooks();
        for module in &self.modules {
            module.hydrate(world)?;
        }
        Ok(())
    }

    pub fn install_all(
        &self,
        world: &World,
        schedule: &mut Schedule,
        movement: &mut MovementControls,
    ) -> Result<()> {
        self.register_hooks();
        for module in &self.modules {
            module.install_simulation(world, schedule, movement)?;
        }
        Ok(())
    }
}

/// Explicit policy for which movement subsystem owns the shared `SPRING` plate integrator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpringOwner {
    /// Prefer planar character mover when active, otherwise linear body integrator;
    /// if linear bodies are already live at startup without planar controls, linear claims first.
    #[default]
    Auto,
    Character,
    Linear,
}

struct CoreSimulationModule {
    external_turntables: bool,
    spring_owner: SpringOwner,
}

impl SceneModule for CoreSimulationModule {
    fn name(&self) -> &'static str {
        "core.simulation"
    }

    fn register_scene_hooks(&self) {
        register_core_scene_hooks();
    }

    fn hydrate(&self, world: &mut World) -> Result<()> {
        world.install_motion_providers(&[])?;
        restore_with(world, |_| None)
    }

    fn install_simulation(
        &self,
        world: &World,
        schedule: &mut Schedule,
        movement: &mut MovementControls,
    ) -> Result<()> {
        install_simulation_with_policy(
            world,
            schedule,
            movement,
            self.external_turntables,
            self.spring_owner,
        )
    }
}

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
    install_simulation_with_policy(
        world,
        schedule,
        movement,
        external_turntables,
        SpringOwner::Auto,
    )
}

fn needs_world_queries(world: &World) -> bool {
    world.can_spawn_component(crate::engine::MAP_PORTAL)
        || world.can_spawn_component(crate::physics::COLLIDER)
        || world.can_spawn_component(crate::physics::CAPSULE)
        || world.can_spawn_component(crate::physics::HEIGHTFIELD)
        || world.can_spawn_component(crate::animation::playback::ragdoll::OWNER)
}

pub(crate) fn install_simulation_with_policy(
    world: &World,
    schedule: &mut Schedule,
    movement: &mut MovementControls,
    external_turntables: bool,
    spring_owner: SpringOwner,
) -> Result<()> {
    register_core_scene_hooks();
    use crate::movement::{character::control, linear};
    let planar = world.can_spawn_component(control::CONTROL)
        || world.can_spawn_component(control::PLANAR_INTENT);
    let has_linear = world.can_spawn_component(linear::LINEAR_BODY);
    let eager_linear = match spring_owner {
        SpringOwner::Linear => has_linear,
        SpringOwner::Character => false,
        SpringOwner::Auto => !world
            .entities
            .component_owners(linear::LINEAR_BODY)
            .is_empty(),
    };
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
    } else if needs_world_queries(world) {
        crate::physics::world::queries::register_queries(schedule, control::clock())?;
    }
    // Keep the established order of character contacts followed by dormant regional cargo.
    if !eager_linear && has_linear {
        linear::register(schedule)?;
        movement.register(linear::DRIVER)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingModule(Arc<AtomicUsize>);
    impl SceneModule for CountingModule {
        fn name(&self) -> &'static str {
            "test.counting"
        }
        fn hydrate(&self, _world: &mut World) -> Result<()> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn install_simulation(
            &self,
            _world: &World,
            _schedule: &mut Schedule,
            _movement: &mut MovementControls,
        ) -> Result<()> {
            self.0.fetch_add(10, Ordering::Relaxed);
            Ok(())
        }
    }

    #[test]
    fn scene_module_registry_runs_core_and_custom_modules() -> Result<()> {
        let hits = Arc::new(AtomicUsize::new(0));
        let mut reg = SceneModuleRegistry::with_core_modules(false);
        reg.register(Arc::new(CountingModule(hits.clone())));
        assert_eq!(reg.modules().len(), 2);
        let mut world = World::default();
        let mut schedule = Schedule::default();
        let mut movement = MovementControls::default();
        reg.hydrate_all(&mut world)?;
        reg.install_all(&world, &mut schedule, &mut movement)?;
        assert_eq!(hits.load(Ordering::Relaxed), 11);
        Ok(())
    }
}
