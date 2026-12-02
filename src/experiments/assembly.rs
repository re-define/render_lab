//! Scene components select providers for both freshly constructed and restored worlds.
use super::*;
use crate::rhi::RayCapabilities;
use anyhow::ensure;

pub(super) enum Primary {
    Visibility,
    Exclusive,
    Simulation,
}
pub(super) struct Registration {
    pub key: &'static str,
    pub root_writers: &'static [crate::scene::RootWriter],
    pub primary: Primary,
    pub restore: Option<fn(&mut World) -> Result<()>>,
    pub install: fn(&World, &mut Assembly) -> Result<()>,
}

pub(super) struct Assembly {
    pub materials: MaterialPrograms,
    pub schedule: Schedule,
    pub movement: crate::engine::MovementControls,
    pub camera: Option<Camera>,
    pub camera_route: Option<crate::render::CameraRoute>,
    pub technique: Option<Arc<dyn Technique>>,
    pub visibility: composition::GeometryModules,
}

pub(super) const LIGHT_REGISTRY: &[crate::render::lighting::Registration] =
    &[restir::REGISTRATION, crate::render::ibl::REGISTRATION];

pub(super) static ROOT_PROVIDERS: std::sync::LazyLock<Vec<crate::scene::RootWriter>> =
    std::sync::LazyLock::new(|| {
        MODULES
            .iter()
            .flat_map(|m| m.root_writers.iter().copied())
            .collect()
    });
const MODULES: &[Registration] = &[
    vegetation::MODULE,
    effects::MODULE,
    super::hair::MODULE,
    cartoon::MODULE,
    vegetation::WIND_SYSTEM,
    motion::silver::MODULE,
    motion::silver::contact::MODULE,
    vegetation::streaming::MODULE,
    super::city::MODULE,
    super::citadel::MODULE,
    super::windward::MODULE,
    gaussian::MODULE,
    texture::MODULE,
];

pub(crate) struct SceneConfiguration {
    pub(crate) camera: Camera,
    pub(crate) camera_route: Option<crate::render::CameraRoute>,
    pub(crate) materials: Arc<MaterialPrograms>,
    pub(crate) schedule: Schedule,
    pub(crate) movement: crate::engine::MovementControls,
    pub(crate) technique: Arc<dyn Technique>,
}
impl SceneConfiguration {
    /// All live scene transitions must finish setup before replacing the published world.
    pub(super) fn for_engine(world: &World, engine: &Engine) -> Result<Self> {
        Self::for_context(
            world,
            &engine.tasks,
            engine.ray_caps,
            &engine.pipelines,
            Some(engine.cluster_pager.clone()),
        )
    }
    pub(crate) fn for_context(
        world: &World,
        tasks: &rayon::ThreadPool,
        caps: RayCapabilities,
        pipelines: &crate::rhi::PipelineLibrary,
        pager: Option<crate::render::clusters::SharedPagePool>,
    ) -> Result<Self> {
        let next = Self::prepare_with_pager(world, tasks, caps, pager)?;
        let mut shaders = Vec::new();
        next.technique.prewarm_shaders(&mut shaders);
        next.materials.prewarm_shaders(&mut shaders);
        pipelines.warm_shaders(&shaders, tasks)?;
        Ok(next)
    }
    pub fn restore(world: &mut World) -> Result<()> {
        world.install_motion_providers(&ROOT_PROVIDERS)?;
        crate::animation::playback::restore(world)?;
        world.hydrate_components::<super::transition::MapPortal>(super::transition::MAP_PORTAL)?;
        for &id in world
            .entities
            .component_owners(super::transition::MAP_PORTAL)
        {
            if let Some(portal) = world.typed_component::<super::transition::MapPortal>(
                id,
                super::transition::MAP_PORTAL,
            )? {
                portal.validate()?;
            }
        }
        super::transition::enable_character_sensors_if_portals(world)?;
        for m in MODULES {
            if let Some(restore) = m.restore
                && world.first_raw_component(m.key).is_some()
            {
                restore(world)?;
            }
        }
        Ok(())
    }
    #[cfg(test)]
    pub fn prepare(
        world: &World,
        tasks: &rayon::ThreadPool,
        caps: RayCapabilities,
    ) -> Result<Self> {
        Self::prepare_with_pager(world, tasks, caps, None)
    }
    pub(crate) fn prepare_with_pager(
        world: &World,
        tasks: &rayon::ThreadPool,
        caps: RayCapabilities,
        pager: Option<crate::render::clusters::SharedPagePool>,
    ) -> Result<Self> {
        let has = |key| world.first_raw_component(key).is_some();
        let has_clusters = has(crate::render::clusters::SETTING)
            || world.entities.values().any(|e| e.hierarchy.is_some());
        let active = MODULES.iter().filter(|m| has(m.key));
        let lights = LIGHT_REGISTRY
            .iter()
            .find(|r| has(r.key) && composition::enabled(world, r.feature));
        let mut owners = active
            .clone()
            .filter(|m| matches!(m.primary, Primary::Exclusive));
        if let Some(exclusive) = owners.next() {
            let other = owners
                .next()
                .map(|m| m.key)
                .or_else(|| {
                    active
                        .clone()
                        .find(|m| matches!(m.primary, Primary::Visibility))
                        .map(|m| m.key)
                })
                .or_else(|| has_clusters.then_some(crate::render::clusters::SETTING))
                .or_else(|| lights.map(|m| m.key));
            if let Some(other) = other {
                anyhow::bail!(
                    "incompatible primary render techniques: {} and {other}",
                    exclusive.key
                );
            }
        }
        for light in LIGHT_REGISTRY {
            if let Some(check) = light.validate_device
                && has(light.key)
                && composition::enabled(world, light.feature)
            {
                check(world, caps)?;
            }
        }
        if let Some((_, view)) = world.first_raw_component(crate::render::rays::VIEW) {
            ensure!(
                view.as_str() != Some("hardware") || caps.pipeline,
                "hardware inspection requires VK_KHR_ray_tracing_pipeline"
            );
        }
        let mut a = Assembly {
            materials: MaterialPrograms::default(),
            schedule: Schedule::default(),
            movement: Default::default(),
            camera: None,
            camera_route: None,
            technique: None,
            visibility: composition::GeometryModules::with_pager(pager),
        };
        // Region simulation templates may supply the first actor after assembly has completed.
        let can_spawn = |component: &str| {
            !world.entities.component_owners(component).is_empty()
                || world.regions.as_ref().is_some_and(|index| {
                    index
                        .prototypes
                        .iter()
                        .any(|p| p.interactive && p.entity.components.contains_key(component))
                })
        };
        use crate::movement::{character::control, linear};
        let planar = can_spawn(control::CONTROL) || can_spawn(control::PLANAR_INTENT);
        let eager_linear = !world
            .entities
            .component_owners(linear::LINEAR_BODY)
            .is_empty();
        if eager_linear {
            linear::register(&mut a.schedule)?;
            a.movement.register(linear::DRIVER)?;
        }
        if can_spawn(crate::physics::TURNTABLE) && !planar && !has(motion::silver::contact::SETTING)
        {
            a.schedule.add_fixed_system(
                crate::config::simulation::movement().clock(linear::CLOCK),
                Arc::new(crate::physics::Turntables),
            )?;
        }
        crate::animation::playback::register(world, &mut a.schedule)?;
        if planar {
            control::install(world, &mut a.schedule, control::clock())?;
            if can_spawn(control::CONTROL) {
                a.movement.register(control::DRIVER)?;
            }
        } else if !world
            .entities
            .component_owners(super::transition::MAP_PORTAL)
            .is_empty()
        {
            crate::physics::world::queries::register_queries(&mut a.schedule, control::clock())?;
        }
        // Keep the established order of character contacts followed by dormant regional cargo.
        if !eager_linear && can_spawn(linear::LINEAR_BODY) {
            linear::register(&mut a.schedule)?;
            a.movement.register(linear::DRIVER)?;
        }
        if has_clusters && composition::enabled(world, "forest") {
            a.visibility.clustered()?;
        }
        for m in active {
            (m.install)(world, &mut a)?;
        }
        a.movement.validate(world)?;
        a.schedule.restore_clocks(world)?;
        a.schedule.bind_transforms(world)?;
        let (technique, camera) = match a.technique {
            Some(technique) => (
                technique,
                a.camera
                    .ok_or_else(|| anyhow::anyhow!("primary experiment needs a camera"))?,
            ),
            None => composition::assemble(world, tasks, &mut a.materials, a.visibility, a.camera)?,
        };
        Ok(Self {
            camera,
            camera_route: a.camera_route,
            materials: Arc::new(a.materials),
            schedule: a.schedule,
            movement: a.movement,
            technique,
        })
    }
    pub fn apply_layers(mut self, e: &mut Engine) {
        self.camera = e.camera;
        self.apply(e);
    }
    pub fn apply(self, e: &mut Engine) {
        e.movement = self.movement;
        e.camera = self.camera;
        e.set_camera_route(self.camera_route);
        e.materials = self.materials;
        e.schedule = self.schedule;
        e.technique = self.technique;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn planar_ai_without_a_player_starts_from_live_entities_or_region_templates() -> Result<()> {
        use crate::{
            movement::character::{
                CHARACTER_BODY, CharacterBody,
                control::{self, PLANAR_INTENT, PlanarIntent},
            },
            physics::BoxCollider,
            scene::{
                Entity, MotionPolicy,
                regions::{Placement, Prototype, Residency, WorldIndex},
            },
        };
        use glam::{Mat4, Quat, Vec2, Vec3};
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
        let dt = control::clock().step.as_secs_f32();
        for streamed in [false, true] {
            let dir = tempfile::tempdir()?;
            let mut w = World::demo();
            let floor = w.spawn(Entity {
                local: Mat4::from_scale_rotation_translation(
                    Vec3::new(20., 1., 8.),
                    Quat::IDENTITY,
                    Vec3::new(4., -0.5, 0.),
                ),
                ..Default::default()
            });
            w.set_box_collider(floor, BoxCollider::default())?;
            // The standalone turntable registration must not duplicate the mover's system.
            w.set_turntable(floor, 0.)?;
            let actor = Entity {
                components: [
                    (
                        PLANAR_INTENT.into(),
                        serde_json::to_value(PlanarIntent {
                            velocity: Vec2::X * 2.,
                            facing: Quat::IDENTITY,
                        })?,
                    ),
                    (
                        CHARACTER_BODY.into(),
                        serde_json::to_value(CharacterBody::new(Vec3::ZERO))?,
                    ),
                    (
                        crate::scene::MOTION_POLICY.into(),
                        serde_json::to_value(MotionPolicy::DYNAMIC)?,
                    ),
                ]
                .into(),
                ..Default::default()
            };
            if streamed {
                w.regions = Some(Arc::new(WorldIndex::cook(
                    dir.path(),
                    vec![Prototype {
                        mesh: 1,
                        interactive: true,
                        entity: actor,
                    }],
                    [Placement::in_cell(0, 0, [0, 0], Mat4::IDENTITY)],
                )?));
                assert!(w.entities.component_owners(PLANAR_INTENT).is_empty());
            } else {
                w.spawn(actor);
            }
            assert!(w.entities.component_owners(control::CONTROL).is_empty());
            let mut scene = SceneConfiguration::prepare(&w, &pool, Default::default())?;
            assert!(scene.movement.candidates(&w).is_empty());
            let mut residency = Residency::open(&w)?;
            let mut w = Arc::new(w);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            loop {
                if let Some(rt) = &mut residency {
                    rt.advance_drivers(Arc::make_mut(&mut w), &[Vec3::ZERO], &scene.movement, dt)?;
                }
                scene.schedule.tick(&mut w, dt, &pool)?;
                if let Some(&id) = w.entities.component_owners(PLANAR_INTENT).first()
                    && let Some(result) = w.resolved_motion(id)?
                    && result.step >= 10
                {
                    assert_eq!(result.support, Some(floor));
                    assert!(result.root_local.w_axis.x > 0. && result.velocity.x > 0.);
                    break;
                }
                ensure!(
                    std::time::Instant::now() < deadline,
                    "AI failed to move (streamed={streamed})"
                );
                std::thread::yield_now();
            }
        }
        Ok(())
    }

    #[test]
    fn silver_and_linear_drivers_share_input_and_restore_selection() -> Result<()> {
        use crate::movement::{AnalogMove, linear::LinearBody};
        use crate::scene::{Entity, MotionPolicy};
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
        let mut world = motion::silver::scene()?;
        let actor = world.entities.component_owners(motion::silver::PLAYER)[0];
        let probe = world.spawn(Entity::default());
        world.set_linear_body(probe, LinearBody::default())?;
        world.set_motion_policy(probe, MotionPolicy::KINEMATIC)?;
        world.enable_linear_control(probe, 2.)?;
        SceneConfiguration::restore(&mut world)?;
        let mut scene = SceneConfiguration::prepare(&world, &pool, Default::default())?;
        assert!(scene.movement.candidates(&world).contains(&actor));
        assert!(scene.movement.candidates(&world).contains(&probe));
        scene.movement.select(&mut world, actor)?;
        scene.movement.apply_analog(
            &mut world,
            actor,
            AnalogMove {
                side: 0.,
                forward: 0.25,
            },
        )?;
        let initial = world.entities[&actor].local;
        let mut w = Arc::new(world);
        scene.schedule.tick(&mut w, 1. / 60., &pool)?;
        let moved = w.entities[&actor].local;
        assert_ne!(moved.w_axis, initial.w_axis);
        let world = Arc::make_mut(&mut w);
        scene.movement.select(world, probe)?;
        scene.movement.apply_analog(
            world,
            probe,
            AnalogMove {
                side: 0.25,
                forward: -0.5,
            },
        )?;
        assert_eq!(
            world.linear_body(probe)?.unwrap().target_velocity,
            glam::Vec3::new(0.5, 0., -1.0)
        );
        assert!(
            scene
                .movement
                .apply_analog(
                    world,
                    probe,
                    AnalogMove {
                        side: f32::NAN,
                        forward: 0.
                    }
                )
                .is_err()
        );
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("controllers.json");
        world.save_with_clocks(&path, &scene.schedule.checkpoints(world))?;
        let mut imported = World::load(&path)?;
        SceneConfiguration::restore(&mut imported)?;
        let mut copy = SceneConfiguration::prepare(&imported, &pool, Default::default())?;
        assert_eq!(copy.movement.target(&imported), Some(probe));
        let mut imported = Arc::new(imported);
        let many = rayon::ThreadPoolBuilder::new().num_threads(16).build()?;
        for _ in 0..4 {
            scene.schedule.tick(&mut w, 1. / 60., &pool)?;
            copy.schedule.tick(&mut imported, 1. / 60., &many)?;
        }
        assert_eq!(w.entities[&probe].local, imported.entities[&probe].local);
        assert!(
            w.entities[&actor]
                .local
                .abs_diff_eq(imported.entities[&actor].local, 1e-5)
        );
        let w = Arc::make_mut(&mut w);
        scene.movement.select(w, actor)?;
        assert_eq!(
            w.linear_body(probe)?.unwrap().target_velocity,
            glam::Vec3::ZERO
        );
        Ok(())
    }

    #[test]
    fn simulation_roles_are_resolved_before_workers_start() -> Result<()> {
        use crate::{
            movement::linear::LinearBody,
            scene::{Entity, MotionPolicy},
        };
        let mut world = World::default();
        let free = world.spawn(Entity::default());
        world.set_motion_policy(free, MotionPolicy::DYNAMIC)?;
        SceneConfiguration::restore(&mut world)?;
        assert!(world.linear_body(free)?.is_some());

        let animated = world.spawn(Entity {
            components: [(motion::silver::PLAYER.into(), serde_json::Value::Null)].into(),
            ..Default::default()
        });
        assert!(
            world
                .set_linear_body(animated, LinearBody::default())
                .is_err()
        );
        world.set_motion_policy(animated, MotionPolicy::DYNAMIC)?;
        assert!(
            world
                .install_motion_providers(&ROOT_PROVIDERS)
                .unwrap_err()
                .to_string()
                .contains("physics solver")
        );
        Ok(())
    }

    #[test]
    fn two_simulation_providers_cannot_claim_the_same_root() {
        let mut world = World::default();
        world.spawn(crate::scene::Entity {
            components: [
                (effects::SHARD.into(), serde_json::Value::Null),
                (crate::physics::TURNTABLE.into(), serde_json::Value::Null),
            ]
            .into(),
            ..Default::default()
        });
        let error = SceneConfiguration::restore(&mut world)
            .unwrap_err()
            .to_string();
        assert!(error.contains("conflicting root motion providers"));
        assert!(error.contains(effects::SHARD) && error.contains(crate::physics::TURNTABLE));
    }

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn failed_configuration_keeps_the_live_world_and_schedule() -> Result<()> {
        use crate::movement::linear::LinearBody;
        use crate::scene::{Entity, MotionPolicy};
        let mut w = World::demo();
        let body = w.spawn(Entity::default());
        w.set_linear_body(body, LinearBody::default())?;
        w.set_motion_policy(body, MotionPolicy::DYNAMIC)?;
        let mut engine = crate::experiments::open(w)?;
        engine.schedule.set_tick_rate(
            crate::movement::linear::CLOCK,
            crate::scene::TickRate::Hertz(30),
        )?;
        engine
            .schedule
            .tick(&mut engine.world, 0.01, &engine.tasks)?;
        let previous = engine.schedule.describe_clocks();
        crate::experiments::configure(&mut engine)?;
        assert_eq!(engine.schedule.describe_clocks(), previous);
        let live = Arc::make_mut(&mut engine.world);
        let id = live.spawn(Entity::default());
        live.set_motion_policy(id, MotionPolicy::DYNAMIC)?;
        let mut incompatible = Entity::default();
        for key in [texture::SETTING, gaussian::SETTING] {
            incompatible
                .components
                .insert(key.into(), serde_json::json!({}));
        }
        live.spawn(incompatible);
        let before = engine.world.clone();
        let clocks = engine.schedule.describe();
        assert!(crate::experiments::configure(&mut engine).is_err());
        assert!(Arc::ptr_eq(&before, &engine.world));
        assert!(engine.world.linear_body(id)?.is_none());
        assert_eq!(clocks, engine.schedule.describe());
        Ok(())
    }

    #[test]
    fn incompatible_primary_modules_are_rejected_before_assets_are_opened() {
        let mut world = World::default();
        let mut entity = crate::scene::Entity::default();
        for key in [texture::SETTING, gaussian::SETTING] {
            entity.components.insert(key.into(), serde_json::json!({}));
        }
        world.spawn(entity);
        let tasks = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let error = SceneConfiguration::prepare(&world, &tasks, Default::default())
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains(texture::SETTING) && error.contains(gaussian::SETTING));
    }
}
