//! Seamless asynchronous map preloading, atomic world handoff, and spatial `MapPortal` triggers.
use crate::{
    engine::{Engine, MovementControls, Schedule},
    movement::character::CHARACTER_BODY,
    physics::{BoxCollider, BoxSurface, SensorPhase, SensorTracker},
    render::{Camera, CameraRoute, MaterialPrograms, Technique, clusters::SharedPagePool, post},
    rhi::{PipelineLibrary, RayCapabilities},
    scene::{Entity, Id, MotionPolicy, World, regions::Residency},
};
use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Quat, Vec3};
use rayon::ThreadPool;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeSet, HashMap},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

pub const MAP_PORTAL: &str = "engine.map_portal";
const LEGACY_MAP_PORTAL: &str = "lab.map_portal";

fn default_preload_distance() -> f32 {
    96.0
}

fn default_preserve_motion() -> bool {
    true
}

/// Factory constructing a fresh [`crate::movement::PhysicsSimCallback`] from an authoritative
/// [`World`] whenever the dedicated `lab-physics` thread starts or restarts.
pub type PhysicsCallbackFactory =
    Arc<dyn Fn(&World) -> Result<Box<dyn crate::movement::PhysicsSimCallback>> + Send + Sync>;

/// Assembled runtime state prepared for a `World` before atomic publication into [`Engine`].
pub struct ConfiguredWorld {
    pub snapshot_registry: crate::render::SnapshotRegistry,
    pub camera: Camera,
    pub camera_route: Option<CameraRoute>,
    pub materials: Arc<MaterialPrograms>,
    pub schedule: Schedule,
    pub movement: MovementControls,
    pub technique: Arc<dyn Technique>,
    pub post_mode: Option<post::Mode>,
    pub uaf_evaluators: Vec<Box<dyn crate::animation::UafActorEvaluator>>,
    pub physics_callbacks: Vec<PhysicsCallbackFactory>,
    pub native_replaced_fixed_keys: Vec<&'static str>,
}

impl ConfiguredWorld {
    pub fn apply_layers(mut self, e: &mut Engine) {
        self.camera = e.camera;
        self.post_mode = None;
        self.apply(e);
    }

    pub fn apply(self, e: &mut Engine) {
        let was_async = e.threading_mode() == crate::engine::SimulationThreadingMode::Async;
        let _ = e.stop_physics_thread();
        e.extraction.install_registry(self.snapshot_registry);
        e.movement = self.movement;
        e.camera = self.camera;
        e.set_camera_route(self.camera_route);
        e.materials = self.materials;
        e.schedule = self.schedule;
        e.technique = self.technique;
        e.set_uaf_evaluators(self.uaf_evaluators);
        e.set_physics_callbacks(self.physics_callbacks, self.native_replaced_fixed_keys);
        if let Some(mode) = self.post_mode {
            let effective = if mode.uses_ngx() && e.dlss_unavailable().is_some() {
                post::Mode::Taa
            } else {
                mode
            };
            let _ = e.select_post(effective);
        }
        if was_async {
            let _ = e.start_physics_thread();
        }
    }
}

/// Shared GPU/worker context passed to [`WorldLoader::configure`] during synchronous and background transitions.
#[derive(Clone)]
pub struct TransitionContext {
    pub tasks: Arc<ThreadPool>,
    pub ray_caps: RayCapabilities,
    pub pipelines: Arc<PipelineLibrary>,
    pub(crate) pager: Option<SharedPagePool>,
}

/// Application-supplied world loader and assembler invoked on background transition threads.
pub trait WorldLoader: Send + Sync {
    fn list_targets(&self) -> Vec<&'static str> {
        vec!["demo"]
    }
    fn load_target(&self, target: &str) -> Result<World>;
    fn restore(&self, world: &mut World) -> Result<()>;
    fn configure(&self, world: &World, ctx: &TransitionContext) -> Result<ConfiguredWorld>;
    /// Lifecycle hook called on the main thread right before an active world is unloaded.
    fn on_unload(&self, engine: &mut Engine) {
        engine.audio.stop_all();
    }
    /// Lifecycle hook called on the main thread right after the replacement world is installed.
    fn on_loaded(&self, _engine: &mut Engine) {}
}

/// Built-in engine-only loader used when [`Engine::new`] runs without an experiment host.
pub(crate) struct DefaultWorldLoader;

impl WorldLoader for DefaultWorldLoader {
    fn load_target(&self, target: &str) -> Result<World> {
        if target == "demo" {
            Ok(World::demo())
        } else {
            World::load(std::path::Path::new(target))
        }
    }

    fn restore(&self, world: &mut World) -> Result<()> {
        super::assembly::restore(world)
    }

    fn configure(&self, world: &World, ctx: &TransitionContext) -> Result<ConfiguredWorld> {
        let features = crate::render::features::RenderFeatureRegistry::builtin();
        features.validate_device(world, ctx.ray_caps)?;
        crate::render::lighting::validate_device(world, ctx.ray_caps)?;
        let mut schedule = Schedule::default();
        let mut movement = MovementControls::default();
        super::assembly::install_simulation(world, &mut schedule, &mut movement, false)?;
        let mut materials = MaterialPrograms::default();
        let mut geometry =
            crate::render::pipeline::composition::GeometryModules::with_pager(ctx.pager.clone());
        features.install_all(
            world,
            &mut crate::render::features::RenderFeatureContext {
                materials: &mut materials,
                schedule: &mut schedule,
                geometry: &mut geometry,
                ray_caps: ctx.ray_caps,
            },
        )?;
        movement.validate(world)?;
        schedule.restore_clocks(world)?;
        schedule.bind_transforms(world)?;
        let lights = crate::render::lighting::LightStack::open_modules(
            world,
            &materials,
            &ctx.tasks,
            Default::default(),
            crate::render::lighting::default_color_revision,
            |_, _, _, _| Ok(()),
        )?;
        let (lights, light_camera) = lights.map_or((None, None), |(l, c)| (Some(l), Some(c)));
        let camera = match light_camera {
            Some(c) => c,
            None => Camera::fit(world)?,
        };
        let technique = geometry.finish(
            lights,
            crate::render::pipeline::composition::RenderHooks {
                color_revision: crate::render::lighting::default_color_revision,
                overlays: |_, _, _, _| Ok(()),
            },
        );
        let materials = Arc::new(materials);
        super::assembly::prewarm(technique.as_ref(), &materials, &ctx.pipelines, &ctx.tasks)?;
        Ok(ConfiguredWorld {
            snapshot_registry: features.snapshot_registry()?,
            camera,
            camera_route: None,
            materials,
            schedule,
            movement,
            technique,
            post_mode: post::configured_mode(world)?,
            uaf_evaluators: Vec::new(),
            physics_callbacks: Vec::new(),
            native_replaced_fixed_keys: Vec::new(),
        })
    }
}

/// Authored spatial sensor volume that preloads a target map on approach and switches seamlessly on entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MapPortal {
    pub target: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spawn_origin: Option<[i64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spawn_position: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spawn_yaw: Option<f32>,
    #[serde(default = "default_preload_distance")]
    pub preload_distance: f32,
    #[serde(default = "default_preserve_motion")]
    pub preserve_motion: bool,
}

impl MapPortal {
    pub fn new(target: impl Into<String>) -> Self {
        Self {
            target: target.into(),
            spawn_origin: None,
            spawn_position: None,
            spawn_yaw: None,
            preload_distance: default_preload_distance(),
            preserve_motion: default_preserve_motion(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.target.trim().is_empty(),
            "portal target cannot be empty"
        );
        ensure!(
            self.preload_distance.is_finite() && self.preload_distance >= 0.,
            "portal preload_distance must be finite and non-negative"
        );
        ensure!(
            self.spawn_position
                .is_none_or(|p| Vec3::from(p).is_finite()),
            "portal spawn_position must be finite"
        );
        ensure!(
            self.spawn_yaw.is_none_or(f32::is_finite),
            "portal spawn_yaw must be finite"
        );
        Ok(())
    }

    pub fn destination(&self) -> TransitionDestination {
        TransitionDestination {
            spawn_origin: self.spawn_origin,
            spawn_position: self.spawn_position,
            spawn_yaw: self.spawn_yaw,
            preserve_motion: self.preserve_motion,
        }
    }
}

/// Spawn a sensor-backed `MapPortal` entity and ensure controlled character bodies track sensors.
pub fn spawn_portal(
    world: &mut World,
    name: impl Into<String>,
    local: Mat4,
    portal: MapPortal,
) -> Result<Id> {
    portal.validate()?;
    let id = world.spawn(Entity {
        name: name.into(),
        local,
        ..Default::default()
    });
    world.set_box_collider(
        id,
        BoxCollider {
            surface: BoxSurface::Sensor,
            ..Default::default()
        },
    )?;
    world.set_motion_policy(id, MotionPolicy::FIXED_COLLIDER)?;
    world.set_typed_component(id, MAP_PORTAL, portal);
    enable_character_sensors(world)?;
    Ok(id)
}

/// Hydrate and validate serialized `MapPortal` components (including legacy `"lab.map_portal"` keys).
pub fn hydrate_portals(world: &mut World) -> Result<()> {
    let legacy_ids = world.entities.component_owners(LEGACY_MAP_PORTAL).to_vec();
    for id in legacy_ids {
        if let Some(raw) = world
            .entities
            .get_mut(&id)
            .and_then(|e| e.components.remove(LEGACY_MAP_PORTAL))
        {
            let portal: MapPortal = serde_json::from_value(raw)?;
            world.set_typed_component(id, MAP_PORTAL, portal);
        }
    }
    world.hydrate_components::<MapPortal>(MAP_PORTAL)?;
    for &id in world.entities.component_owners(MAP_PORTAL) {
        if let Some(portal) = world.typed_component::<MapPortal>(id, MAP_PORTAL)? {
            portal.validate()?;
        }
    }
    enable_character_sensors_if_portals(world)?;
    Ok(())
}

pub(crate) fn enable_character_sensors(world: &mut World) -> Result<()> {
    let actors = world.entities.component_owners(CHARACTER_BODY).to_vec();
    for actor in actors {
        if let Some(mut body) = world.character_body(actor)?
            && body.sensors.is_none()
        {
            body.sensors = Some(SensorTracker::default());
            world.set_character_body(actor, body)?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TransitionDestination {
    pub spawn_origin: Option<[i64; 2]>,
    pub spawn_position: Option<[f32; 3]>,
    pub spawn_yaw: Option<f32>,
    pub preserve_motion: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransitionPhase {
    Preloading,
    StreamingSpawn {
        pending_pages: usize,
        missing_cells: usize,
    },
    Ready,
    Failed(String),
}

#[derive(Clone, Debug)]
pub struct TransitionStatus {
    pub target: String,
    pub phase: TransitionPhase,
    pub commit_when_ready: bool,
    pub elapsed_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransitionOutcome {
    Pending,
    Committed,
}

#[derive(Clone, Copy)]
struct CarriedTraveler {
    planar_speed: f32,
    camera_yaw: f32,
    camera_pitch: f32,
}

pub(crate) struct PreparedScene {
    pub world: World,
    pub residency: Option<Residency>,
    pub config: ConfiguredWorld,
    pub pager: Option<SharedPagePool>,
}

struct SharedJob {
    target: String,
    dest: TransitionDestination,
    started: Instant,
    cancelled: AtomicBool,
    phase: Mutex<TransitionPhase>,
    ready: Mutex<Option<PreparedScene>>,
}

#[derive(Default)]
pub(crate) struct MapTransition {
    job: Option<Arc<SharedJob>>,
    worker: Option<JoinHandle<()>>,
    retired_workers: Vec<JoinHandle<()>>,
    pub(crate) commit_when_ready: bool,
    inside_portals: BTreeSet<Id>,
    /// None for an explicit console or API request.
    source_portal: Option<Id>,
    source_incarnation: u64,
    approach_local: Option<Vec3>,
    entrance: Option<PortalEntrance>,
    /// Cached `(world_transform, world_transform.inverse())` for static portals.
    portal_inverses: HashMap<Id, (Mat4, Mat4)>,
}

/// Face crossed in portal-local coordinates. A reversal exits through the entry face;
/// a forward crossing can wait on the far side while the destination is streaming.
#[derive(Clone, Copy)]
struct PortalEntrance {
    axis: usize,
    sign: f32,
    limit: f32,
}

impl PortalEntrance {
    fn crossed(from: Vec3, at: Vec3) -> Option<Self> {
        (0..3)
            .filter(|&i| from[i].abs() > 0.5)
            .map(|axis| {
                let sign = from[axis].signum();
                let travel = (from[axis] - at[axis]) * sign;
                let t = if travel > 0. {
                    (from[axis].abs() - 0.5) / travel
                } else {
                    f32::NEG_INFINITY
                };
                (
                    t,
                    Self {
                        axis,
                        sign,
                        limit: (at[axis] * sign).max(0.5),
                    },
                )
            })
            .filter(|(t, _)| t.is_finite())
            .max_by(|(a, _), (b, _)| a.total_cmp(b))
            .map(|(_, face)| face)
    }

    fn retreated(self, local: Vec3) -> bool {
        local[self.axis] * self.sign > self.limit
    }
}

impl Drop for MapTransition {
    fn drop(&mut self) {
        self.cancel();
        for worker in self.retired_workers.drain(..) {
            let _ = worker.join();
        }
    }
}

impl MapTransition {
    fn reap_retired_workers(&mut self) {
        let mut remaining = Vec::new();
        for worker in self.retired_workers.drain(..) {
            if worker.is_finished() {
                let _ = worker.join();
            } else {
                remaining.push(worker);
            }
        }
        self.retired_workers = remaining;
    }

    pub fn cancel(&mut self) {
        self.reset_portal_request();
        if let Some(job) = self.job.take() {
            job.cancelled.store(true, Ordering::Release);
        }
        if let Some(worker) = self.worker.take() {
            if worker.is_finished() {
                let _ = worker.join();
            } else {
                self.retired_workers.push(worker);
            }
        }
        self.reap_retired_workers();
        self.commit_when_ready = false;
    }

    pub(crate) fn spatial_request(&self) -> bool {
        self.source_portal.is_some()
    }

    pub fn status(&self) -> Option<TransitionStatus> {
        let job = self.job.as_ref()?;
        Some(TransitionStatus {
            target: job.target.clone(),
            phase: job.phase.lock().unwrap().clone(),
            commit_when_ready: self.commit_when_ready,
            elapsed_ms: job.started.elapsed().as_secs_f64() * 1000.,
        })
    }

    fn reset_portal_request(&mut self) {
        self.source_portal = None;
        self.entrance = None;
        self.approach_local = None;
    }

    pub fn reset_portal_tracking(&mut self) {
        self.reset_portal_request();
        self.inside_portals.clear();
        self.portal_inverses.clear();
    }

    fn cached_inverse(&mut self, id: Id, xf: Mat4) -> Mat4 {
        if let Some(&(cached_xf, cached_inv)) = self.portal_inverses.get(&id)
            && cached_xf == xf
        {
            return cached_inv;
        }
        let inv = xf.inverse();
        self.portal_inverses.insert(id, (xf, inv));
        inv
    }

    pub fn begin_preload(
        &mut self,
        loader: Arc<dyn WorldLoader>,
        ctx: TransitionContext,
        target: &str,
        dest: TransitionDestination,
    ) -> Result<()> {
        let target = target.trim();
        ensure!(!target.is_empty(), "missing target map name or path");
        if let Some(existing) = &self.job
            && existing.target == target
            && existing.dest == dest
            && !matches!(*existing.phase.lock().unwrap(), TransitionPhase::Failed(_))
        {
            return Ok(());
        }
        self.cancel();
        let job = Arc::new(SharedJob {
            target: target.to_owned(),
            dest,
            started: Instant::now(),
            cancelled: AtomicBool::new(false),
            phase: Mutex::new(TransitionPhase::Preloading),
            ready: Mutex::new(None),
        });
        let worker_job = job.clone();
        let target_owned = target.to_owned();
        let worker = thread::Builder::new()
            .name("lab-map-load".into())
            .spawn(move || {
                let outcome = prepare_background(&worker_job, loader.as_ref(), &target_owned, &ctx);
                if worker_job.cancelled.load(Ordering::Acquire) {
                    return;
                }
                match outcome {
                    Ok(prepared) => {
                        *worker_job.ready.lock().unwrap() = Some(prepared);
                        *worker_job.phase.lock().unwrap() = TransitionPhase::Ready;
                    }
                    Err(err) => {
                        *worker_job.phase.lock().unwrap() =
                            TransitionPhase::Failed(format!("{err:#}"));
                    }
                }
            })?;
        self.job = Some(job);
        self.worker = Some(worker);
        self.commit_when_ready = false;
        Ok(())
    }
}

fn prepare_background(
    job: &SharedJob,
    loader: &dyn WorldLoader,
    target: &str,
    ctx: &TransitionContext,
) -> Result<PreparedScene> {
    let mut world = loader.load_target(target)?;
    if job.cancelled.load(Ordering::Acquire) {
        bail!("cancelled");
    }
    world.validate()?;
    loader.restore(&mut world)?;
    if job.cancelled.load(Ordering::Acquire) {
        bail!("cancelled");
    }
    let mut config = loader.configure(&world, ctx)?;
    if job.cancelled.load(Ordering::Acquire) {
        bail!("cancelled");
    }
    apply_spawn_placement(&mut world, &mut config, &job.dest)?;
    let mut residency = Residency::open_runtime(&mut world)?;
    if let Some(rt) = &mut residency {
        let mut views = Vec::new();
        config.technique.residency_views(config.camera, &mut views);
        let timeout_ms = crate::streaming::settings::Settings::load()?
            .regions
            .handoff_timeout_ms;
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            if job.cancelled.load(Ordering::Acquire) {
                bail!("cancelled");
            }
            rt.advance_drivers(&mut world, &views, &config.movement, 0.0)?;
            let c = rt.counts();
            let missing = c.partial_cells
                + c.uncovered_cells
                + c.missing_visual_sectors
                + c.missing_page_sectors;
            *job.phase.lock().unwrap() = TransitionPhase::StreamingSpawn {
                pending_pages: c.pending,
                missing_cells: missing,
            };
            if rt.spawn_ready(&world, config.movement.target(&world)) {
                break;
            }
            if Instant::now() >= deadline {
                bail!(
                    "spawn deadline exceeded for {target:?}: {missing} cells lack complete coverage, {} failed pages, traveler ready={}",
                    c.failed_pages,
                    config
                        .movement
                        .target(&world)
                        .is_none_or(|id| world.region_contact_ready(id))
                );
            }
            thread::sleep(Duration::from_millis(1));
        }
    }
    Ok(PreparedScene {
        world,
        residency,
        config,
        pager: ctx.pager.clone(),
    })
}

fn apply_spawn_placement(
    world: &mut World,
    config: &mut ConfiguredWorld,
    dest: &TransitionDestination,
) -> Result<()> {
    if let Some(origin) = dest.spawn_origin
        && world.regions.is_some()
    {
        let shift = world.rebase_regions(origin)?;
        config.camera.target -= shift;
    }
    let actor = config.movement.target(world);
    if let Some(pos) = dest.spawn_position.map(Vec3::from) {
        if let Some(id) = actor {
            let current = world.entities[&id].local;
            let (scale, rot, old_pos) = current.to_scale_rotation_translation();
            let new_rot = dest.spawn_yaw.map_or(rot, Quat::from_rotation_y);
            world.set_local(
                id,
                Mat4::from_scale_rotation_translation(scale, new_rot, pos),
            )?;
            if let Some(mut body) = world.character_body(id)? {
                body.reset_motion(pos);
                body.support = None;
                world.set_character_body(id, body)?;
            }
            config.camera.target += pos - old_pos;
        } else {
            config.camera.target = pos;
        }
    } else if let (Some(id), Some(yaw)) = (actor, dest.spawn_yaw) {
        let (scale, _, pos) = world.entities[&id].local.to_scale_rotation_translation();
        world.set_local(
            id,
            Mat4::from_scale_rotation_translation(scale, Quat::from_rotation_y(yaw), pos),
        )?;
    }
    if let Some(yaw) = dest.spawn_yaw {
        config.camera.yaw = yaw;
    }
    Ok(())
}

fn capture_traveler(engine: &Engine) -> CarriedTraveler {
    let mut planar_speed = 0.0;
    if let Some(id) = engine.movement.target(&engine.world) {
        if let Ok(Some(resolved)) = engine.world.resolved_motion(id) {
            planar_speed = glam::Vec2::new(resolved.velocity.x, resolved.velocity.z).length();
        } else if let Ok(Some(body)) = engine.world.character_body(id)
            && body.particle.mass > 0.
        {
            let v = body.particle.momentum / body.particle.mass;
            planar_speed = glam::Vec2::new(v.x, v.z).length();
        }
    }
    CarriedTraveler {
        planar_speed,
        camera_yaw: engine.camera.yaw,
        camera_pitch: engine.camera.pitch,
    }
}

fn apply_carried_traveler(
    world: &mut World,
    config: &mut ConfiguredWorld,
    dest: &TransitionDestination,
    traveler: CarriedTraveler,
) -> Result<()> {
    if !dest.preserve_motion {
        return Ok(());
    }
    config.camera.pitch = traveler.camera_pitch;
    if dest.spawn_yaw.is_none() {
        config.camera.yaw = traveler.camera_yaw;
    }
    if traveler.planar_speed > 0.05
        && let Some(id) = config.movement.target(world)
        && let Some(mut body) = world.character_body(id)?
    {
        let yaw = config.camera.yaw;
        let forward = Vec3::new(-yaw.sin(), 0., -yaw.cos());
        body.particle.momentum = forward * (traveler.planar_speed * body.particle.mass);
        world.set_character_body(id, body)?;
    }
    Ok(())
}

pub fn preload(engine: &mut Engine, target: &str, dest: TransitionDestination) -> Result<()> {
    engine.transition.reset_portal_request();
    let loader = engine.effective_world_loader();
    let ctx = engine.staging_transition_context()?;
    engine.transition.begin_preload(loader, ctx, target, dest)
}

pub fn begin_switch(
    engine: &mut Engine,
    target: &str,
    dest: TransitionDestination,
) -> Result<TransitionOutcome> {
    preload(engine, target, dest)?;
    engine.transition.commit_when_ready = true;
    if poll_and_commit(engine)? {
        Ok(TransitionOutcome::Committed)
    } else {
        Ok(TransitionOutcome::Pending)
    }
}

pub(crate) fn poll_and_commit(engine: &mut Engine) -> Result<bool> {
    engine.transition.reap_retired_workers();
    if !engine.transition.commit_when_ready {
        return Ok(false);
    }
    let Some(job) = engine.transition.job.clone() else {
        engine.transition.commit_when_ready = false;
        return Ok(false);
    };
    let phase = job.phase.lock().unwrap().clone();
    match phase {
        TransitionPhase::Ready => {
            let mut prepared = job
                .ready
                .lock()
                .unwrap()
                .take()
                .context("missing prepared transition scene")?;
            let traveler = capture_traveler(engine);
            apply_carried_traveler(
                &mut prepared.world,
                &mut prepared.config,
                &job.dest,
                traveler,
            )?;
            engine.transition.job = None;
            if let Some(worker) = engine.transition.worker.take() {
                let _ = worker.join();
            }
            engine.transition.commit_when_ready = false;
            engine.transition.reset_portal_tracking();
            commit_prepared(engine, prepared)?;
            Ok(true)
        }
        TransitionPhase::Failed(_) => {
            // Keep the current world live and the diagnostic available to the caller.
            engine.transition.commit_when_ready = false;
            Ok(false)
        }
        TransitionPhase::Preloading | TransitionPhase::StreamingSpawn { .. } => Ok(false),
    }
}

pub(crate) fn commit_prepared(engine: &mut Engine, prepared: PreparedScene) -> Result<()> {
    let mut world = prepared.world;
    enable_character_sensors_if_portals(&mut world)?;
    let loader = engine.effective_world_loader();
    loader.on_unload(engine);
    // Stop and discard the previous world's physics thread BEFORE installing the new world
    // so an active lab-physics shutdown can never overwrite `engine.world`.
    engine.discard_physics_thread();
    if let Some(pager) = prepared.pager {
        engine.cluster_pager = pager;
    } else {
        engine.cluster_pager.lock().unwrap().reset();
    }
    engine.residency = prepared.residency;
    engine.world = Arc::new(world);
    engine.reset_for_new_world();
    if prepared.config.post_mode.is_none() {
        engine.post.select(post::Mode::Off);
    }
    prepared.config.apply(engine);
    loader.on_loaded(engine);
    Ok(())
}

pub(crate) fn enable_character_sensors_if_portals(world: &mut World) -> Result<()> {
    if !world.entities.component_owners(MAP_PORTAL).is_empty() {
        enable_character_sensors(world)?;
    }
    Ok(())
}

/// Evaluate proximity preloading and sensor entry triggers for any `MapPortal` entities in the live world.
pub(crate) fn step_portals(engine: &mut Engine) -> Result<bool> {
    let portal_ids = engine.world.entities.component_owners(MAP_PORTAL).to_vec();
    if portal_ids.is_empty() {
        engine.transition.inside_portals.clear();
        if engine.transition.source_portal.is_some() {
            engine.transition.cancel();
        }
        return Ok(false);
    }
    let actor = engine.movement.target(&engine.world);
    if let Some(id) = actor
        && engine
            .world
            .character_body(id)?
            .is_some_and(|b| b.sensors.is_none())
    {
        enable_character_sensors(Arc::make_mut(&mut engine.world))?;
    }
    let traveler_pos = actor
        .map(|id| {
            if engine.is_async_physics_running()
                && let Some(pos) = engine.physics_snapshot().world_position(id)
            {
                return Ok(pos);
            }
            engine
                .world
                .world_transform(id)
                .map(|m| m.w_axis.truncate())
        })
        .transpose()?
        .unwrap_or_else(|| engine.camera.eye());
    let mut transforms = std::collections::BTreeMap::new();
    for &id in &portal_ids {
        transforms.insert(id, engine.world.world_transform(id)?);
    }
    engine
        .transition
        .portal_inverses
        .retain(|id, _| transforms.contains_key(id));
    let mut retreated_from = None;
    if let Some(id) = engine.transition.source_portal {
        let in_range = if engine.world.entities.incarnation(id)
            == engine.transition.source_incarnation
            && let Some(&xf) = transforms.get(&id)
            && let Some(portal) = engine.world.typed_component::<MapPortal>(id, MAP_PORTAL)?
            && engine.transition.job.as_ref().is_some_and(|job| {
                job.target == portal.target.trim() && job.dest == portal.destination()
            }) {
            let local = engine
                .transition
                .cached_inverse(id, xf)
                .transform_point3(traveler_pos);
            if engine
                .transition
                .entrance
                .is_some_and(|face| face.retreated(local))
            {
                engine.transition.commit_when_ready = false;
                engine.transition.entrance = None;
                retreated_from = Some(id);
            }
            xf.w_axis.truncate().distance(traveler_pos) <= portal.preload_distance
                || local.abs().max_element() <= 0.5
        } else {
            false
        };
        if !in_range {
            engine.transition.cancel();
            engine.transition.inside_portals.remove(&id);
        } else if poll_and_commit(engine)? {
            return Ok(true);
        }
    }

    let mut entered_portal: Option<(Id, MapPortal)> = None;
    let sensor_events = if engine.is_async_physics_running() {
        actor.and_then(|id| {
            engine
                .physics_snapshot()
                .actor(id)
                .map(|a| a.sensor_events.clone())
        })
    } else if let Some(id) = actor
        && let Some(body) = engine.world.character_body(id)?
        && let Some(sensors) = &body.sensors
    {
        Some(sensors.events.clone())
    } else {
        None
    };
    if let Some(events) = sensor_events {
        let mut currently_inside = BTreeSet::new();
        for event in &events {
            if event.phase == SensorPhase::Exit || !transforms.contains_key(&event.sensor) {
                continue;
            }
            currently_inside.insert(event.sensor);
            if event.phase == SensorPhase::Enter
                && Some(event.sensor) != retreated_from
                && !engine.transition.inside_portals.contains(&event.sensor)
                && entered_portal.is_none()
                && let Some(portal) = engine
                    .world
                    .typed_component::<MapPortal>(event.sensor, MAP_PORTAL)?
            {
                entered_portal = Some((event.sensor, portal.into_owned()));
            }
        }
        engine.transition.inside_portals = currently_inside;
    } else {
        let mut currently_inside = BTreeSet::new();
        for &pid in &portal_ids {
            let Some(&world_xf) = transforms.get(&pid) else {
                continue;
            };
            let local_pt = engine
                .transition
                .cached_inverse(pid, world_xf)
                .transform_point3(traveler_pos);
            if local_pt.abs().cmple(Vec3::splat(0.5)).all() {
                currently_inside.insert(pid);
                if !engine.transition.inside_portals.contains(&pid)
                    && entered_portal.is_none()
                    && let Some(portal) =
                        engine.world.typed_component::<MapPortal>(pid, MAP_PORTAL)?
                {
                    entered_portal = Some((pid, portal.into_owned()));
                }
            }
        }
        engine.transition.inside_portals = currently_inside;
    }

    if let Some((id, portal)) = entered_portal {
        let local = engine
            .transition
            .cached_inverse(id, transforms[&id])
            .transform_point3(traveler_pos);
        let entrance = engine
            .transition
            .approach_local
            .filter(|_| engine.transition.source_portal == Some(id))
            .and_then(|from| PortalEntrance::crossed(from, local));
        let committed = begin_switch(engine, &portal.target, portal.destination())?
            == TransitionOutcome::Committed;
        if !committed {
            engine.transition.source_portal = Some(id);
            engine.transition.source_incarnation = engine.world.entities.incarnation(id);
            engine.transition.entrance = entrance;
        }
        return Ok(committed);
    }

    if !engine.transition.commit_when_ready
        && (engine.transition.job.is_none() || engine.transition.source_portal.is_some())
    {
        let mut nearest: Option<(f32, Id, MapPortal)> = None;
        for &pid in &portal_ids {
            let Some(&world_xf) = transforms.get(&pid) else {
                continue;
            };
            let Some(portal) = engine.world.typed_component::<MapPortal>(pid, MAP_PORTAL)? else {
                continue;
            };
            let dist = world_xf.w_axis.truncate().distance(traveler_pos);
            if dist <= portal.preload_distance
                && nearest.as_ref().is_none_or(|(best, ..)| dist < *best)
            {
                nearest = Some((dist, pid, portal.into_owned()));
            }
        }
        if let Some((_, id, portal)) = nearest
            && engine.transition.source_portal != Some(id)
        {
            let dest = portal.destination();
            preload(engine, &portal.target, dest)?;
            engine.transition.source_portal = Some(id);
            engine.transition.source_incarnation = engine.world.entities.incarnation(id);
        }
    }
    if !engine.transition.commit_when_ready
        && let Some(id) = engine.transition.source_portal
    {
        let local = engine
            .transition
            .cached_inverse(id, transforms[&id])
            .transform_point3(traveler_pos);
        if local.abs().max_element() > 0.5 {
            engine.transition.approach_local = Some(local);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        movement::{AnalogMove, character::CharacterBody},
        physics::BoxCollider,
        scene::{
            Entity, Instance, Material, MotionPolicy,
            regions::{Placement, Prototype, WorldIndex},
        },
    };

    #[test]
    #[ignore = "requires a Vulkan device"]
    fn pending_portal_reversal_and_bad_spawn_keep_the_source_world() -> Result<()> {
        let target = tempfile::tempdir()?;
        let cook = tempfile::tempdir()?;
        let path = target.path().join("destination.json");
        regional_test_world(cook.path(), [0, 0], 8.)?.save(&path)?;
        for entry in std::fs::read_dir(target.path().join("regions"))? {
            std::fs::OpenOptions::new()
                .write(true)
                .open(entry?.path())?
                .set_len(0)?;
        }
        let target = path.to_str().unwrap();
        let mut source = World::demo();
        let mut portal = MapPortal::new(target);
        portal.preload_distance = 10.;
        spawn_portal(&mut source, "gate", Mat4::IDENTITY, portal)?;
        let mut engine = Engine::open(source)?;
        let epoch = engine.world_epoch;
        let move_eye = |e: &mut Engine, x| {
            e.camera.target += Vec3::X * x - e.camera.eye();
        };
        move_eye(&mut engine, -3.);
        step_portals(&mut engine)?;
        assert!(!engine.transition_status().unwrap().commit_when_ready);
        move_eye(&mut engine, 0.);
        step_portals(&mut engine)?;
        assert!(engine.transition_status().unwrap().commit_when_ready);
        move_eye(&mut engine, -2.);
        step_portals(&mut engine)?;
        assert!(!engine.transition_status().unwrap().commit_when_ready);
        move_eye(&mut engine, -20.);
        step_portals(&mut engine)?;
        assert!(engine.transition_status().is_none());

        // A manual switch owns its request independently of the camera and retains the error.
        begin_switch(&mut engine, target, TransitionDestination::default())?;
        let start = Instant::now();
        loop {
            engine.advance_world(0., None)?;
            let status = engine
                .transition_status()
                .context("missing fault diagnostic")?;
            if let TransitionPhase::Failed(reason) = status.phase {
                ensure!(reason.contains("spawn deadline"), "{reason}");
                break;
            }
            ensure!(
                start.elapsed() < Duration::from_secs(15),
                "transition failed to settle"
            );
            thread::sleep(Duration::from_millis(5));
        }
        engine.advance_world(1. / 60., None)?;
        assert_eq!(engine.world_epoch, epoch);
        assert!(matches!(
            engine.transition_status().unwrap().phase,
            TransitionPhase::Failed(_)
        ));
        Ok(())
    }

    fn regional_test_world(dir: &std::path::Path, origin: [i64; 2], spawn_x: f32) -> Result<World> {
        let mut w = World::default();
        w.region_origin = origin;
        let cube = w.spawn(Entity {
            name: "Deck cube".into(),
            mesh: Some(Arc::new(crate::assets::primitives::cube())),
            ..Default::default()
        });
        let mat = w.spawn(Entity {
            name: "Stone".into(),
            material: Some(Box::new(Material::default())),
            ..Default::default()
        });
        crate::render::clusters::prepare(&mut w)?;
        crate::render::clusters::set_region_bindings(
            &mut w,
            &[crate::render::clusters::RegionClusterBinding::new(
                1, cube, mat,
            )],
        )?;
        let ground = Entity {
            name: "Ground".into(),
            components: [
                (
                    crate::physics::COLLIDER.into(),
                    serde_json::to_value(BoxCollider::default())?,
                ),
                (
                    crate::scene::MOTION_POLICY.into(),
                    serde_json::to_value(MotionPolicy::FIXED_COLLIDER)?,
                ),
            ]
            .into(),
            ..Default::default()
        };
        let mut rows = Vec::new();
        for cx in -2..=6 {
            rows.push(Placement::in_cell(
                (cx + 10) as u64,
                0,
                [origin[0] + cx, origin[1]],
                Mat4::from_scale_rotation_translation(
                    Vec3::new(32., 1., 32.),
                    Quat::IDENTITY,
                    Vec3::new(16., -0.5, 16.),
                ),
            ));
        }
        let index = WorldIndex::cook(
            dir,
            vec![Prototype {
                entity: ground,
                interactive: true,
                mesh: 1,
            }],
            rows,
        )?;
        w.regions = Some(Arc::new(index));
        let actor = w.spawn(Entity {
            name: "Traveler".into(),
            local: Mat4::from_translation(Vec3::new(spawn_x, 0.05, 16.)),
            instance: Some(Instance::new(cube, Some(mat))),
            ..Default::default()
        });
        w.set_character_body(actor, CharacterBody::new(Vec3::new(spawn_x, 0.05, 16.)))?;
        w.set_motion_policy(actor, MotionPolicy::DYNAMIC)?;
        w.enable_character_control(actor, 6.0)?;
        w.select_control_target(Some(actor));
        Ok(w)
    }

    #[test]
    #[ignore = "requires a Vulkan 1.4 adapter"]
    fn portal_preload_handoff_and_auto_rebase_keep_engine_seamless() -> Result<()> {
        let dir_a = tempfile::tempdir()?;
        let dir_b = tempfile::tempdir()?;
        let dir_save = tempfile::tempdir()?;
        let target_path = dir_save.path().join("destination.json");

        let dest_world = regional_test_world(dir_b.path(), [500, -300], 16.)?;
        dest_world.save(&target_path)?;
        let target_str = target_path.to_str().unwrap().to_owned();

        let mut start_world = regional_test_world(dir_a.path(), [10, 20], 8.)?;
        spawn_portal(
            &mut start_world,
            "Harbor Gate",
            Mat4::from_scale_rotation_translation(
                Vec3::new(2., 3., 4.),
                Quat::IDENTITY,
                Vec3::new(14., 1., 16.),
            ),
            MapPortal {
                target: target_str.clone(),
                spawn_origin: Some([500, -300]),
                spawn_position: Some([20., 0.05, 16.]),
                spawn_yaw: Some(0.),
                preload_distance: 10.,
                preserve_motion: true,
            },
        )?;

        let mut engine = Engine::open(start_world)?;
        assert_eq!(engine.world_epoch, 1);
        let pager_ptr = Arc::as_ptr(&engine.cluster_pager);

        // Step once at 8m (within 10m preload_distance, outside portal box at x=13..15) -> triggers preload!
        let actor_a = engine.movement.target(&engine.world).unwrap();
        engine.movement.apply_analog(
            Arc::make_mut(&mut engine.world),
            actor_a,
            AnalogMove {
                side: 1.,
                forward: 0.,
            },
        )?;
        let _ = engine.tick(1. / 60., [64, 64])?;
        assert!(
            engine.transition_status().is_some(),
            "outer portal radius must start background map preloading"
        );
        assert_eq!(
            Arc::as_ptr(&engine.cluster_pager),
            pager_ptr,
            "background preload must use an isolated staging pager without mutating the live pool"
        );

        // Walk into the portal trigger volume; background load completes and commits atomically on enter.
        let deadline = std::time::Instant::now();
        while engine.world_epoch == 1 {
            let current = engine.movement.target(&engine.world).unwrap();
            engine.movement.apply_analog(
                Arc::make_mut(&mut engine.world),
                current,
                AnalogMove {
                    side: 1.,
                    forward: 0.,
                },
            )?;
            let _ = engine.tick(1. / 60., [64, 64])?;
            anyhow::ensure!(
                deadline.elapsed().as_secs() < 15,
                "portal transition did not commit in time"
            );
            std::thread::sleep(Duration::from_millis(2));
        }

        assert_eq!(engine.world_epoch, 2);
        assert_eq!(engine.world.region_origin, [500, -300]);
        assert_ne!(
            Arc::as_ptr(&engine.cluster_pager),
            pager_ptr,
            "committed portal transition must atomically swap in the isolated staged page pool"
        );
        let actor_b = engine.movement.target(&engine.world).unwrap();
        let body_b = engine.world.character_body(actor_b)?.unwrap();
        assert!(
            body_b.particle.velocity().length() > 0.5,
            "portal transition with preserve_motion must carry traveler speed into new map"
        );

        // Verify automatic floating-origin rebasing (`auto_rebase_cells`) shifts world & camera seamlessly.
        engine.auto_rebase_cells = 2;
        let shifted_x = 4. * crate::scene::regions::CELL + 8.;
        Arc::make_mut(&mut engine.world).set_local(
            actor_b,
            Mat4::from_translation(Vec3::new(shifted_x, 0.05, 16.)),
        )?;
        engine.camera.target.x = shifted_x;
        let _ = engine.tick(1. / 60., [64, 64])?;
        assert_eq!(engine.world.region_origin, [504, -300]);
        assert!(
            (engine.camera.target.x - 8.).abs() < 1.0,
            "auto-rebase must shift camera target into new origin frame, got {}",
            engine.camera.target.x
        );
        Ok(())
    }

    #[test]
    fn core_default_loader_configures_cluster_lod_and_regional_vsm_without_experiments()
    -> Result<()> {
        let mut world = World::demo();
        world.spawn(Entity {
            name: "Sun".into(),
            light: Some(Box::new(crate::scene::Light::directional(
                [1.0, 0.95, 0.9],
                3.0,
            ))),
            ..Default::default()
        });
        let cfg_id = world.spawn(Entity {
            name: "Core scene config".into(),
            ..Default::default()
        });
        world.set_setting(
            cfg_id,
            crate::render::clusters::SETTING,
            serde_json::json!(1.5),
        );
        world.set_setting(
            cfg_id,
            crate::render::lighting::shadows::REGIONAL_VSM,
            serde_json::to_value(crate::render::lighting::shadows::RegionalVsmSettings {
                finest_page_metres: 4.0,
                silhouette_triangles: 128,
            })?,
        );
        let mut materials = MaterialPrograms::default();
        let mut schedule = Schedule::default();
        let mut geometry = crate::render::pipeline::composition::GeometryModules::with_pager(None);
        let features = crate::render::features::RenderFeatureRegistry::builtin();
        features.install_all(
            &world,
            &mut crate::render::features::RenderFeatureContext {
                materials: &mut materials,
                schedule: &mut schedule,
                geometry: &mut geometry,
                ray_caps: Default::default(),
            },
        )?;
        assert!(
            !geometry.modules.shadows.is_empty(),
            "core loader must install RegionalVsmShadowAlgorithm without experiments"
        );
        let technique = geometry.finish(
            None,
            crate::render::pipeline::composition::RenderHooks {
                color_revision: crate::render::lighting::default_color_revision,
                overlays: |_, _, _, _| Ok(()),
            },
        );
        let mut shaders = Vec::new();
        technique.prewarm_shaders(&mut shaders);
        materials.prewarm_shaders(&mut shaders);
        assert!(
            !shaders.is_empty(),
            "core assembled technique must expose prewarmable Cluster LOD & VSM shaders"
        );
        let snap = crate::render::Snapshot::new(
            &world,
            Camera::fit(&world)?,
            [64, 64],
            Arc::new(materials),
        )?;
        let graph = technique.build(&snap)?;
        assert!(
            graph
                .blackboard
                .contains::<crate::render::pipeline::BackdropSlot>()
        );
        assert!(
            graph
                .blackboard
                .contains::<crate::render::pipeline::DisplayColorSlot>()
        );
        Ok(())
    }

    #[test]
    fn core_default_loader_configures_all_five_core_features_and_multi_shadow_without_experiments()
    -> Result<()> {
        use crate::render::features::{cartoon, effects, vegetation};
        use crate::render::lighting::shadows::{
            REGIONAL_VSM, RegionalVsmSettings, SKINNED_VSM, SkinnedVsmSettings,
        };
        let mut world = World::demo();
        world.spawn(crate::scene::Entity {
            name: "Sun".into(),
            local: crate::scene::Light::aiming(glam::Vec3::new(-0.3, -0.9, -0.2))?,
            light: Some(Box::new(crate::scene::Light::directional(
                [1.0, 0.98, 0.94],
                2.2,
            ))),
            ..Default::default()
        });
        let head = world.spawn(crate::scene::Entity {
            name: "Head".into(),
            ..Default::default()
        });
        let sdf = world.spawn(crate::scene::Entity {
            name: "Face SDF".into(),
            texture: Some(Arc::new(cartoon::face_sdf())),
            ..Default::default()
        });
        let face_mat = world.spawn(crate::scene::Entity {
            name: "Face".into(),
            material: Some(Box::new(crate::scene::Material {
                shading: crate::scene::Shading::Custom(cartoon::PROGRAM.into()),
                ..Default::default()
            })),
            ..Default::default()
        });
        effects::river::install(&mut world);
        let cfg = world.spawn(crate::scene::Entity {
            name: "Core feature bundle".into(),
            ..Default::default()
        });
        world.set_setting(
            cfg,
            vegetation::SETTING,
            serde_json::to_value(crate::render::clusters::plant::PlantSettings::default())?,
        );
        world.set_setting(
            cfg,
            cartoon::SETTING,
            serde_json::to_value(cartoon::Settings {
                style: cartoon::default_style()?,
                head,
                face_material: face_mat,
                sdf,
            })?,
        );
        world.set_setting(
            cfg,
            REGIONAL_VSM,
            serde_json::to_value(RegionalVsmSettings {
                finest_page_metres: 4.0,
                silhouette_triangles: 128,
            })?,
        );
        world.set_setting(
            cfg,
            SKINNED_VSM,
            serde_json::to_value(SkinnedVsmSettings {
                base_metres: 1.4,
                receiver_height_m: Some([-3.0, 18.0]),
                sun_direction: Some([0.3, 0.9, 0.2]),
                history_seed: None,
            })?,
        );
        world.validate()?;

        let tasks = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(2).build()?);
        let ctx = TransitionContext {
            tasks,
            ray_caps: Default::default(),
            pager: None,
            pipelines: Arc::new(crate::rhi::PipelineLibrary::noop()),
        };
        let configured = DefaultWorldLoader.configure(&world, &ctx)?;
        assert!(configured.materials.has_program(cartoon::PROGRAM));
        assert!(configured.materials.has_program(vegetation::PROGRAM));
        assert!(configured.materials.has_program(effects::river::WATER));
        let stages: Vec<String> = configured
            .schedule
            .stages()
            .flat_map(|(sys, _)| sys.iter().map(|s| s.name.to_string()))
            .collect();
        assert!(stages.iter().any(|s| s == "Vegetation wind"));
        assert!(stages.iter().any(|s| s == "Effect playback"));

        let mut extractor =
            crate::render::SceneExtractor::from_registry(configured.snapshot_registry.clone());
        let snap = extractor.snapshot(
            &world,
            configured.camera,
            [64, 64],
            configured.materials.clone(),
        )?;
        let graph = configured.technique.build(&snap)?;
        assert!(
            graph
                .passes
                .iter()
                .any(|p| p.name == "Advect forest river surface")
        );
        assert!(
            graph
                .passes
                .iter()
                .any(|p| p.name == "Reflect visible banks in river")
        );
        assert!(
            graph
                .blackboard
                .contains::<crate::render::pipeline::ShadowMaskSlot>()
        );
        assert!(graph.compile().is_ok());
        Ok(())
    }
}
