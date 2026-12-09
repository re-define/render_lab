use crate::{
    render::{Camera, SceneExtractor, Snapshot, Technique, post},
    rhi::Frame,
    scene::World,
};
use anyhow::Result;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::{sync::Arc, thread, time::Instant};

pub(crate) mod assembly;
pub mod physics_thread;
mod pipeline;
#[derive(Clone, Copy, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct EngineSettings {
    min_workers: usize,
    max_workers: usize,
    pending_frame_poll_ms: u64,
    stream_idle_poll_ms: u64,
}
impl EngineSettings {
    fn load() -> Result<Self> {
        let cfg: Self =
            crate::config::module("engine.json", include_str!("../config/engine.json"))?;
        anyhow::ensure!(
            cfg.min_workers > 0 && cfg.max_workers >= cfg.min_workers,
            "engine.json requires 0 < min_workers <= max_workers"
        );
        anyhow::ensure!(
            cfg.pending_frame_poll_ms > 0 && cfg.stream_idle_poll_ms > 0,
            "engine.json polling intervals must be positive"
        );
        Ok(cfg)
    }
}
pub use crate::movement::{MoveIntent, MovementControls};
pub use assembly::{SceneModule, SceneModuleRegistry, SpringOwner};
pub use physics_thread::{AsyncPhysicsHandle, PhysicsCommand, SimulationThreadingMode};
use pipeline::Pipeline;
pub mod transition;
pub use crate::sim::{
    BindingCheck, BoundSystems, Edit, FixedDomain, Schedule, SimulationData, SimulationSystem,
    System, SystemAccess, SystemAccessReport, SystemContext, SystemOrder, SystemProfile,
    TickProfile, TickRate, TransformBindings, TransformTargets,
};
pub use transition::{
    ConfiguredWorld, MAP_PORTAL, MapPortal, TransitionContext, TransitionDestination,
    TransitionOutcome, TransitionPhase, TransitionStatus, WorldLoader, spawn_portal,
};

pub type FrameResult = Result<Frame, String>;
/// Optional readback camera evaluated at the same simulation tick as the main view.
#[derive(Clone, Copy)]
pub struct OffscreenView {
    pub camera: Camera,
    pub extent: [u32; 2],
    pub post: post::Settings,
}
#[derive(Clone, Copy, Default, serde::Serialize)]
pub struct InitialView {
    pub preparation_ms: f64,
    pub frames: u16,
    pub settled: bool,
}
#[derive(Clone, Copy)]
enum FrameTarget {
    Readback,
    Window {
        handle: crate::rhi::WindowHandle,
        capture: bool,
    },
    GpuOnly,
}

struct Input {
    world_epoch: u64,
    region_origin: [i64; 2],
    extra_views: Vec<(crate::render::ViewId, OffscreenView)>,
    admission: Option<pipeline::Admission>,
    stamp: crate::render::FrameStamp,
    main_ms: f64,
    extract_ms: f64,
    target: FrameTarget,
    snapshot: Snapshot,
    technique: Arc<dyn Technique>,
    post: post::Settings,
}
/// Exclusive main-thread world stages, in microseconds. Snapshot extraction is timed per frame.
#[derive(Clone, Copy, Default, serde::Serialize)]
pub struct WorldStepTimings {
    pub transition_audio: u64,
    pub residency: u64,
    pub simulation: u64,
    pub ownership: u64,
    pub portals_rebase: u64,
}

struct EngineTiming {
    origin: Instant,
    tick_id: u64,
    world_step_us: WorldStepTimings,
    snapshot_id: u64,
    skipped: u64,
}

pub struct Engine {
    pub initial_view: Option<InitialView>,
    opening_settled: bool,
    pub world_epoch: u64,
    pub auto_rebase_cells: u32,
    pub(crate) transition: transition::MapTransition,
    pub(crate) world_loader: Option<Arc<dyn WorldLoader>>,
    // Stop the workers before releasing scene, technique and device-facing state.
    pipeline: Pipeline,
    pub(crate) pipelines: Arc<crate::rhi::PipelineLibrary>,
    pub(crate) cluster_pager: crate::render::clusters::SharedPagePool,
    pub capture_viewport: bool,
    pub materials: Arc<crate::render::MaterialPrograms>,
    pub(crate) window: Option<crate::rhi::WindowHandle>,
    pub world: Arc<World>,
    pub residency: Option<crate::scene::regions::Residency>,
    pub camera: Camera,
    pub camera_control: crate::render::CameraControl,
    pub camera_route: Option<crate::render::CameraRoute>,
    route_origin: [i64; 2],
    pub post: post::Settings,
    dlss_unavailable: Option<String>,
    pub ray_caps: crate::rhi::RayCapabilities,
    pub audio: crate::audio::Audio,
    pub schedule: Schedule,
    pub movement: MovementControls,
    pub sim_lod: crate::animation::SimLodConfig,
    threading_mode: SimulationThreadingMode,
    physics_step_hz: f32,
    physics_thread: Option<AsyncPhysicsHandle>,
    physics_callbacks: Vec<transition::PhysicsCallbackFactory>,
    native_replaced_fixed_keys: Vec<&'static str>,
    last_blocked_actors: std::collections::BTreeSet<crate::scene::Id>,
    last_region_waiting: bool,
    latest_physics: Arc<crate::physics::PhysicsSnapshot>,
    uaf_runtime: crate::animation::UafAsyncRuntime,
    latest_poses: Arc<crate::animation::PoseOutputBatch>,
    override_revision: u64,
    pub technique: Arc<dyn Technique>,
    pub tasks: Arc<ThreadPool>,
    timing: EngineTiming,
    pub(crate) extraction: SceneExtractor,
}
impl Engine {
    pub fn new(world: World, technique: Arc<dyn Technique>) -> Result<Self> {
        let mut engine = Self::start_workers(world, technique)?;
        engine.camera = Camera::fit(&engine.world)?;
        engine.prewarm_technique(engine.technique.as_ref(), &engine.materials)?;
        Ok(engine)
    }

    /// Open a world with built-in engine systems and default forward rendering.
    pub fn open(mut world: World) -> Result<Self> {
        let loader = transition::DefaultWorldLoader;
        loader.restore(&mut world)?;
        let mut engine = Self::start_workers(world, Arc::new(crate::render::Forward::default()))?;
        let config = loader.configure(&engine.world, &engine.transition_context())?;
        config.apply(&mut engine);
        Ok(engine)
    }

    /// Open a world in Vulkan-free headless mode backed by [`crate::rhi::NullRhiBackend`].
    /// Runs full ECS simulation, scene extraction, and RDG compilation without a GPU driver.
    pub fn open_headless(mut world: World) -> Result<Self> {
        let loader = transition::DefaultWorldLoader;
        loader.restore(&mut world)?;
        let mut engine =
            Self::start_workers_mode(world, Arc::new(crate::render::Forward::default()), true)?;
        let config = loader.configure(&engine.world, &engine.transition_context())?;
        config.apply(&mut engine);
        Ok(engine)
    }

    /// Create a Vulkan-free headless engine with an explicit rendering technique.
    pub fn new_headless(world: World, technique: Arc<dyn Technique>) -> Result<Self> {
        let mut engine = Self::start_workers_mode(world, technique, true)?;
        engine.camera = Camera::fit(&engine.world)?;
        Ok(engine)
    }

    /// Start the pipeline before the caller applies its scene-specific camera and systems.
    pub(crate) fn start_workers(world: World, technique: Arc<dyn Technique>) -> Result<Self> {
        Self::start_workers_mode(world, technique, false)
    }

    fn start_workers_mode(
        mut world: World,
        technique: Arc<dyn Technique>,
        headless: bool,
    ) -> Result<Self> {
        crate::render::clusters::archive::register_scene_cluster_loader();
        world.validate()?;
        crate::movement::validate_configuration()?;
        let settings = EngineSettings::load()?;
        let audio = if headless {
            crate::audio::Audio::null()
        } else {
            crate::audio::Audio::configured()?
        };
        let workers = match std::env::var("RENDER_LAB_WORKERS") {
            Ok(s) => {
                let n = s.parse::<usize>()?;
                anyhow::ensure!(n > 0, "worker count must be positive");
                n
            }
            Err(_) => thread::available_parallelism()
                .map_or(settings.min_workers, usize::from)
                .clamp(settings.min_workers, settings.max_workers),
        };
        let tasks = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(workers)
                .thread_name(|i| format!("lab-task-{i}"))
                .build()?,
        );
        let (pipeline, device) = if headless {
            Pipeline::start_headless(&tasks, settings)?
        } else {
            Pipeline::start(&tasks, settings)?
        };
        let cluster_pager = crate::render::clusters::new_shared_page_pool()?;
        let extraction = SceneExtractor::default().with_pose_workers(tasks.clone());
        Ok(Self {
            capture_viewport: false,
            initial_view: None,
            opening_settled: false,
            world_epoch: 1,
            auto_rebase_cells: 32,
            transition: Default::default(),
            world_loader: None,
            window: None,
            materials: Default::default(),
            residency: crate::scene::regions::Residency::open_runtime(&mut world)?,
            route_origin: world.region_origin,
            world: Arc::new(world),
            camera: Camera::default(),
            camera_control: Default::default(),
            camera_route: None,
            post: Default::default(),
            dlss_unavailable: device.dlss_unavailable,
            ray_caps: device.ray_caps,
            audio,
            schedule: Schedule::default(),
            movement: Default::default(),
            sim_lod: Default::default(),
            threading_mode: SimulationThreadingMode::Lockstep,
            physics_step_hz: crate::config::simulation::movement().fixed_step_hz as f32,
            physics_thread: None,
            physics_callbacks: Vec::new(),
            native_replaced_fixed_keys: Vec::new(),
            last_blocked_actors: Default::default(),
            last_region_waiting: false,
            latest_physics: Arc::new(crate::physics::PhysicsSnapshot::default()),
            uaf_runtime: crate::animation::UafAsyncRuntime::new(),
            latest_poses: Arc::new(crate::animation::PoseOutputBatch::default()),
            override_revision: 0,
            technique,
            tasks,
            pipeline,
            pipelines: device.pipelines,
            cluster_pager,
            timing: EngineTiming {
                origin: Instant::now(),
                tick_id: 0,
                world_step_us: Default::default(),
                snapshot_id: 0,
                skipped: 0,
            },
            extraction,
        })
    }
    pub(crate) fn reset_for_new_world(&mut self) {
        self.discard_physics_thread();
        self.physics_callbacks.clear();
        self.native_replaced_fixed_keys.clear();
        self.last_blocked_actors.clear();
        self.last_region_waiting = false;
        self.uaf_runtime.set_evaluators(Vec::new());
        self.latest_poses = Arc::new(crate::animation::PoseOutputBatch::default());
        self.override_revision = 0;
        self.extraction.reset();
        self.post.reset();
        self.sim_lod = Default::default();
        self.camera_control = Default::default();
        self.initial_view = None;
        self.opening_settled = false;
        self.world_epoch = self.world_epoch.wrapping_add(1).max(1);
    }

    pub fn is_async_physics_running(&self) -> bool {
        self.physics_thread.is_some()
    }

    pub fn is_native_physics_running(&self) -> bool {
        self.physics_thread.as_ref().is_some_and(|h| h.is_native())
    }

    pub fn set_physics_callbacks(
        &mut self,
        callbacks: Vec<transition::PhysicsCallbackFactory>,
        replaced_fixed_keys: Vec<&'static str>,
    ) {
        self.physics_callbacks = callbacks;
        self.native_replaced_fixed_keys = replaced_fixed_keys;
    }

    /// Push an incremental [`crate::movement::PhysicsSceneDelta`] directly to `lab-physics`
    /// without pausing or restarting the thread.
    pub fn send_physics_delta(&self, delta: crate::movement::PhysicsSceneDelta) -> bool {
        if let Some(handle) = &self.physics_thread {
            handle.send_urgent(PhysicsCommand::ApplyDelta(delta));
            true
        } else {
            false
        }
    }

    /// Adjust the global gravity scale live on `lab-physics` (zero thread restart).
    pub fn set_global_gravity_scale(&mut self, scale: f32) -> Result<()> {
        anyhow::ensure!(
            scale.is_finite() && (0.05..=5.0).contains(&scale),
            "gravity scale must be in 0.05..=5.0"
        );
        if let Some(handle) = &self.physics_thread
            && handle.is_native()
        {
            handle.send_urgent(PhysicsCommand::ApplyDelta(
                crate::movement::PhysicsSceneDelta::SetGlobalGravityScale(scale),
            ));
        }
        Ok(())
    }

    pub fn threading_mode(&self) -> SimulationThreadingMode {
        self.threading_mode
    }

    pub fn physics_step_hz(&self) -> f32 {
        self.physics_step_hz
    }

    pub fn set_physics_step_hz(&mut self, hz: f32) -> Result<()> {
        anyhow::ensure!(
            hz.is_finite() && (15.0..=240.0).contains(&hz),
            "physics step frequency must be in 15..=240 Hz"
        );
        self.physics_step_hz = hz;
        if let Some(handle) = &self.physics_thread {
            handle.send_urgent(PhysicsCommand::SetTargetHz(hz));
        }
        Ok(())
    }

    /// Switch between dedicated `lab-physics` async thread and deterministic lockstep mode.
    pub fn set_threading_mode(&mut self, mode: SimulationThreadingMode) -> Result<()> {
        if self.threading_mode == mode {
            if mode == SimulationThreadingMode::Async && self.physics_thread.is_none() {
                self.start_physics_thread()?;
            }
            return Ok(());
        }
        match mode {
            SimulationThreadingMode::Async => {
                self.threading_mode = SimulationThreadingMode::Async;
                self.start_physics_thread()?;
            }
            SimulationThreadingMode::Lockstep => {
                self.stop_physics_thread()?;
                self.threading_mode = SimulationThreadingMode::Lockstep;
            }
        }
        Ok(())
    }

    pub(crate) fn start_physics_thread(&mut self) -> Result<()> {
        if self.physics_thread.is_some() {
            return Ok(());
        }
        let use_native = self
            .schedule
            .can_run_native_physics(&self.native_replaced_fixed_keys);
        if use_native {
            let mut callbacks = Vec::with_capacity(self.physics_callbacks.len());
            for factory in &self.physics_callbacks {
                callbacks.push(factory(&self.world)?);
            }
            let scene = crate::movement::PhysicsScene::from_world(
                &self.world,
                self.world_epoch,
                callbacks,
            )?;
            if self.residency.is_some() || self.world.regions.is_some() {
                Arc::make_mut(&mut self.world).set_track_region_stream_deltas(true);
            }
            self.last_blocked_actors = self.world.region_blocked_actors().clone();
            self.last_region_waiting = self.world.region_waiting();
            let handle =
                AsyncPhysicsHandle::spawn_native(scene, self.tasks.clone(), self.physics_step_hz)?;
            self.physics_thread = Some(handle);
        } else {
            let fixed = self.schedule.extract_fixed_schedule();
            let handle = AsyncPhysicsHandle::spawn_legacy(
                self.world.clone(),
                fixed,
                self.movement.clone(),
                self.tasks.clone(),
                self.world_epoch,
                self.physics_step_hz,
            )?;
            self.physics_thread = Some(handle);
        }
        Ok(())
    }

    pub(crate) fn discard_physics_thread(&mut self) {
        if let Some(handle) = self.physics_thread.take() {
            handle.discard();
        }
    }

    pub(crate) fn stop_physics_thread(&mut self) -> Result<()> {
        let Some(handle) = self.physics_thread.take() else {
            return Ok(());
        };
        let state = handle.shutdown()?;
        match state {
            physics_thread::PhysicsSyncState::Native {
                scene, snapshot, ..
            } => {
                let w = Arc::make_mut(&mut self.world);
                w.set_track_region_stream_deltas(false);
                scene.sync_back_to_world(w)?;
                self.latest_physics = snapshot;
            }
            physics_thread::PhysicsSyncState::Legacy {
                world,
                fixed_schedule,
                movement,
                snapshot,
                ..
            } => {
                self.world = world;
                self.schedule.restore_fixed_schedule(*fixed_schedule);
                self.movement = movement;
                self.latest_physics = snapshot;
            }
        }
        self.extraction.reset();
        Ok(())
    }

    /// Temporarily synchronize `lab-physics` back onto the main thread for authoritative
    /// world edits (save, console mutations, map transitions). Returns `true` if Async mode
    /// was active and should be resumed via [`Self::resume_async_physics`].
    pub fn suspend_async_physics(&mut self) -> Result<bool> {
        if self.physics_thread.is_some() {
            self.stop_physics_thread()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn resume_async_physics(&mut self) -> Result<()> {
        if self.threading_mode == SimulationThreadingMode::Async && self.physics_thread.is_none() {
            self.start_physics_thread()?;
        }
        Ok(())
    }

    /// Non-blocking movement input dispatch: enqueues into `CommandBuffer` in Async mode
    /// or writes directly in Lockstep mode.
    pub fn apply_movement_input(
        &mut self,
        actor: crate::scene::Id,
        input: crate::movement::MovementInput,
        context: crate::movement::MoveContext,
    ) -> Result<()> {
        if let Some(handle) = &self.physics_thread {
            handle.send(PhysicsCommand::ApplyInput {
                actor,
                input,
                context,
            });
            Ok(())
        } else {
            self.movement
                .apply_input(Arc::make_mut(&mut self.world), actor, input, context)
        }
    }

    pub fn physics_snapshot(&self) -> &Arc<crate::physics::PhysicsSnapshot> {
        &self.latest_physics
    }

    pub fn physics_metrics(&self) -> crate::physics::PhysicsThreadMetrics {
        self.latest_physics.metrics
    }

    pub fn uaf_metrics(&self) -> crate::animation::UafAsyncMetrics {
        self.uaf_runtime.metrics()
    }

    pub fn set_uaf_evaluators(
        &mut self,
        evaluators: Vec<Box<dyn crate::animation::UafActorEvaluator>>,
    ) {
        self.uaf_runtime.set_evaluators(evaluators);
    }

    pub fn latest_uaf_poses(&self) -> &Arc<crate::animation::PoseOutputBatch> {
        &self.latest_poses
    }

    /// Smoothly interpolated actor world translation (reads wait-free `PhysicsSnapshot` first).
    pub fn actor_world_position(&self, id: crate::scene::Id) -> Option<glam::Vec3> {
        if let Some(actor) = self.latest_physics.actor(id) {
            let alpha = if self.extraction.substep_interpolation()
                && self.latest_physics.metrics.async_mode
            {
                self.latest_physics.interpolation_alpha(Instant::now())
            } else {
                1.0
            };
            let local = crate::physics::interpolate_mat4(actor.prev_local, actor.curr_local, alpha);
            return Some(local.w_axis.truncate());
        }
        self.world
            .entities
            .get(&id)
            .map(|e| e.local.w_axis.truncate())
    }
    pub fn set_world_loader(&mut self, loader: Arc<dyn WorldLoader>) {
        self.world_loader = Some(loader);
    }
    pub(crate) fn effective_world_loader(&self) -> Arc<dyn WorldLoader> {
        self.world_loader
            .clone()
            .unwrap_or_else(|| Arc::new(transition::DefaultWorldLoader))
    }
    pub fn transition_status(&self) -> Option<TransitionStatus> {
        self.transition.status()
    }
    pub fn cancel_transition(&mut self) {
        self.transition.cancel();
    }
    pub fn preload_map(&mut self, target: &str, dest: TransitionDestination) -> Result<()> {
        transition::preload(self, target, dest)
    }
    pub fn begin_map_switch(
        &mut self,
        target: &str,
        dest: TransitionDestination,
    ) -> Result<TransitionOutcome> {
        transition::begin_switch(self, target, dest)
    }
    pub(crate) fn transition_context(&self) -> TransitionContext {
        TransitionContext {
            tasks: self.tasks.clone(),
            ray_caps: self.ray_caps,
            pipelines: self.pipelines.clone(),
            pager: Some(self.cluster_pager.clone()),
        }
    }
    /// Isolated transition context with a fresh staging `SharedPagePool` so background preloads
    /// or candidate world reconfigurations never mutate the live world's cluster page pool.
    pub(crate) fn staging_transition_context(&self) -> Result<TransitionContext> {
        Ok(TransitionContext {
            tasks: self.tasks.clone(),
            ray_caps: self.ray_caps,
            pipelines: self.pipelines.clone(),
            pager: Some(crate::render::clusters::new_shared_page_pool()?),
        })
    }
    pub fn replace_world(&mut self, mut world: World) -> Result<()> {
        let loader = self.effective_world_loader();
        world.validate()?;
        loader.restore(&mut world)?;
        let ctx = self.staging_transition_context()?;
        let config = loader.configure(&world, &ctx)?;
        let residency = crate::scene::regions::Residency::open_runtime(&mut world)?;
        self.cancel_transition();
        transition::commit_prepared(
            self,
            transition::PreparedScene {
                world,
                residency,
                config,
                pager: ctx.pager,
            },
        )
    }
    pub fn replace_target(&mut self, target: &str) -> Result<()> {
        let loader = self.effective_world_loader();
        let world = loader.load_target(target)?;
        self.replace_world(world)
    }

    /// Re-restore and reconfigure an edited candidate world, refreshing residency, extraction,
    /// cluster page bindings, lifecycle hooks, and world epoch cleanly.
    pub fn reconfigure_world(&mut self, mut candidate: World) -> Result<()> {
        let was_async = self.suspend_async_physics()?;
        let loader = self.effective_world_loader();
        candidate.clocks = self.schedule.checkpoints(&candidate);
        loader.restore(&mut candidate)?;
        let ctx = self.staging_transition_context()?;
        let prepared = loader.configure(&candidate, &ctx)?;
        let residency = crate::scene::regions::Residency::open_runtime(&mut candidate)?;
        self.cancel_transition();
        loader.on_unload(self);
        self.extraction.reset();
        self.post.reset();
        if let Some(pager) = ctx.pager {
            self.cluster_pager = pager;
        } else {
            self.cluster_pager.lock().unwrap().reset();
        }
        self.residency = residency;
        self.world = Arc::new(candidate);
        self.world_epoch = self.world_epoch.wrapping_add(1).max(1);
        prepared.apply(self);
        loader.on_loaded(self);
        if was_async {
            self.resume_async_physics()?;
        }
        Ok(())
    }
    /// Save committed component state and the clock phase needed to resume at the next substep.
    pub fn save_scene(&self, path: &std::path::Path) -> Result<()> {
        if let Some(handle) = &self.physics_thread {
            let synced = handle.sync_world_copy(&self.world)?;
            synced.save_with_clocks(path, &self.schedule.checkpoints(&synced))
        } else {
            self.world
                .save_with_clocks(path, &self.schedule.checkpoints(&self.world))
        }
    }
    /// Prepare known GPU pipelines during loading, before publishing a new technique.
    pub fn prewarm_technique(
        &self,
        technique: &dyn Technique,
        materials: &crate::render::MaterialPrograms,
    ) -> Result<crate::rhi::PipelineWarmup> {
        assembly::prewarm(technique, materials, &self.pipelines, &self.tasks)
    }

    pub fn dlss_unavailable(&self) -> Option<&str> {
        self.dlss_unavailable.as_deref()
    }

    pub fn select_post(&mut self, mode: post::Mode) -> Result<()> {
        if mode.uses_ngx()
            && let Some(reason) = self.dlss_unavailable()
        {
            anyhow::bail!("DLSS unavailable: {reason}");
        }
        self.post.select(mode);
        Ok(())
    }
    /// Shift the simulation and the primary camera into a nearby integer cell frame.
    /// External cameras should subtract the returned vector from their target on this boundary.
    pub fn rebase_regions(&mut self, origin: [i64; 2]) -> Result<glam::Vec3> {
        // Native Chaos physics rebases in-place asynchronously with ZERO OS thread teardown!
        if self.is_native_physics_running() {
            let shift = Arc::make_mut(&mut self.world).rebase_regions(origin)?;
            self.camera.target -= shift;
            self.sim_lod.camera_eye -= shift;
            if let Some(residency) = &mut self.residency {
                residency.rebase(origin);
            }
            if let Some(handle) = &self.physics_thread {
                handle.send_urgent(PhysicsCommand::RebaseOrigin {
                    new_origin: origin,
                    shift,
                });
            }
            return Ok(shift);
        }
        let was_async = self.suspend_async_physics()?;
        let shift = Arc::make_mut(&mut self.world).rebase_regions(origin)?;
        self.camera.target -= shift;
        self.sim_lod.camera_eye -= shift;
        if let Some(residency) = &mut self.residency {
            residency.rebase(origin);
        }
        if was_async {
            self.resume_async_physics()?;
        }
        Ok(shift)
    }
    pub fn set_camera_route(&mut self, route: Option<crate::render::CameraRoute>) {
        self.route_origin = self.world.region_origin;
        self.camera_route = route;
    }
    pub fn route_camera(&self, route: crate::render::CameraRoute, progress: f32) -> Camera {
        let mut camera = (route.sample)(progress);
        camera.target -=
            crate::scene::regions::cell_offset(self.world.region_origin, self.route_origin);
        camera
    }
    /// Advance residency, audio and simulation together, including ticks with no render request.
    pub fn advance_world(&mut self, dt: f32, secondary_camera: Option<Camera>) -> Result<()> {
        let _ = self.advance_world_step(dt, secondary_camera.as_slice())?;
        Ok(())
    }

    /// Latest simulation tick and admitted snapshot, for delimiting live telemetry.
    pub fn frame_ids(&self) -> (u64, u64) {
        (self.timing.tick_id, self.timing.snapshot_id)
    }

    pub fn world_step_us(&self) -> WorldStepTimings {
        self.timing.world_step_us
    }
    fn advance_world_step(&mut self, dt: f32, extra_cameras: &[Camera]) -> Result<glam::Vec3> {
        let started = Instant::now();
        let mut total_shift = glam::Vec3::ZERO;
        let transitioned = !self.transition.spatial_request() && transition::poll_and_commit(self)?;
        let eye = self.camera.eye();
        self.audio.set_listener(crate::audio::AudioListener {
            position: eye,
            forward: (self.camera.target - eye).normalize_or(glam::Vec3::NEG_Z),
            up: glam::Vec3::Y,
        });
        self.audio.update();
        let residency_start = Instant::now();
        if let Some(residency) = &mut self.residency {
            let mut views = Vec::new();
            self.technique.residency_views(self.camera, &mut views);
            if !transitioned {
                for &camera in extra_cameras {
                    self.technique.residency_views(camera, &mut views);
                }
            }
            if self.physics_thread.is_some() {
                let live = self.latest_physics.clone();
                let w = Arc::make_mut(&mut self.world);
                w.set_track_region_stream_deltas(true);
                residency.advance_drivers_with_positions(
                    w,
                    &views,
                    &self.movement,
                    |id| live.world_position(id),
                    dt,
                )?;
            } else {
                residency.advance_drivers(
                    Arc::make_mut(&mut self.world),
                    &views,
                    &self.movement,
                    dt,
                )?;
            }
        }
        // Marshal any World Partition cell activations/hibernations asynchronously into lab-physics!
        if self.is_native_physics_running() {
            let deltas = Arc::make_mut(&mut self.world).drain_region_stream_deltas();
            if !deltas.is_empty() {
                let mut per_cell_add: std::collections::BTreeMap<[i64; 2], Vec<crate::scene::Id>> =
                    std::collections::BTreeMap::new();
                let mut removed_ids: Vec<crate::scene::Id> = Vec::new();
                for d in deltas {
                    match d {
                        crate::scene::regions::RegionStreamDelta::Activated { cell, ids } => {
                            per_cell_add.entry(cell).or_default().extend(ids);
                        }
                        crate::scene::regions::RegionStreamDelta::Hibernated { ids }
                        | crate::scene::regions::RegionStreamDelta::Destroyed { ids } => {
                            removed_ids.extend(ids);
                        }
                    }
                }
                if !removed_ids.is_empty()
                    && let Some(handle) = &self.physics_thread
                {
                    handle.send(PhysicsCommand::ApplyDelta(
                        crate::movement::PhysicsSceneDelta::RemoveEntities(removed_ids),
                    ));
                }
                for (cell, ids) in per_cell_add {
                    if let Ok(delta) = crate::movement::PhysicsScene::extract_stream_in_delta(
                        &self.world,
                        cell,
                        &ids,
                    ) && let Some(handle) = &self.physics_thread
                    {
                        handle.send(PhysicsCommand::ApplyDelta(delta));
                    }
                }
            }
            let waiting = self.world.region_waiting();
            let blocked = self.world.region_blocked_actors();
            if waiting != self.last_region_waiting || *blocked != self.last_blocked_actors {
                self.last_region_waiting = waiting;
                self.last_blocked_actors = blocked.clone();
                if let Some(handle) = &self.physics_thread {
                    handle.send(PhysicsCommand::ApplyDelta(
                        crate::movement::PhysicsSceneDelta::SetContactBlocked {
                            blocked: self.last_blocked_actors.clone(),
                            global_waiting: waiting,
                        },
                    ));
                }
            }
        }
        let simulation_start = Instant::now();
        if self.physics_thread.is_some() {
            // Frame/render systems (DayNight, Wind, SurfaceEffects, Players, Morphs) always stay on GT!
            if self.schedule.has_frame_systems() {
                self.schedule
                    .tick_frame_only(&mut self.world, dt, &self.tasks)?;
            }
            let handle = self.physics_thread.as_mut().unwrap();
            let want_pause = dt <= 0.0;
            if handle.is_paused() != want_pause {
                handle.set_paused(want_pause);
            }
            let mut next_lod = self.sim_lod;
            if next_lod.enabled {
                next_lod.camera_eye = self.camera.eye();
                next_lod.focused_actor = self.movement.target(&self.world);
            }
            if next_lod != self.sim_lod {
                self.sim_lod = next_lod;
                handle.send(PhysicsCommand::SetSimLod(next_lod));
            }
            // Wait-free O(1) snapshot acquisition from dedicated lab-physics thread.
            self.latest_physics = handle.latest_snapshot();
            if self.uaf_runtime.has_evaluators() {
                self.uaf_runtime.kick_async(
                    self.latest_physics.clone(),
                    self.sim_lod,
                    dt,
                    &self.tasks,
                );
                self.latest_poses = self.uaf_runtime.latest_batch();
            }
        } else {
            if self.sim_lod.enabled {
                self.sim_lod.camera_eye = self.camera.eye();
                self.sim_lod.focused_actor = self.movement.target(&self.world);
                let lod_changed = self
                    .world
                    .simulation_resources
                    .get(crate::animation::SIM_LOD_CONFIG)
                    .and_then(|v| v.downcast_ref::<crate::animation::SimLodConfig>())
                    .is_none_or(|cur| *cur != self.sim_lod);
                if lod_changed {
                    Arc::make_mut(&mut self.world)
                        .simulation_resources
                        .insert(crate::animation::SIM_LOD_CONFIG, Arc::new(self.sim_lod));
                }
            } else if self
                .world
                .simulation_resources
                .get(crate::animation::SIM_LOD_CONFIG)
                .and_then(|v| v.downcast_ref::<crate::animation::SimLodConfig>())
                .is_some_and(|cur| cur.enabled)
            {
                Arc::make_mut(&mut self.world)
                    .simulation_resources
                    .insert(crate::animation::SIM_LOD_CONFIG, Arc::new(self.sim_lod));
            }
            let lockstep_start = Instant::now();
            self.schedule.tick(&mut self.world, dt, &self.tasks)?;
            let step_us = lockstep_start.elapsed().as_micros() as u64;
            let step_seconds = 1.0 / self.physics_step_hz.clamp(15.0, 240.0);
            let next_tick = self.latest_physics.tick.saturating_add(1);
            self.latest_physics = physics_thread::capture_physics_snapshot(
                &self.world,
                self.world_epoch,
                next_tick,
                step_seconds,
                crate::physics::PhysicsThreadMetrics {
                    step_us,
                    actual_hz: if dt > 1e-4 {
                        1.0 / dt
                    } else {
                        self.physics_step_hz
                    },
                    substeps_last_wakeup: ((dt / step_seconds).round() as u32).max(1),
                    total_substeps: next_tick,
                    commands_drained: 0,
                    async_mode: false,
                    streaming: Default::default(),
                },
                &std::collections::BTreeMap::new(),
            );
            if self.uaf_runtime.has_evaluators() {
                self.latest_poses = self.uaf_runtime.evaluate_sync(
                    &self.latest_physics,
                    self.sim_lod,
                    dt,
                    &self.tasks,
                );
            }
        }
        let ownership_start = Instant::now();
        if let Some(rt) = &mut self.residency {
            if self.physics_thread.is_some() {
                let live = self.latest_physics.clone();
                rt.complete_actor_step_with_positions(Arc::make_mut(&mut self.world), |id| {
                    live.world_position(id)
                });
            } else {
                rt.complete_actor_step(Arc::make_mut(&mut self.world));
            }
        }
        let portals_start = Instant::now();
        self.timing.tick_id += 1;
        if !transition::step_portals(self)?
            && self.auto_rebase_cells > 0
            && self.world.regions.is_some()
        {
            let threshold = self.auto_rebase_cells as f32 * crate::scene::regions::CELL;
            let camera_anchor = self.camera.target;
            let anchor = self
                .movement
                .target(&self.world)
                .and_then(|id| {
                    if self.physics_thread.is_some()
                        && let Some(p) = self.latest_physics.world_position(id)
                    {
                        return Some(p);
                    }
                    self.world
                        .entities
                        .get(&id)
                        .filter(|e| e.parent.is_none())
                        .map(|e| e.local.w_axis.truncate())
                })
                .filter(|pos| pos.distance_squared(camera_anchor) <= (threshold * 0.75).powi(2))
                .unwrap_or(camera_anchor);
            if anchor.x.abs() >= threshold || anchor.z.abs() >= threshold {
                let next_origin = self.world.region_cell_at(anchor);
                if next_origin != self.world.region_origin {
                    total_shift += self.rebase_regions(next_origin)?;
                }
            }
        }
        let us = |end: Instant, begin: Instant| (end - begin).as_micros() as u64;
        self.timing.world_step_us = WorldStepTimings {
            transition_audio: us(residency_start, started),
            residency: us(simulation_start, residency_start),
            simulation: us(ownership_start, simulation_start),
            ownership: us(portals_start, ownership_start),
            portals_rebase: us(Instant::now(), portals_start),
        };
        Ok(total_shift)
    }

    pub fn tick(&mut self, dt: f32, extent: [u32; 2]) -> Result<bool> {
        self.tick_with_view(dt, extent, None)
    }
    pub fn tick_with_view(
        &mut self,
        dt: f32,
        extent: [u32; 2],
        secondary: Option<OffscreenView>,
    ) -> Result<bool> {
        if let Some(view) = secondary {
            self.tick_with_views(dt, extent, &[(crate::render::ViewId::SECONDARY, view)])
        } else {
            self.tick_with_views(dt, extent, &[])
        }
    }

    /// Advance one tick and evaluate the primary viewport alongside any number of offscreen views
    /// identified by distinct non-primary [`ViewId`](crate::render::ViewId)s.
    pub fn tick_with_views(
        &mut self,
        dt: f32,
        extent: [u32; 2],
        extra_views: &[(crate::render::ViewId, OffscreenView)],
    ) -> Result<bool> {
        if self.window.is_none() {
            self.prepare_initial_view(extent)?;
        } else {
            self.opening_settled = true;
        }
        let target = self
            .window
            .map_or(FrameTarget::Readback, |handle| FrameTarget::Window {
                handle,
                capture: self.capture_viewport,
            });
        self.submit_views_to(dt, extent, extra_views.to_vec(), target, true)
    }
    /// Advance one tick and submit its full primary view without a surface or pixel readback.
    /// The bounded input channel blocks a faster producer. Drain ordered results between ticks.
    pub fn tick_headless(&mut self, dt: f32, extent: [u32; 2]) -> Result<()> {
        self.headless_view(dt, extent, false)?;
        Ok(())
    }

    /// Advance simulation with the interactive snapshot admission policy, rendering to GPU memory.
    /// Returns false if the renderer had no slot for this tick.
    pub fn try_tick_headless(&mut self, dt: f32, extent: [u32; 2]) -> Result<bool> {
        self.headless_view(dt, extent, true)
    }

    fn headless_view(&mut self, dt: f32, extent: [u32; 2], paced: bool) -> Result<bool> {
        anyhow::ensure!(
            self.window.is_none(),
            "headless ticks require an unattached viewport"
        );
        anyhow::ensure!(!extent.contains(&0), "invalid headless extent");
        self.opening_settled = true;
        self.submit_views_to(dt, extent, Vec::new(), FrameTarget::GpuOnly, paced)
    }
    /// Refine only the opening view before showing its first frame. Simulation time stays at zero.
    /// Call explicitly before starting a real-time tour clock to report startup separately.
    pub fn prepare_initial_view(&mut self, extent: [u32; 2]) -> Result<()> {
        let limit = self
            .world
            .regions
            .as_ref()
            .map_or(0, |index| index.startup_refinement_frames);
        if limit == 0 || self.opening_settled || self.initial_view.is_some() || extent.contains(&0)
        {
            if !extent.contains(&0) {
                self.opening_settled = true;
            }
            return Ok(());
        }
        self.opening_settled = true;
        let start = Instant::now();
        let window = self.window.take();
        let result = self.refine_view(extent, limit);
        self.window = window;
        let mut initial = result?;
        initial.preparation_ms = start.elapsed().as_secs_f64() * 1000.;
        self.initial_view = Some(initial);
        Ok(())
    }
    fn refine_view(&mut self, extent: [u32; 2], limit: u16) -> Result<InitialView> {
        let mut initial = InitialView::default();
        let mut quiet = 0;
        let convergence_keys = self.technique.convergence_counters();
        for _ in 0..limit {
            anyhow::ensure!(
                self.submit_views_to(0., extent, Vec::new(), FrameTarget::Readback, true)?,
                "opening view submission rejected"
            );
            let frame = self
                .wait_frame(std::time::Duration::from_secs(120))
                .ok_or_else(|| anyhow::anyhow!("opening view timed out"))?
                .map_err(anyhow::Error::msg)?;
            initial.frames += 1;
            let pages_ready = self
                .residency
                .as_ref()
                .is_none_or(|r| r.spawn_ready(&self.world, self.movement.target(&self.world)));
            let uploads_idle = convergence_keys
                .iter()
                .all(|key| frame.counters.get(key).copied().unwrap_or(0) == 0);
            quiet = if pages_ready && uploads_idle {
                quiet + 1
            } else {
                0
            };
            // Feedback from the previous GPU frame reaches the streamer on the next submission.
            if quiet >= 3 {
                initial.settled = true;
                break;
            }
        }
        Ok(initial)
    }
    fn submit_views_to(
        &mut self,
        dt: f32,
        extent: [u32; 2],
        mut extra_views: Vec<(crate::render::ViewId, OffscreenView)>,
        target: FrameTarget,
        paced: bool,
    ) -> Result<bool> {
        for &(id, view) in &extra_views {
            anyhow::ensure!(
                !id.is_primary(),
                "offscreen view cannot reuse ViewId::PRIMARY"
            );
            anyhow::ensure!(
                view.extent.iter().all(|&x| x > 0),
                "invalid offscreen view extent for {id:?}"
            );
            anyhow::ensure!(
                !view.post.mode().uses_ngx(),
                "offscreen views support off and TAA; NGX uses the primary viewport feature"
            );
        }
        let started = std::time::Instant::now();
        let epoch_before = self.world_epoch;
        let extra_cameras: Vec<Camera> = extra_views.iter().map(|(_, v)| v.camera).collect();
        let shift = self.advance_world_step(dt, &extra_cameras)?;
        if self.world_epoch == epoch_before && shift != glam::Vec3::ZERO {
            for (_, view) in &mut extra_views {
                view.camera.target -= shift;
            }
        }
        let extra_ids: Vec<crate::render::ViewId> = extra_views.iter().map(|&(id, _)| id).collect();
        let admission = if !paced {
            None
        } else if let Some(slot) = self.pipeline.admit(&extra_ids) {
            Some(slot)
        } else {
            self.timing.skipped += 1;
            return Ok(false);
        };
        let extraction_started = Instant::now();
        if self.extraction.visual_pose_budget().is_some() {
            self.extraction.focused_actor = self.movement.target(&self.world);
        }
        let overrides = self.build_render_overrides(extraction_started);
        let mut snapshot = self.extraction.snapshot_with_overrides(
            &self.world,
            self.camera,
            extent,
            self.materials.clone(),
            overrides.as_ref(),
        )?;
        snapshot.view_id = crate::render::ViewId::PRIMARY;
        snapshot.world_epoch = self.world_epoch;
        snapshot.delta_time = dt.max(0.0);
        snapshot.world_time = self.timing.origin.elapsed().as_secs_f64();
        if let Some(residency) = &self.residency {
            snapshot.region_proxies = residency.proxies();
            snapshot.region_holes = Some(residency.coverage_holes());
        }
        self.timing.snapshot_id += 1;
        let ready = Instant::now();
        let has_secondary = !extra_views.is_empty();
        let frame = Input {
            world_epoch: self.world_epoch,
            region_origin: self.world.region_origin,
            extra_views,
            admission,
            stamp: crate::render::FrameStamp {
                origin: Some(self.timing.origin),
                tick_id: self.timing.tick_id,
                snapshot_id: self.timing.snapshot_id,
                skipped_ticks: self.timing.skipped,
                has_secondary,
                tick_started: Some(started),
                snapshot_ready: Some(ready),
                ..Default::default()
            },
            target,
            main_ms: (extraction_started - started).as_secs_f64() * 1000.,
            extract_ms: (ready - extraction_started).as_secs_f64() * 1000.,
            snapshot,
            technique: self.technique.clone(),
            post: self.post,
        };
        self.pipeline.submit(frame)?;
        Ok(true)
    }
    fn build_render_overrides(
        &mut self,
        now: Instant,
    ) -> Option<crate::render::scene::RenderPoseOverrides> {
        let async_active = self.physics_thread.is_some();
        let has_uaf = !self.latest_poses.poses.is_empty();
        if !async_active && !has_uaf {
            return None;
        }
        self.override_revision = self.override_revision.wrapping_add(1).max(1);
        let mut out = crate::render::scene::RenderPoseOverrides {
            revision: self.override_revision,
            locals: Vec::new(),
            poses: Vec::new(),
        };
        if async_active {
            let alpha = if self.extraction.substep_interpolation() {
                self.latest_physics.interpolation_alpha(now)
            } else {
                1.0
            };
            out.locals
                .reserve(self.latest_physics.actors.len() + self.latest_physics.bodies.len());
            for a in self.latest_physics.actors.iter() {
                let m = crate::physics::interpolate_mat4(a.prev_local, a.curr_local, alpha);
                out.locals.push((a.id, m));
            }
            for b in self.latest_physics.bodies.iter() {
                let m = crate::physics::interpolate_mat4(b.prev_local, b.curr_local, alpha);
                out.locals.push((b.id, m));
            }
            for p in self.latest_physics.fixed_poses.iter() {
                out.poses
                    .push((p.revision, p.layout.clone(), p.locals.clone()));
            }
        }
        for p in self.latest_poses.poses.iter() {
            out.poses
                .push((p.revision, p.layout.clone(), p.locals.clone()));
        }
        (!out.is_empty()).then_some(out)
    }

    /// Attach a typed platform window handle for swapchain presentation.
    ///
    /// # Safety
    /// The window owner must keep the underlying native window alive until the engine stops.
    pub unsafe fn set_viewport_handle(&mut self, handle: crate::rhi::WindowHandle) {
        self.window = match handle {
            crate::rhi::WindowHandle::Headless => None,
            other => Some(other),
        };
    }

    /// # Safety
    /// The window owner must keep this Win32 child alive until the engine has stopped.
    pub unsafe fn set_viewport_window(&mut self, hwnd: isize) {
        unsafe {
            self.set_viewport_handle(crate::rhi::WindowHandle::win32(hwnd));
        }
    }
    /// Enable before driving a benchmark. Render admission applies backpressure when the
    /// ordered reader falls behind; simulation continues advancing on each tick.
    pub fn set_ordered_completions(&mut self, ordered: bool) {
        self.pipeline.completions().set_ordered(ordered);
    }
    pub fn set_substep_interpolation(&mut self, enabled: bool) {
        self.extraction.set_substep_interpolation(enabled);
    }
    pub fn substep_interpolation(&self) -> bool {
        self.extraction.substep_interpolation()
    }
    pub fn take_frame(&self) -> Option<FrameResult> {
        self.take_view_frame(crate::render::ViewId::PRIMARY)
    }
    pub fn take_secondary_frame(&self) -> Option<FrameResult> {
        self.take_view_frame(crate::render::ViewId::SECONDARY)
    }
    pub fn take_view_frame(&self, view: crate::render::ViewId) -> Option<FrameResult> {
        self.pipeline.completions().take(view)
    }
    /// Block on the completion condition variable until the primary view completes or `timeout` elapses.
    pub fn wait_frame(&self, timeout: std::time::Duration) -> Option<FrameResult> {
        self.wait_view_frame(crate::render::ViewId::PRIMARY, timeout)
    }
    /// Block on the completion condition variable until `view` completes or `timeout` elapses.
    pub fn wait_view_frame(
        &self,
        view: crate::render::ViewId,
        timeout: std::time::Duration,
    ) -> Option<FrameResult> {
        self.pipeline.completions().wait_for(view, timeout)
    }
    pub fn last_memory(&self) -> Option<crate::rhi::ManagedMemory> {
        self.pipeline.completions().primary_memory()
    }
}
#[cfg(test)]
mod pipeline_tests {
    use super::*;
    use crate::render::{Forward, FrameGraph};
    use std::{sync::Mutex, time::Duration};

    #[test]
    fn waiting_snapshot_slot_is_returned_on_failure_or_dequeue() {
        let slot = Default::default();
        let held = pipeline::Admission::reserve(&slot).unwrap();
        assert!(pipeline::Admission::reserve(&slot).is_none());
        drop(held);
        assert!(pipeline::Admission::reserve(&slot).is_some());
    }

    #[test]
    #[ignore = "requires Vulkan descriptor heap"]
    fn failed_rhi_snapshot_invalidates_pose_history_and_preserves_frame_ids() -> Result<()> {
        struct Probe {
            resets: Arc<Mutex<Vec<bool>>>,
        }
        impl Technique for Probe {
            fn needs_surface_motion(&self, _: &Snapshot) -> bool {
                true
            }
            fn build(&self, snapshot: &Snapshot) -> Result<FrameGraph> {
                let mut resets = self.resets.lock().unwrap();
                resets.push(snapshot.temporal.as_ref().unwrap().previous_scene.is_none());
                if resets.len() == 2 {
                    // Compiles as an ordinary buffer, rejected by the device extent check before allocation.
                    let mut g = FrameGraph::new([1_000_000, 1]);
                    let output = g.input("oversize extent", vec![0; 4_000_000]);
                    g.set_output(output);
                    return Ok(g);
                }
                Forward::default().build(snapshot)
            }
        }
        let resets = Arc::new(Mutex::new(Vec::new()));
        let mut engine = Engine::new(
            World::demo(),
            Arc::new(Probe {
                resets: resets.clone(),
            }),
        )?;
        engine.set_ordered_completions(true);
        for id in 1..=4 {
            assert!(engine.tick(1. / 60., [96, 64])?);
            let start = Instant::now();
            let result = loop {
                if let Some(result) = engine.take_frame() {
                    break result;
                }
                anyhow::ensure!(start.elapsed() < Duration::from_secs(15), "frame timeout");
                thread::sleep(Duration::from_millis(1));
            };
            if id == 2 {
                assert!(
                    result
                        .err()
                        .unwrap()
                        .contains("viewport exceeds device limits")
                );
                continue;
            }
            let frame = result.map_err(anyhow::Error::msg)?;
            let p = &frame.profile;
            assert_eq!((p.tick_id, p.snapshot_id), (id, id));
            assert_eq!(p.history_generation, u64::from(id > 2));
            let t = p.cpu_times_us.as_ref().unwrap();
            let marks = [
                t.tick, t.snapshot, t.render, t.plan, t.rhi, t.acquire, t.submit, t.retired,
            ];
            assert!(marks.windows(2).all(|w| w[0] <= w[1]));
            assert!(t.present_return.is_none());
        }
        assert_eq!(*resets.lock().unwrap(), [true, false, true, false]);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4 and VK_EXT_descriptor_heap"]
    fn three_simultaneous_views_render_with_independent_histories() -> Result<()> {
        let mut engine = Engine::open(World::demo())?;
        engine.set_ordered_completions(true);
        engine.post.select(post::Mode::Taa);
        let mut taa = post::Settings::default();
        taa.select(post::Mode::Taa);
        let view2 = OffscreenView {
            camera: Camera {
                yaw: engine.camera.yaw + 0.6,
                ..engine.camera
            },
            extent: [64, 48],
            post: taa,
        };
        let view3 = OffscreenView {
            camera: Camera {
                yaw: engine.camera.yaw - 0.8,
                pitch: 0.4,
                ..engine.camera
            },
            extent: [48, 48],
            post: taa,
        };
        let third_id = crate::render::ViewId(2);
        let wait = |engine: &Engine, view: crate::render::ViewId| -> Result<Frame> {
            let start = Instant::now();
            loop {
                if let Some(res) = engine.take_view_frame(view) {
                    return res.map_err(anyhow::Error::msg);
                }
                anyhow::ensure!(
                    start.elapsed() < Duration::from_secs(15),
                    "view {view:?} timeout"
                );
                thread::sleep(Duration::from_millis(1));
            }
        };
        for frame_idx in 1..=2u64 {
            assert!(engine.tick_with_views(
                1. / 60.,
                [80, 64],
                &[(crate::render::ViewId::SECONDARY, view2), (third_id, view3),],
            )?);
            let f0 = wait(&engine, crate::render::ViewId::PRIMARY)?;
            let f1 = wait(&engine, crate::render::ViewId::SECONDARY)?;
            let f2 = wait(&engine, third_id)?;
            assert_eq!(f0.profile.view_id, crate::render::ViewId::PRIMARY);
            assert_eq!(f1.profile.view_id, crate::render::ViewId::SECONDARY);
            assert_eq!(f2.profile.view_id, third_id);
            assert_eq!(
                (f0.sequence, f1.sequence, f2.sequence),
                (frame_idx, frame_idx, frame_idx)
            );
            assert_eq!(f0.extent, [80, 64]);
            assert_eq!(f1.extent, [64, 48]);
            assert_eq!(f2.extent, [48, 48]);
        }
        Ok(())
    }
}
