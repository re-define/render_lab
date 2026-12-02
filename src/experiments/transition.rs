//! Seamless asynchronous map preloading, atomic world handoff, and spatial `MapPortal` triggers.
use super::assembly::SceneConfiguration;
use crate::{
    engine::Engine,
    movement::character::CHARACTER_BODY,
    physics::{BoxCollider, BoxSurface, SensorPhase, SensorTracker},
    presets,
    render::clusters::SharedPagePool,
    rhi::{PipelineLibrary, RayCapabilities},
    scene::{Entity, Id, MotionPolicy, World, regions::Residency},
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Quat, Vec3};
use rayon::ThreadPool;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

pub const MAP_PORTAL: &str = "lab.map_portal";

fn default_preload_distance() -> f32 {
    96.0
}

fn default_preserve_motion() -> bool {
    true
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
    pub config: SceneConfiguration,
}

enum TransitionSource {
    Target(String),
    World(String, Box<World>),
}

impl TransitionSource {
    fn label(&self) -> &str {
        match self {
            Self::Target(s) | Self::World(s, _) => s,
        }
    }
}

struct SharedJob {
    target: String,
    dest: TransitionDestination,
    from_named_target: bool,
    started: Instant,
    cancelled: AtomicBool,
    phase: Mutex<TransitionPhase>,
    ready: Mutex<Option<PreparedScene>>,
}

#[derive(Default)]
pub(crate) struct MapTransition {
    job: Option<Arc<SharedJob>>,
    commit_when_ready: bool,
    camera_inside_portals: BTreeSet<Id>,
}

impl Drop for MapTransition {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl MapTransition {
    pub fn cancel(&mut self) {
        if let Some(job) = self.job.take() {
            job.cancelled.store(true, Ordering::Release);
        }
        self.commit_when_ready = false;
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

    pub fn reset_portal_tracking(&mut self) {
        self.camera_inside_portals.clear();
    }

    pub fn begin_preload(
        &mut self,
        tasks: Arc<ThreadPool>,
        ray_caps: RayCapabilities,
        pipelines: Arc<PipelineLibrary>,
        cluster_pager: SharedPagePool,
        target: &str,
        dest: TransitionDestination,
    ) -> Result<()> {
        let target = target.trim();
        ensure!(!target.is_empty(), "missing target map name or path");
        if let Some(existing) = &self.job
            && existing.from_named_target
            && existing.target == target
            && existing.dest == dest
            && !matches!(*existing.phase.lock().unwrap(), TransitionPhase::Failed(_))
        {
            return Ok(());
        }
        self.spawn_worker(
            tasks,
            ray_caps,
            pipelines,
            cluster_pager,
            TransitionSource::Target(target.to_owned()),
            dest,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn begin_world_switch(
        &mut self,
        tasks: Arc<ThreadPool>,
        ray_caps: RayCapabilities,
        pipelines: Arc<PipelineLibrary>,
        cluster_pager: SharedPagePool,
        label: impl Into<String>,
        world: World,
        dest: TransitionDestination,
    ) -> Result<()> {
        self.spawn_worker(
            tasks,
            ray_caps,
            pipelines,
            cluster_pager,
            TransitionSource::World(label.into(), Box::new(world)),
            dest,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_worker(
        &mut self,
        tasks: Arc<ThreadPool>,
        ray_caps: RayCapabilities,
        pipelines: Arc<PipelineLibrary>,
        cluster_pager: SharedPagePool,
        source: TransitionSource,
        dest: TransitionDestination,
        commit_when_ready: bool,
    ) -> Result<()> {
        self.cancel();
        let from_named_target = matches!(source, TransitionSource::Target(_));
        let job = Arc::new(SharedJob {
            target: source.label().to_owned(),
            dest,
            from_named_target,
            started: Instant::now(),
            cancelled: AtomicBool::new(false),
            phase: Mutex::new(TransitionPhase::Preloading),
            ready: Mutex::new(None),
        });
        let worker_job = job.clone();
        thread::Builder::new()
            .name("lab-map-load".into())
            .spawn(move || {
                let outcome = prepare_background(
                    &worker_job,
                    source,
                    &tasks,
                    ray_caps,
                    &pipelines,
                    cluster_pager,
                );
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
        self.commit_when_ready = commit_when_ready;
        Ok(())
    }
}

fn prepare_background(
    job: &SharedJob,
    source: TransitionSource,
    tasks: &ThreadPool,
    ray_caps: RayCapabilities,
    pipelines: &PipelineLibrary,
    cluster_pager: SharedPagePool,
) -> Result<PreparedScene> {
    let mut world = match source {
        TransitionSource::Target(ref target) => presets::load_target(target)?,
        TransitionSource::World(_, world) => *world,
    };
    if job.cancelled.load(Ordering::Acquire) {
        anyhow::bail!("cancelled");
    }
    world.validate()?;
    SceneConfiguration::restore(&mut world)?;
    let mut config =
        SceneConfiguration::for_context(&world, tasks, ray_caps, pipelines, Some(cluster_pager))?;
    apply_spawn_placement(&mut world, &mut config, &job.dest)?;
    let mut residency = Residency::open(&world)?;
    if let Some(rt) = &mut residency {
        let mut views = Vec::new();
        config.technique.residency_views(config.camera, &mut views);
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if job.cancelled.load(Ordering::Acquire) {
                anyhow::bail!("cancelled");
            }
            rt.advance_drivers(&mut world, &views, &config.movement, 0.0)?;
            let c = rt.counts();
            let missing = c.missing_visual + c.uncovered_cells;
            *job.phase.lock().unwrap() = TransitionPhase::StreamingSpawn {
                pending_pages: c.pending,
                missing_cells: missing,
            };
            if missing == 0 && c.blocked_actors == 0 && c.pending == 0 {
                break;
            }
            if Instant::now() >= deadline {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
    }
    Ok(PreparedScene {
        world,
        residency,
        config,
    })
}

fn apply_spawn_placement(
    world: &mut World,
    config: &mut SceneConfiguration,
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
    config: &mut SceneConfiguration,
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
    engine.transition.begin_preload(
        engine.tasks.clone(),
        engine.ray_caps,
        engine.pipelines.clone(),
        engine.cluster_pager.clone(),
        target,
        dest,
    )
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

pub fn begin_world_switch(
    engine: &mut Engine,
    label: impl Into<String>,
    world: World,
    dest: TransitionDestination,
) -> Result<TransitionOutcome> {
    engine.transition.begin_world_switch(
        engine.tasks.clone(),
        engine.ray_caps,
        engine.pipelines.clone(),
        engine.cluster_pager.clone(),
        label,
        world,
        dest,
    )?;
    if poll_and_commit(engine)? {
        Ok(TransitionOutcome::Committed)
    } else {
        Ok(TransitionOutcome::Pending)
    }
}

pub(crate) fn poll_and_commit(engine: &mut Engine) -> Result<bool> {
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
            engine.transition.commit_when_ready = false;
            engine.transition.reset_portal_tracking();
            commit_prepared(engine, prepared)?;
            Ok(true)
        }
        TransitionPhase::Failed(err) => {
            engine.transition.job = None;
            engine.transition.commit_when_ready = false;
            anyhow::bail!(
                "background map transition to {:?} failed: {err}",
                job.target
            )
        }
        TransitionPhase::Preloading | TransitionPhase::StreamingSpawn { .. } => Ok(false),
    }
}

pub(crate) fn commit_prepared(engine: &mut Engine, prepared: PreparedScene) -> Result<()> {
    let mut world = prepared.world;
    enable_character_sensors_if_portals(&mut world)?;
    engine.audio.stop_all();
    engine.residency = prepared.residency;
    engine.world = Arc::new(world);
    prepared.config.apply(engine);
    engine.reset_for_new_world();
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
    if poll_and_commit(engine)? {
        return Ok(true);
    }
    let portal_ids = engine.world.entities.component_owners(MAP_PORTAL).to_vec();
    if portal_ids.is_empty() {
        engine.transition.camera_inside_portals.clear();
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
    let transforms = engine.world.transforms()?;
    let traveler_pos = actor
        .and_then(|id| transforms.get(&id).map(|m| m.w_axis.truncate()))
        .unwrap_or_else(|| engine.camera.eye());

    let mut entered_portal: Option<MapPortal> = None;
    if let Some(id) = actor
        && let Some(body) = engine.world.character_body(id)?
        && let Some(sensors) = &body.sensors
    {
        for event in &sensors.events {
            if event.phase == SensorPhase::Enter
                && let Some(portal) = engine
                    .world
                    .typed_component::<MapPortal>(event.sensor, MAP_PORTAL)?
            {
                entered_portal = Some(portal.into_owned());
                break;
            }
        }
    } else {
        let mut currently_inside = BTreeSet::new();
        for &pid in &portal_ids {
            let Some(&world_xf) = transforms.get(&pid) else {
                continue;
            };
            let local_pt = world_xf.inverse().transform_point3(traveler_pos);
            if local_pt.abs().cmple(Vec3::splat(0.5)).all() {
                currently_inside.insert(pid);
                if !engine.transition.camera_inside_portals.contains(&pid)
                    && entered_portal.is_none()
                    && let Some(portal) =
                        engine.world.typed_component::<MapPortal>(pid, MAP_PORTAL)?
                {
                    entered_portal = Some(portal.into_owned());
                }
            }
        }
        engine.transition.camera_inside_portals = currently_inside;
    }

    if let Some(portal) = entered_portal {
        let dest = portal.destination();
        return Ok(begin_switch(engine, &portal.target, dest)? == TransitionOutcome::Committed);
    }

    if !engine.transition.commit_when_ready {
        let mut nearest: Option<(f32, MapPortal)> = None;
        for &pid in &portal_ids {
            let Some(&world_xf) = transforms.get(&pid) else {
                continue;
            };
            let Some(portal) = engine.world.typed_component::<MapPortal>(pid, MAP_PORTAL)? else {
                continue;
            };
            let dist = world_xf.w_axis.truncate().distance(traveler_pos);
            if dist <= portal.preload_distance
                && nearest.as_ref().is_none_or(|(best, _)| dist < *best)
            {
                nearest = Some((dist, portal.into_owned()));
            }
        }
        if let Some((_, portal)) = nearest {
            let dest = portal.destination();
            preload(engine, &portal.target, dest)?;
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
            material: Some(Material::default()),
            ..Default::default()
        });
        crate::render::clusters::prepare(&mut w)?;
        crate::render::clusters::set_region_bindings(
            &mut w,
            &[crate::render::clusters::RegionClusterBinding {
                tag: 1,
                mesh: cube,
                material: mat,
            }],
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

        let mut engine = crate::experiments::open(start_world)?;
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
            engine.transition.status().is_some(),
            "outer portal radius must start background map preloading"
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
        assert_eq!(
            Arc::as_ptr(&engine.cluster_pager),
            pager_ptr,
            "shared GPU page pool Arc must survive map transitions"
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
}
