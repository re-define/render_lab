mod assembly;
pub mod cartoon;
pub mod citadel;
pub mod city;
pub mod composition;
pub mod effects;
pub mod gaussian;
pub mod hair;
pub mod highlands;
use assembly::SceneConfiguration;
pub mod motion;
pub mod restir;
pub mod texture;
pub mod vegetation;
pub mod windward;
pub use crate::engine::transition::{
    MAP_PORTAL, MapPortal, TransitionDestination, TransitionOutcome, TransitionPhase,
    TransitionStatus, begin_switch, preload, spawn_portal,
};
#[cfg(test)]
#[path = "windward/streaming_acceptance.rs"]
mod windward_acceptance;
use crate::{
    engine::{ConfiguredWorld, Engine, Schedule, TransitionContext, WorldLoader},
    rdg::Resource,
    render::{
        Camera, Forward, FrameGraph, MaterialPrograms, Snapshot, SnapshotComponent, Technique,
        clusters,
    },
    scene::World,
};
use anyhow::Result;
use std::sync::Arc;

struct ExperimentWorldLoader;

impl WorldLoader for ExperimentWorldLoader {
    fn load_target(&self, target: &str) -> Result<World> {
        crate::presets::load_target(target)
    }

    fn restore(&self, world: &mut World) -> Result<()> {
        SceneConfiguration::restore(world)
    }

    fn configure(&self, world: &World, ctx: &TransitionContext) -> Result<ConfiguredWorld> {
        SceneConfiguration::for_context(
            world,
            &ctx.tasks,
            ctx.ray_caps,
            &ctx.pipelines,
            ctx.pager.clone(),
        )
    }
}

/// Render-time deformations are extracted with the scene, then registered before surface consumers.
struct Deformer {
    component: SnapshotComponent,
    prepare: fn(&mut FrameGraph, &Snapshot) -> Result<()>,
}
const DEFORMERS: &[Deformer] = &[Deformer {
    component: hair::SNAPSHOT,
    prepare: hair::prepare,
}];

pub(crate) fn has_deformation(scene: &crate::render::RenderScene) -> bool {
    DEFORMERS.iter().any(|d| scene.has_derived(d.component.key))
}
pub(crate) fn prepare_deformations(g: &mut FrameGraph, s: &Snapshot) -> Result<()> {
    for d in DEFORMERS
        .iter()
        .filter(|d| s.scene.has_derived(d.component.key))
    {
        (d.prepare)(g, s)?;
    }
    Ok(())
}

/// Overlays for the packed color buffer at display resolution after temporal resolve and tone mapping.
pub(super) struct VisibilityOverlay {
    pub component: SnapshotComponent,
    pub draw: fn(&mut FrameGraph, &Snapshot, Resource, Resource) -> Result<()>,
}
const VISIBILITY_OVERLAYS: &[VisibilityOverlay] = &[motion::silver::OVERLAY];

pub(super) fn draw_visibility_overlays(
    graph: &mut FrameGraph,
    snapshot: &Snapshot,
    visibility: Resource,
    color: Resource,
) -> Result<()> {
    for overlay in VISIBILITY_OVERLAYS {
        if snapshot.scene.has_derived(overlay.component.key) {
            (overlay.draw)(graph, snapshot, visibility, color)?;
        }
    }
    Ok(())
}

/// Register scene-wide render settings and experiment-owned derived data.
pub(crate) fn snapshot_components() -> impl Iterator<Item = SnapshotComponent> {
    [
        crate::render::SkinnedLodSettings::COMPONENT,
        SnapshotComponent::setting(crate::render::rays::VIEW),
        cartoon::SNAPSHOT,
        SnapshotComponent::setting(effects::SETTING),
        SnapshotComponent::setting(composition::SETTING),
        clusters::SNAPSHOT,
        SnapshotComponent::setting(clusters::REGION_BINDINGS_SETTING),
        SnapshotComponent::setting(clusters::COUNTED_REGION_TAGS),
        SnapshotComponent::setting(clusters::STREAM_BUDGET_SETTING),
        SnapshotComponent::setting(vegetation::SETTING),
    ]
    .into_iter()
    .chain(DEFORMERS.iter().map(|d| d.component))
    .chain(VISIBILITY_OVERLAYS.iter().map(|overlay| overlay.component))
    .chain(
        assembly::LIGHT_REGISTRY
            .iter()
            .map(|r| SnapshotComponent::setting(r.key)),
    )
}

/// Saved experiment settings restore all scene-bound systems and render programs.
pub fn configure(engine: &mut Engine) -> Result<()> {
    configure_candidate(engine, (*engine.world).clone())
}

pub(crate) fn configure_candidate(engine: &mut Engine, mut candidate: World) -> Result<()> {
    candidate.clocks = engine.schedule.checkpoints(&candidate);
    candidate.install_motion_providers(&assembly::ROOT_PROVIDERS)?;
    let prepared = SceneConfiguration::for_engine(&candidate, engine)?;
    engine.world = Arc::new(candidate);
    prepared.apply(engine);
    Ok(())
}

pub(crate) fn ensure_world_loader(engine: &mut Engine) {
    if engine.world_loader.is_none() {
        engine.set_world_loader(Arc::new(ExperimentWorldLoader));
    }
}

/// Validate and configure the candidate before replacing any live scene state.
pub fn replace(engine: &mut Engine, world: World) -> Result<()> {
    ensure_world_loader(engine);
    engine.replace_world(world)
}

pub fn replace_target(engine: &mut Engine, target: &str) -> Result<()> {
    ensure_world_loader(engine);
    engine.replace_target(target)
}

pub fn open(mut world: World) -> Result<Engine> {
    SceneConfiguration::restore(&mut world)?;
    let mut engine = Engine::start_workers(world, Arc::new(Forward::default()))?;
    engine.set_world_loader(Arc::new(ExperimentWorldLoader));
    let prepared = SceneConfiguration::for_engine(&engine.world, &engine)?;
    prepared.apply(&mut engine);
    Ok(engine)
}
