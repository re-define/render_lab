mod assembly;
pub mod cartoon;
pub mod citadel;
pub mod city;
pub(crate) mod commands;
pub mod composition;
pub mod effects;
pub mod gaussian;
pub mod hair;
pub mod highlands;
pub mod melbourne;
pub mod mistwood;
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
        SceneConfiguration::for_context(world, ctx)
    }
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

/// Extraction supplied by the experiment host, including offline views built outside an engine.
pub fn snapshot_registry() -> crate::render::SnapshotRegistry {
    static REGISTRY: std::sync::LazyLock<crate::render::SnapshotRegistry> =
        std::sync::LazyLock::new(|| {
            crate::render::SnapshotRegistry::with_extensions(
                [
                    cartoon::SNAPSHOT,
                    SnapshotComponent::setting(effects::SETTING),
                    SnapshotComponent::setting(composition::SETTING),
                    SnapshotComponent::setting(vegetation::SETTING),
                    SnapshotComponent::setting(restir::REGISTRATION.key),
                    hair::SNAPSHOT,
                ]
                .into_iter()
                .chain(VISIBILITY_OVERLAYS.iter().map(|overlay| overlay.component)),
            )
            .expect("unique experiment snapshot keys")
        });
    REGISTRY.clone()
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
