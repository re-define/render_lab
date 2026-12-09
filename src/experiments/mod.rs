mod assembly;
pub mod cartoon;
pub mod citadel;
pub(crate) mod commands;
pub mod composition;
pub mod effects;
pub mod highlands;
pub mod inspect;
mod landmarks;
pub mod mistwood;
pub mod motion_gym;
pub mod shared_assets;
pub mod solstice;
mod worker_rig;
use assembly::SceneConfiguration;
pub mod motion;
pub mod restir;
pub mod vegetation;
pub mod windward;
#[cfg(test)]
#[path = "windward/streaming_acceptance.rs"]
mod windward_acceptance;
use crate::{
    engine::{ConfiguredWorld, Engine, Schedule, TransitionContext, WorldLoader},
    rdg::Resource,
    render::{Camera, Forward, FrameGraph, MaterialPrograms, Snapshot, SnapshotComponent},
    scene::World,
};
use anyhow::Result;
use std::sync::Arc;

pub type SceneBuilder = fn() -> Result<World>;

pub const PRESETS: &[(&str, SceneBuilder)] = &[
    ("citadel", citadel::scene),
    ("highlands", highlands::scene),
    ("windward-reach", windward::scene),
    ("mistwood", mistwood::scene),
    ("solstice", solstice::scene),
    ("motion-gym", motion_gym::scene),
];

pub fn load_target(target: &str) -> Result<World> {
    let target = target.trim();
    anyhow::ensure!(!target.is_empty(), "missing map name or scene file path");
    if target == "demo" {
        return Ok(World::demo());
    }
    if let Some((_, build)) = PRESETS.iter().find(|(key, _)| *key == target) {
        return build();
    }
    let path = std::path::Path::new(target);
    anyhow::ensure!(
        path.exists(),
        "unknown preset or missing scene file {target:?}"
    );
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        World::load(path)
    } else {
        let mut world = World::default();
        crate::import::import(&mut world, path)?;
        Ok(world)
    }
}

struct ExperimentWorldLoader;

impl WorldLoader for ExperimentWorldLoader {
    fn list_targets(&self) -> Vec<&'static str> {
        PRESETS
            .iter()
            .map(|(name, _)| *name)
            .chain(["demo"])
            .collect()
    }

    fn load_target(&self, target: &str) -> Result<World> {
        load_target(target)
    }

    fn restore(&self, world: &mut World) -> Result<()> {
        SceneConfiguration::restore(world)
    }

    fn configure(&self, world: &World, ctx: &TransitionContext) -> Result<ConfiguredWorld> {
        SceneConfiguration::for_context(world, ctx)
    }
}

/// Build a console equipped with experiment-specific debug commands.
pub fn console() -> crate::console::Console {
    crate::console::Console::with_extension(Arc::new(commands::ExperimentCommands))
}

/// Overlays for the packed color buffer at display resolution after temporal resolve and tone mapping.
pub(super) struct VisibilityOverlay {
    pub component: SnapshotComponent,
    pub draw: fn(&mut FrameGraph, &Snapshot, Resource, Resource) -> Result<()>,
}
const VISIBILITY_OVERLAYS: &[VisibilityOverlay] = &[motion::silver::OVERLAY, motion_gym::OVERLAY];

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
/// Core feature snapshot components (`clusters`, `cartoon`, `effects`, `vegetation`) are already
/// registered by [`crate::render::features::RenderFeatureRegistry::builtin`].
pub fn snapshot_registry() -> crate::render::SnapshotRegistry {
    static REGISTRY: std::sync::LazyLock<crate::render::SnapshotRegistry> =
        std::sync::LazyLock::new(|| {
            crate::render::SnapshotRegistry::with_extensions(
                VISIBILITY_OVERLAYS
                    .iter()
                    .map(|overlay| overlay.component)
                    .chain(std::iter::once(SnapshotComponent::setting(
                        citadel::day_night::SETTING,
                    ))),
            )
            .expect("unique experiment snapshot keys")
        });
    REGISTRY.clone()
}

/// Saved experiment settings restore all scene-bound systems and render programs.
pub fn configure(engine: &mut Engine) -> Result<()> {
    if engine.world_loader.is_none() {
        engine.set_world_loader(Arc::new(ExperimentWorldLoader));
    }
    engine.reconfigure_world((*engine.world).clone())
}

/// Validate and configure the candidate before replacing any live scene state.
pub fn replace(engine: &mut Engine, world: World) -> Result<()> {
    if engine.world_loader.is_none() {
        engine.set_world_loader(Arc::new(ExperimentWorldLoader));
    }
    engine.replace_world(world)
}

pub fn open(mut world: World) -> Result<Engine> {
    SceneConfiguration::restore(&mut world)?;
    let mut engine = Engine::start_workers(world, Arc::new(Forward::default()))?;
    engine.set_world_loader(Arc::new(ExperimentWorldLoader));
    let prepared = SceneConfiguration::for_engine(&engine.world, &engine)?;
    prepared.apply(&mut engine);
    Ok(engine)
}
