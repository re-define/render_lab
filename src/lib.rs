//! Render Lab: layered Vulkan 1.4 rendering, ECS simulation, and streaming engine.
//!
//! ## Architecture Layers
//! - **L0 Foundations**: [`config`], [`sim`]
//! - **L1 Data & Graph**: [`assets`], [`scene`], [`rdg`], [`rhi`]
//! - **L2 Domain Subsystems**: [`physics`], [`animation`], [`movement`], [`audio`], [`render`]
//! - **L3 Runtime Host**: [`engine`], [`console`], [`import`], [`recording`]
//! - **L4 Content & Experiments**: [`presets`], [`experiments`]
//!
//! External hosts should start from [`prelude`] rather than reaching into low-level `rdg`/`rhi`
//! internals unless authoring custom passes or backends.

pub mod animation;
pub mod assets;
pub mod audio;
pub mod config;
pub mod console;
#[cfg(test)]
pub(crate) mod cpu_probe;
pub mod engine;
pub mod experiments;
pub mod import;
pub mod movement;
pub mod physics;
pub mod presets;
pub mod rdg;
pub mod recording;
pub mod render;
pub mod rhi;
pub mod scene;
pub mod sim;
pub(crate) mod streaming;

/// Recommended host-facing SDK re-exports.
pub mod prelude {
    pub use crate::{
        audio::{Audio, AudioClip, AudioEmitter, AudioEvent, AudioListener, MixBus},
        config::simulation::SimulationConfig,
        console::{CommandExtension, CommandOutcome, Console, ConsoleUiState},
        engine::{
            ConfiguredWorld, Engine, OffscreenView, Schedule, System, SystemContext, TickRate,
            TransitionContext, TransitionDestination, TransitionOutcome, WorldLoader,
        },
        import::{AssetImporter, GltfImporter, ImportedScene},
        render::{Camera, FrameGraph, MaterialPrograms, Snapshot, Technique, ViewId},
        rhi::{Frame, FrameProfile, NullRhiBackend, PostProcessState, RhiBackend, WindowHandle},
        scene::{Entity, Id, Instance, Light, Material, Mesh, World},
    };
}
