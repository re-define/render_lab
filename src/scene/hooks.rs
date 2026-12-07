//! Dependency-inversion traits and hook registries allowing downstream subsystems
//! (`physics`, `movement`, `animation`, `render`) to attach validation, rebasing,
//! motion-policy transitions, and asset loaders to [`World`] without upward dependencies in `scene`.
//!
//! Core built-in subsystems register once via `register_default_*` so every `World` (including
//! freshly deserialized `World::load` worlds and immutable `&World` configs) runs them cleanly
//! while preserving `World::rebase_regions`'s zero-clone in-place fast path.
use super::{Entity, Id, MotionPolicy, World};
use anyhow::Result;
use glam::Vec3;
use std::{
    any::Any,
    sync::{Arc, LazyLock, RwLock},
};

/// Spatial simulation resource stored in [`World::simulation_resources`] that transforms
/// itself cleanly when the floating-origin region frame rebases by `shift`.
pub trait SpatialResource: Send + Sync + 'static {
    fn rebased(&self, shift: Vec3) -> Self;
}

/// Type-erased rebaser registered automatically alongside a [`SpatialResource`].
pub type ResourceRebaser = fn(&(dyn Any + Send + Sync), Vec3) -> Arc<dyn Any + Send + Sync>;

/// Subsystem validation hook invoked by [`World::validate`].
pub type WorldValidator = fn(&World) -> Result<()>;

/// Subsystem hook invoked when [`World::set_motion_policy`] changes an entity's motion policy.
pub type MotionPolicyHook = fn(&mut World, Id, MotionPolicy, MotionPolicy) -> Result<()>;

/// Per-root regional floating-origin rebase hook.
pub type RegionRebaseHook = fn(&mut World, Id, Vec3) -> Result<()>;

/// World-level floating-origin rebase hook (e.g. animation clip/ragdoll tracks).
pub type WorldRebaseHook = fn(&mut World, Vec3) -> Result<()>;

/// Per-entity regional placement rebase hook returning whether any component was modified.
pub type PlacementRebaseHook = fn(&mut World, Id, Vec3) -> Result<bool>;

/// Per-entity prefab reference remapping hook.
pub type PrefabReferenceHook = fn(&mut Entity, &dyn Fn(Id) -> Id) -> Result<()>;

static DEFAULT_VALIDATORS: LazyLock<RwLock<Vec<WorldValidator>>> = LazyLock::new(Default::default);
static DEFAULT_MOTION_POLICY_HOOKS: LazyLock<RwLock<Vec<MotionPolicyHook>>> =
    LazyLock::new(Default::default);
static DEFAULT_REGION_REBASE_HOOKS: LazyLock<RwLock<Vec<RegionRebaseHook>>> =
    LazyLock::new(Default::default);
static DEFAULT_WORLD_REBASE_HOOKS: LazyLock<RwLock<Vec<WorldRebaseHook>>> =
    LazyLock::new(Default::default);
static DEFAULT_PLACEMENT_REBASE_HOOKS: LazyLock<RwLock<Vec<PlacementRebaseHook>>> =
    LazyLock::new(Default::default);
static DEFAULT_PREFAB_REFERENCE_HOOKS: LazyLock<RwLock<Vec<PrefabReferenceHook>>> =
    LazyLock::new(Default::default);

pub fn register_default_validator(hook: WorldValidator) {
    let mut hooks = DEFAULT_VALIDATORS.write().unwrap();
    if !hooks.iter().any(|h| std::ptr::fn_addr_eq(*h, hook)) {
        hooks.push(hook);
    }
}

pub fn register_default_motion_policy_hook(hook: MotionPolicyHook) {
    let mut hooks = DEFAULT_MOTION_POLICY_HOOKS.write().unwrap();
    if !hooks.iter().any(|h| std::ptr::fn_addr_eq(*h, hook)) {
        hooks.push(hook);
    }
}

pub fn register_default_region_rebase(hook: RegionRebaseHook) {
    let mut hooks = DEFAULT_REGION_REBASE_HOOKS.write().unwrap();
    if !hooks.iter().any(|h| std::ptr::fn_addr_eq(*h, hook)) {
        hooks.push(hook);
    }
}

pub fn register_default_world_rebase(hook: WorldRebaseHook) {
    let mut hooks = DEFAULT_WORLD_REBASE_HOOKS.write().unwrap();
    if !hooks.iter().any(|h| std::ptr::fn_addr_eq(*h, hook)) {
        hooks.push(hook);
    }
}

pub fn register_default_placement_rebase(hook: PlacementRebaseHook) {
    let mut hooks = DEFAULT_PLACEMENT_REBASE_HOOKS.write().unwrap();
    if !hooks.iter().any(|h| std::ptr::fn_addr_eq(*h, hook)) {
        hooks.push(hook);
    }
}

pub fn register_default_prefab_references(hook: PrefabReferenceHook) {
    let mut hooks = DEFAULT_PREFAB_REFERENCE_HOOKS.write().unwrap();
    if !hooks.iter().any(|h| std::ptr::fn_addr_eq(*h, hook)) {
        hooks.push(hook);
    }
}

/// Decoupled root-motion handoff adapter registered by `movement` and consumed by `animation`
/// ragdoll entry/recovery so `movement` never depends on `animation`.
#[derive(Clone, Copy)]
pub struct RootMotionAdapter {
    pub read_velocity: fn(&World, Id) -> Result<Option<Vec3>>,
    pub handoff: fn(&mut World, Id, glam::Mat4, Vec3) -> Result<()>,
}

static ROOT_MOTION_ADAPTER: RwLock<Option<RootMotionAdapter>> = RwLock::new(None);

pub fn register_root_motion_adapter(adapter: RootMotionAdapter) {
    *ROOT_MOTION_ADAPTER.write().unwrap() = Some(adapter);
}

pub fn root_motion_adapter() -> Option<RootMotionAdapter> {
    *ROOT_MOTION_ADAPTER.read().unwrap()
}

pub(super) fn run_default_validators(world: &World) -> Result<()> {
    let hooks = DEFAULT_VALIDATORS.read().unwrap().clone();
    for hook in hooks {
        hook(world)?;
    }
    Ok(())
}

pub(super) fn run_default_motion_policy_hooks(
    world: &mut World,
    id: Id,
    previous: MotionPolicy,
    policy: MotionPolicy,
) -> Result<()> {
    let hooks = DEFAULT_MOTION_POLICY_HOOKS.read().unwrap().clone();
    for hook in hooks {
        hook(world, id, previous, policy)?;
    }
    Ok(())
}

pub(super) fn has_default_rebase_hooks() -> bool {
    !DEFAULT_REGION_REBASE_HOOKS.read().unwrap().is_empty()
        || !DEFAULT_WORLD_REBASE_HOOKS.read().unwrap().is_empty()
}

pub(super) fn run_default_region_rebase(world: &mut World, id: Id, shift: Vec3) -> Result<()> {
    let hooks = DEFAULT_REGION_REBASE_HOOKS.read().unwrap().clone();
    for hook in hooks {
        hook(world, id, shift)?;
    }
    Ok(())
}

pub(super) fn run_default_world_rebase(world: &mut World, shift: Vec3) -> Result<()> {
    let hooks = DEFAULT_WORLD_REBASE_HOOKS.read().unwrap().clone();
    for hook in hooks {
        hook(world, shift)?;
    }
    Ok(())
}

pub(super) fn run_default_placement_rebase(world: &mut World, id: Id, shift: Vec3) -> Result<bool> {
    let hooks = DEFAULT_PLACEMENT_REBASE_HOOKS.read().unwrap().clone();
    let mut changed = false;
    for hook in hooks {
        changed |= hook(world, id, shift)?;
    }
    Ok(changed)
}

pub(crate) fn run_default_prefab_references(
    entity: &mut Entity,
    map: &dyn Fn(Id) -> Id,
) -> Result<()> {
    let hooks = DEFAULT_PREFAB_REFERENCE_HOOKS.read().unwrap().clone();
    for hook in hooks {
        hook(entity, map)?;
    }
    Ok(())
}
