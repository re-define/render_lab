//! Bound and dynamic `CollisionWorld` snapshot publishers for fixed-clock domains.
use super::{COLLIDER, CollisionBinding, publish_snapshot};
use crate::{
    scene::{Id, World},
    sim::{
        BoundSystems, FixedDomain, Schedule, SimulationData, SimulationSystem, SystemAccess,
        SystemContext, SystemOrder, TransformBindings, TransformTargets,
    },
};
use anyhow::Result;
use std::sync::{Arc, Mutex};

/// Configuration for registering a per-clock `CollisionWorld` publisher.
#[derive(Clone, Copy)]
pub struct CollisionPublisherSpec {
    pub domain: FixedDomain,
    pub resource_key: &'static str,
    pub actor_component: &'static str,
    pub after: &'static [&'static str],
    pub reads: &'static [SimulationData],
    pub writes: &'static [SimulationData],
}

struct BoundPublisher {
    indexes: Arc<super::SharedIndexes>,
    binding: Arc<CollisionBinding>,
    spec: CollisionPublisherSpec,
}

impl SimulationSystem for BoundPublisher {
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder {
            key: Some(self.spec.resource_key),
            after: self.spec.after,
        }
    }

    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Shared character collision BVH",
            reads: self.spec.reads,
            writes: self.spec.writes,
        }
    }

    fn bound_transforms(&self) -> Option<TransformTargets> {
        Some(TransformTargets {
            reads: self.binding.nodes.iter().map(|n| n.0).collect(),
            writes: Vec::new(),
        })
    }

    fn run(&self, cx: &mut SystemContext<'_>, _: f32) -> Result<()> {
        publish_snapshot(&self.binding, &self.indexes, self.spec.resource_key, cx)
    }
}

/// Register a bound `CollisionWorld` publisher on `spec.domain` for `spec.actor_component`.
pub fn register_bound(
    w: &World,
    schedule: &mut Schedule,
    spec: CollisionPublisherSpec,
) -> Result<()> {
    crate::physics::register_scene_hooks();
    let mut systems = BoundSystems::<Arc<CollisionBinding>>::default();
    let indexes = schedule.shared_service::<super::SharedIndexes>();
    systems.register(move |b| BoundPublisher {
        indexes: indexes.clone(),
        binding: b.clone(),
        spec,
    });
    let actor_component = spec.actor_component;
    let previous = Mutex::new(None);
    systems.install(schedule, spec.domain, w, COLLIDER, move |w| {
        let mut last = previous.lock().expect("character collision binding cache");
        let binding = Arc::new(CollisionBinding::new(w, actor_component, last.as_deref())?);
        *last = Some(binding.clone());
        let mut owners: Vec<_> = binding.parents.keys().copied().collect();
        owners.sort_unstable();
        let shape_version = [
            w.binding_version(COLLIDER),
            w.binding_version(crate::physics::CAPSULE),
            w.binding_version(crate::physics::HEIGHTFIELD),
        ];
        Ok((
            binding,
            Box::new(move |world| {
                Ok(world.entities.component_owners(actor_component) == owners
                    && [
                        world.binding_version(COLLIDER),
                        world.binding_version(crate::physics::CAPSULE),
                        world.binding_version(crate::physics::HEIGHTFIELD),
                    ] == shape_version)
            }),
        ))
    })
}

struct CachedDynamic {
    hierarchy_source: Arc<()>,
    hierarchy_revision: u64,
    collider_version: [u64; 3],
    actor_owners: Vec<Id>,
    binding: Arc<CollisionBinding>,
}

struct DynamicPublisher {
    indexes: Arc<super::SharedIndexes>,
    spec: CollisionPublisherSpec,
    cache: Mutex<Option<CachedDynamic>>,
}

impl DynamicPublisher {
    fn resolve_binding(&self, w: &World) -> Result<Arc<CollisionBinding>> {
        let rev = w.entities.hierarchy_revision();
        let src = w.entities.hierarchy_source();
        let col_ver = [
            w.binding_version(COLLIDER),
            w.binding_version(crate::physics::CAPSULE),
            w.binding_version(crate::physics::HEIGHTFIELD),
        ];
        let actors = w.entities.component_owners(self.spec.actor_component);
        let mut guard = self.cache.lock().expect("dynamic collision binding cache");
        if let Some(cached) = guard.as_ref()
            && cached.hierarchy_revision == rev
            && Arc::ptr_eq(&cached.hierarchy_source, src)
            && cached.collider_version == col_ver
            && cached.actor_owners == actors
        {
            return Ok(cached.binding.clone());
        }
        let binding = Arc::new(CollisionBinding::new(
            w,
            self.spec.actor_component,
            guard.as_ref().map(|c| c.binding.as_ref()),
        )?);
        *guard = Some(CachedDynamic {
            hierarchy_source: src.clone(),
            hierarchy_revision: rev,
            collider_version: col_ver,
            actor_owners: actors.to_vec(),
            binding: binding.clone(),
        });
        Ok(binding)
    }
}

impl SimulationSystem for DynamicPublisher {
    fn order(&self) -> SystemOrder<'_> {
        SystemOrder {
            key: Some(self.spec.resource_key),
            after: self.spec.after,
        }
    }

    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Linear body collision BVH",
            reads: self.spec.reads,
            writes: self.spec.writes,
        }
    }

    fn transform_targets(&self, bindings: &TransformBindings<'_>) -> Result<TransformTargets> {
        let _ = bindings.component_owners(COLLIDER)?;
        let _ = bindings.component_owners(crate::physics::CAPSULE)?;
        let _ = bindings.component_owners(crate::physics::HEIGHTFIELD)?;
        let _ = bindings.component_owners(self.spec.actor_component)?;
        let binding = self.resolve_binding(bindings.world_with_hierarchy()?)?;
        Ok(TransformTargets {
            reads: binding.nodes.iter().map(|n| n.0).collect(),
            writes: Vec::new(),
        })
    }

    fn run(&self, cx: &mut SystemContext<'_>, _: f32) -> Result<()> {
        let guard = self.cache.lock().expect("dynamic collision binding cache");
        let Some(cached) = guard.as_ref() else {
            return Ok(());
        };
        let binding = cached.binding.clone();
        drop(guard);
        publish_snapshot(&binding, &self.indexes, self.spec.resource_key, cx)
    }
}

/// Register a dynamically-bound `CollisionWorld` publisher (no `&World` needed at install time).
pub fn register_dynamic(schedule: &mut Schedule, spec: CollisionPublisherSpec) -> Result<()> {
    crate::physics::register_scene_hooks();
    let indexes = schedule.shared_service::<super::SharedIndexes>();
    schedule.add_fixed_system(
        spec.domain,
        Arc::new(DynamicPublisher {
            indexes,
            spec,
            cache: Mutex::new(None),
        }),
    )
}
