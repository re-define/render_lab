use super::{
    SimulationData, SystemAccess,
    transforms::BoundTargets,
    undo::{Change, TypedBatch},
};
use crate::scene::{Id, LocalPose, PoseLayout, World};
use anyhow::{Context, Result, ensure};
use glam::Mat4;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::{any::TypeId, borrow::Cow, sync::Arc};

#[derive(Clone, Copy)]
enum LocalScopeMode {
    Denied,
    All,
    Scoped,
}

/// A system can only inspect its declared inputs and enqueue writes to its declared outputs.
pub struct SystemContext<'w> {
    world: &'w World,
    access: SystemAccess<'w>,
    targets: Option<&'w BoundTargets>,
    read_local_mode: LocalScopeMode,
    write_local_mode: LocalScopeMode,
    changes: Vec<Change>,
}

impl<'w> SystemContext<'w> {
    pub(super) fn new(
        world: &'w World,
        access: SystemAccess<'w>,
        targets: Option<&'w BoundTargets>,
    ) -> Self {
        let mode = |declared: &[SimulationData]| {
            if declared.contains(&SimulationData::World)
                || declared.contains(&SimulationData::LocalTransform)
            {
                LocalScopeMode::All
            } else if declared.contains(&SimulationData::LocalTransformsById) {
                LocalScopeMode::Scoped
            } else {
                LocalScopeMode::Denied
            }
        };
        Self {
            world,
            access,
            targets,
            read_local_mode: mode(access.reads),
            write_local_mode: mode(access.writes),
            changes: Vec::new(),
        }
    }
    /// End of this system tick on the world simulation timeline, including in nested jobs.
    pub fn time_seconds(&self) -> f64 {
        self.world.time_seconds()
    }

    pub(super) fn finish(self) -> Vec<Change> {
        self.changes
    }

    fn push_coalesced(&mut self, incoming: Change) {
        match incoming {
            Change::Pose(pose) => {
                for existing in self.changes.iter_mut().rev().take(8) {
                    match existing {
                        Change::Pose(prev) => {
                            prev.append(pose);
                            return;
                        }
                        Change::TypedBatch(_)
                        | Change::RawComponent(..)
                        | Change::Resource(..)
                        | Change::Mesh(..) => {
                            continue;
                        }
                        Change::PublishedPose(..) | Change::Whole(_) => break,
                    }
                }
                self.changes.push(Change::Pose(pose));
            }
            Change::TypedBatch(mut batch) => {
                let key = batch.key();
                let tid = batch.batch_type_id();
                for existing in self.changes.iter_mut().rev().take(8) {
                    match existing {
                        Change::TypedBatch(prev)
                            if prev.key() == key && prev.batch_type_id() == tid =>
                        {
                            match prev.merge_from(batch) {
                                Ok(()) => return,
                                Err(unmerged) => {
                                    batch = unmerged;
                                    break;
                                }
                            }
                        }
                        Change::RawComponent(_, k, _) if *k == key => break,
                        Change::TypedBatch(prev) if prev.key() == key => break,
                        Change::Whole(_) => break,
                        _ => continue,
                    }
                }
                self.changes.push(Change::TypedBatch(batch));
            }
            other => self.changes.push(other),
        }
    }

    /// Evaluate independently against the same immutable substep snapshot. An error
    /// discards the whole group. Successful edit lists retain input order on commit.
    pub fn for_each_parallel<T: Sync>(
        &mut self,
        items: &[T],
        f: impl Fn(&T, &mut SystemContext<'w>) -> Result<()> + Sync,
    ) -> Result<()> {
        self.for_each_parallel_init(items, || (), |(), item, cx| f(item, cx))
    }

    /// Evaluate read-only items against the same snapshot in input order. Each worker
    /// borrows the access declaration without sharing any pending write buffers.
    pub fn filter_map_parallel<T: Sync, U: Send>(
        &self,
        items: &[T],
        f: impl Fn(&T, &SystemContext<'w>) -> Result<Option<U>> + Send + Sync,
    ) -> Result<Vec<U>> {
        use rayon::prelude::*;
        let (world, access, targets) = (self.world, self.access, self.targets);
        items
            .par_iter()
            .map_init(
                || Self::new(world, access, targets),
                |reader, item| f(item, reader),
            )
            .filter_map(Result::transpose)
            .collect()
    }

    /// Each Rayon job reuses private scratch across its items. Only staged world edits
    /// survive a job; errors discard them with the same semantics as for_each_parallel.
    pub fn for_each_parallel_init<T: Sync, S>(
        &mut self,
        items: &[T],
        init: impl Fn() -> S + Sync + Send,
        f: impl Fn(&mut S, &T, &mut SystemContext<'w>) -> Result<()> + Sync,
    ) -> Result<()> {
        use rayon::prelude::*;
        if items.len() <= 1 {
            let mut single = SystemContext::new(self.world, self.access, self.targets);
            if let Some(one) = items.first() {
                f(&mut init(), one, &mut single)?;
            }
            for change in single.finish() {
                self.push_coalesced(change);
            }
            return Ok(());
        }
        let (world, access, targets) = (self.world, self.access, self.targets);
        let grain = items
            .len()
            .div_ceil(2 * rayon::current_num_threads())
            .clamp(1, 32);
        let batches = items
            .par_chunks(grain)
            .map_init(init, |scratch, chunk| {
                let mut child = SystemContext::new(world, access, targets);
                for item in chunk {
                    f(scratch, item, &mut child)?;
                }
                Ok(child.finish())
            })
            .collect::<Result<Vec<_>>>()?;
        for batch in batches {
            for change in batch {
                self.push_coalesced(change);
            }
        }
        Ok(())
    }

    #[inline]
    fn local_scope(&self, writing: bool) -> Result<Option<&'w BoundTargets>> {
        let mode = if writing {
            self.write_local_mode
        } else {
            self.read_local_mode
        };
        match mode {
            LocalScopeMode::All => Ok(None),
            LocalScopeMode::Scoped => Ok(Some(
                self.targets.context("missing local transform binding")?,
            )),
            LocalScopeMode::Denied => {
                self.access
                    .require(SimulationData::LocalTransformsById, writing)?;
                unreachable!()
            }
        }
    }

    pub fn region_contact_ready(&self, actor: Id) -> bool {
        self.world.region_contact_ready(actor)
    }
    pub fn component_owners(&self, key: &'static str) -> Result<&'w [Id]> {
        self.access.require(SimulationData::Component(key), false)?;
        Ok(self.world.entities.component_owners(key))
    }
    /// Monotonic revision of authored state for an explicitly declared component.
    pub(crate) fn component_binding_version(&self, key: &'static str) -> Result<u64> {
        self.access.require(SimulationData::Component(key), false)?;
        Ok(self.world.binding_version(key))
    }
    pub fn first_raw_component(&self, key: &'static str) -> Result<Option<(Id, &'w Value)>> {
        self.access.require(SimulationData::Component(key), false)?;
        Ok(self.world.first_raw_component(key))
    }
    pub fn component<T: Clone + DeserializeOwned + 'static>(
        &self,
        id: Id,
        key: &'static str,
    ) -> Result<Option<Cow<'w, T>>> {
        self.access.require(SimulationData::Component(key), false)?;
        self.world.typed_component(id, key)
    }
    /// Read motion policy within the system's declared component access.
    pub fn motion_policy(
        &self,
        id: Id,
        fallback: crate::scene::MotionPolicy,
    ) -> Result<crate::scene::MotionPolicy> {
        self.access.require(
            SimulationData::Component(crate::scene::MOTION_POLICY),
            false,
        )?;
        self.world.motion_policy(id, fallback)
    }
    pub(crate) fn clip_tracks(&self, id: Id) -> Result<&'w [crate::scene::Track]> {
        self.access.require(SimulationData::ClipTracks, false)?;
        self.world
            .entities
            .get(&id)
            .and_then(|e| e.animation.as_ref())
            .map(|clip| clip.as_slice())
            .with_context(|| format!("missing animation clip {id}"))
    }
    pub(crate) fn parent(&self, id: Id) -> Result<Option<Id>> {
        self.access.require(SimulationData::Hierarchy, false)?;
        Ok(self
            .world
            .entities
            .get(&id)
            .context("missing transform entity")?
            .parent)
    }
    pub(crate) fn root_driven(&self, id: Id) -> Result<bool> {
        for writer in self.world.motion_writers {
            for key in writer.inputs() {
                self.access.require(SimulationData::Component(key), false)?;
            }
        }
        Ok(self.world.root_provider(id).is_some())
    }
    #[inline]
    pub fn local(&self, id: Id) -> Result<Option<Mat4>> {
        if let Some(scope) = self.local_scope(false)? {
            ensure!(
                scope.contains(id, false),
                "{}: undeclared read of LocalTransform entity {id}",
                self.access.name
            );
        }
        Ok(self.world.entities.get(&id).map(|e| e.local))
    }
    pub fn set_pose(&mut self, transforms: impl IntoIterator<Item = (Id, Mat4)>) -> Result<()> {
        let scope = self.local_scope(true)?;
        let pose = LocalPose::prepare_checked(self.world, transforms, |id| {
            if let Some(scope) = scope {
                ensure!(
                    scope.contains(id, true),
                    "{}: undeclared write of LocalTransform entity {id}",
                    self.access.name
                );
            }
            Ok(())
        })?;
        self.push_coalesced(Change::Pose(pose));
        Ok(())
    }
    /// Publish one complete layout of local joint transforms. Readers that missed
    /// substeps can consume the union of dirty joints and the latest pose version.
    pub fn publish_pose(&mut self, owner: Id, layout: PoseLayout, locals: Vec<Mat4>) -> Result<()> {
        ensure!(
            self.world.entities.contains_key(&owner),
            "missing pose owner {owner}"
        );
        let joints = layout.joints();
        ensure!(
            locals.len() == joints.len(),
            "pose does not match its joint layout"
        );
        let scope = self.local_scope(true)?;
        for (&id, local) in joints.iter().zip(&locals) {
            ensure!(
                scope.is_none_or(|targets| targets.contains(id, true)),
                "{}: undeclared write of LocalTransform entity {id}",
                self.access.name
            );
            ensure!(
                local.is_finite() && self.world.entities.contains_key(&id),
                "invalid pose joint {id}"
            );
        }
        self.changes
            .push(Change::PublishedPose(owner, layout, locals));
        Ok(())
    }
    pub fn mesh(&self, id: Id) -> Result<Option<&'w crate::scene::Mesh>> {
        self.access.require(SimulationData::Mesh, false)?;
        Ok(self
            .world
            .entities
            .get(&id)
            .and_then(|row| row.mesh.as_deref()))
    }
    /// Replace existing geometry. Structural edits and asset creation require whole-world access.
    pub fn set_mesh(&mut self, id: Id, mesh: Arc<crate::scene::Mesh>) -> Result<()> {
        self.access.require(SimulationData::Mesh, true)?;
        ensure!(
            self.world
                .entities
                .get(&id)
                .is_some_and(|row| row.mesh.is_some()),
            "missing mesh entity {id}"
        );
        mesh.validate_streams(id)?;
        self.changes.push(Change::Mesh(id, mesh));
        Ok(())
    }
    pub fn set_component(&mut self, id: Id, key: &'static str, value: Value) -> Result<()> {
        self.check_component_target(id, key)?;
        self.changes.push(Change::RawComponent(id, key, value));
        Ok(())
    }
    pub fn set_typed_component<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        id: Id,
        key: &'static str,
        value: T,
    ) -> Result<()> {
        self.stage_typed(id, key, value, true)
    }
    /// Write dynamic state from a bound system whose rig, fixtures and owner stay unchanged.
    pub(crate) fn set_bound_state<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        id: Id,
        key: &'static str,
        value: T,
    ) -> Result<()> {
        self.stage_typed(id, key, value, false)
    }

    /// Stage a full batch of dynamic state writes for a single component key in one check.
    pub(crate) fn set_bound_state_batch<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        key: &'static str,
        entries: Vec<(Id, T)>,
    ) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        self.access.require(SimulationData::Component(key), true)?;
        let mut batch = Vec::with_capacity(entries.len());
        for (id, value) in entries {
            ensure!(
                self.world.entities.contains_key(&id),
                "missing component entity {id}"
            );
            batch.push((id, value, false));
        }
        self.push_coalesced(Change::TypedBatch(Box::new(TypedBatch {
            key,
            entries: batch,
        })));
        Ok(())
    }
    fn stage_typed<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        id: Id,
        key: &'static str,
        value: T,
        changes_binding: bool,
    ) -> Result<()> {
        self.check_component_target(id, key)?;
        let tid = TypeId::of::<T>();
        for existing in self.changes.iter_mut().rev().take(8) {
            match existing {
                Change::TypedBatch(prev) if prev.key() == key && prev.batch_type_id() == tid => {
                    let typed = prev.as_any_mut().downcast_mut::<TypedBatch<T>>().unwrap();
                    typed.entries.push((id, value, changes_binding));
                    return Ok(());
                }
                Change::RawComponent(_, k, _) if *k == key => break,
                Change::TypedBatch(prev) if prev.key() == key => break,
                Change::Whole(_) => break,
                _ => continue,
            }
        }
        self.changes.push(Change::TypedBatch(Box::new(TypedBatch {
            key,
            entries: vec![(id, value, changes_binding)],
        })));
        Ok(())
    }
    fn check_component_target(&self, id: Id, key: &'static str) -> Result<()> {
        self.access.require(SimulationData::Component(key), true)?;
        self.world
            .entities
            .get(&id)
            .context("missing component entity")?;
        Ok(())
    }
    pub fn resource<T: Send + Sync + 'static>(&self, key: &'static str) -> Result<Option<&'w T>> {
        self.access.require(SimulationData::Resource(key), false)?;
        self.world
            .simulation_resources
            .get(key)
            .map(|v| {
                v.downcast_ref()
                    .context("simulation resource type mismatch")
            })
            .transpose()
    }
    pub fn set_resource<T: Send + Sync + 'static>(
        &mut self,
        key: &'static str,
        value: T,
    ) -> Result<()> {
        self.set_resource_inner(key, value, None)
    }

    /// Publish a [`crate::scene::SpatialResource`] whose floating-origin rebaser is automatically
    /// attached to [`World::resource_rebasers`] on commit.
    pub fn set_spatial_resource<T: crate::scene::SpatialResource>(
        &mut self,
        key: &'static str,
        value: T,
    ) -> Result<()> {
        self.set_resource_inner(
            key,
            value,
            Some(|raw, shift| {
                Arc::new(
                    raw.downcast_ref::<T>()
                        .expect("spatial resource type mismatch")
                        .rebased(shift),
                )
            }),
        )
    }

    fn set_resource_inner<T: Send + Sync + 'static>(
        &mut self,
        key: &'static str,
        value: T,
        rebaser: Option<crate::scene::ResourceRebaser>,
    ) -> Result<()> {
        self.access.require(SimulationData::Resource(key), true)?;
        let existing = self
            .changes
            .iter()
            .rev()
            .find_map(|change| match change {
                Change::Resource(k, value, _) if *k == key => Some(value),
                _ => None,
            })
            .or_else(|| self.world.simulation_resources.get(key));
        ensure!(
            existing.is_none_or(|old| old.is::<T>()),
            "{}: type mismatch writing resource {key}",
            self.access.name
        );

        self.changes
            .push(Change::Resource(key, Arc::new(value), rebaser));
        Ok(())
    }
    pub fn world(&self) -> Result<&'w World> {
        self.access.require(SimulationData::World, false)?;
        Ok(self.world)
    }
}

#[cfg(test)]
mod parallel_tests {
    use super::*;
    #[test]
    fn staged_items_commit_in_input_order_and_failed_group_has_no_writes() -> Result<()> {
        let mut w = World::demo();
        let id = *w.entities.keys().next().unwrap();
        let make = |w| {
            SystemContext::new(
                w,
                SystemAccess {
                    name: "items",
                    reads: &[],
                    writes: &[SimulationData::Component("test.items")],
                },
                None,
            )
        };
        let mut cx = make(&w);
        let items = [3u32, 2, 4, 1];
        let result = cx.for_each_parallel(&items, |n, child| {
            child.set_component(id, "test.items", (*n).into())?;
            ensure!(*n != 4, "test failure");
            Ok(())
        });
        assert!(result.is_err() && cx.changes.is_empty());
        cx.for_each_parallel(&items, |n, child| {
            child.set_component(id, "test.items", (*n).into())
        })?;
        for edit in cx.finish() {
            edit.apply(&mut w, None);
        }
        assert_eq!(w.entities[&id].components["test.items"], 1);
        Ok(())
    }
}
