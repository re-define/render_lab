//! Deferred simulation writes, typed commit batches, and reusable per-substep undo arena.
use super::Edit;
use crate::scene::{Id, LocalPose, PoseLayout, PreviousTyped, World, pool::RestorableTyped};
use glam::Mat4;
use serde::Serialize;
use serde_json::Value;
use std::{
    any::{Any, TypeId},
    sync::Arc,
    time::{Duration, Instant},
};

pub(super) trait StagedBatch: Send + Sync {
    fn key(&self) -> &'static str;
    fn batch_type_id(&self) -> TypeId;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn merge_from(&mut self, other: Box<dyn StagedBatch>) -> Result<(), Box<dyn StagedBatch>>;
    fn apply_timed(
        self: Box<Self>,
        world: &mut World,
        undo: Option<&mut UndoArena>,
        capture: Option<&mut Duration>,
        counts: Option<&mut super::CommitCounts>,
    );
}

trait UndoBatch: Send + Sync {
    fn restore(&mut self, world: &mut World);
    fn clear_entries(&mut self);
    fn value_type_id(&self) -> TypeId;
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync>;
}

pub(super) struct TypedBatch<T> {
    pub(super) key: &'static str,
    pub(super) entries: Vec<(Id, T, bool)>,
}

struct UndoTypedBatch<T> {
    key: &'static str,
    entries: Vec<(Id, PreviousTyped<T>)>,
}

impl<T: Clone + Serialize + Send + Sync + 'static> UndoBatch for UndoTypedBatch<T> {
    fn restore(&mut self, world: &mut World) {
        for (id, prev) in self.entries.drain(..).rev() {
            match prev {
                PreviousTyped::Absent => world.remove_typed_component(id, self.key),
                PreviousTyped::Raw(val) => {
                    world.set_setting_if_present(id, self.key, val);
                }
                PreviousTyped::Typed(value) => {
                    if world.entities.restore_typed_value(self.key, id, value) {
                        world.binding_changed(self.key);
                    }
                }
            }
        }
    }
    fn clear_entries(&mut self) {
        self.entries.clear();
    }
    fn value_type_id(&self) -> TypeId {
        TypeId::of::<T>()
    }
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync> {
        self
    }
}

impl<T: Clone + Serialize + Send + Sync + 'static> StagedBatch for TypedBatch<T> {
    fn key(&self) -> &'static str {
        self.key
    }
    fn batch_type_id(&self) -> TypeId {
        TypeId::of::<T>()
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn merge_from(&mut self, other: Box<dyn StagedBatch>) -> Result<(), Box<dyn StagedBatch>> {
        if other.key() != self.key || other.batch_type_id() != TypeId::of::<T>() {
            return Err(other);
        }
        let mut other = other;
        let other_typed = other.as_any_mut().downcast_mut::<Self>().unwrap();
        self.entries.append(&mut other_typed.entries);
        Ok(())
    }
    fn apply_timed(
        self: Box<Self>,
        world: &mut World,
        undo: Option<&mut UndoArena>,
        capture: Option<&mut Duration>,
        counts: Option<&mut super::CommitCounts>,
    ) {
        let len = self.entries.len();
        let mut counts = counts;
        if let Some(c) = counts.as_deref_mut() {
            c.writes += len;
            c.components += len;
        }
        let Some(undo_out) = undo else {
            let (mut binding_dirty, slow_entries) = world
                .entities
                .apply_typed_existing_in_place(self.key, self.entries);
            for (id, value, binding) in slow_entries {
                if world.set_typed_if_present(id, self.key, value, false) && binding {
                    binding_dirty = true;
                }
            }
            if binding_dirty {
                world.binding_changed(self.key);
            }
            return;
        };

        let started = capture.as_ref().map(|_| Instant::now());
        let mut batch = undo_out.take_typed_batch::<T>(self.key, len);
        let binding_dirty =
            world
                .entities
                .apply_typed_batch_capturing(self.key, self.entries, &mut batch.entries);
        if binding_dirty {
            world.binding_changed(self.key);
        }
        let recorded = batch.entries.len();
        if recorded > 0 {
            undo_out.push(Undo::TypedBatch(batch));
            if let (Some(total), Some(started)) = (capture, started) {
                *total += started.elapsed();
            }
            if let Some(c) = counts {
                c.undo_records += recorded;
            }
        } else {
            undo_out.recycle_typed_batch(batch);
        }
    }
}

pub(super) enum Change {
    Mesh(Id, Arc<crate::scene::Mesh>),
    Pose(LocalPose),
    PublishedPose(Id, PoseLayout, Vec<Mat4>),
    RawComponent(Id, &'static str, Value),
    TypedBatch(Box<dyn StagedBatch>),
    Resource(
        &'static str,
        Arc<dyn Any + Send + Sync>,
        Option<crate::scene::ResourceRebaser>,
    ),
    Whole(Edit),
}

/// A schedule owns one transaction at a time. Reuse the record, pose and substep-history
/// backing stores across substeps, releasing all component/world references on commit.
#[derive(Default)]
pub(super) struct UndoArena {
    records: Vec<Undo>,
    poses: Vec<(Id, Mat4)>,
    prior_history: Vec<(Id, (&'static str, Mat4))>,
    prior_history_map: Option<Arc<crate::scene::SubstepHistory>>,
    spare_history: Option<Arc<crate::scene::SubstepHistory>>,
    spare_typed: std::collections::HashMap<TypeId, Vec<Box<dyn Any + Send + Sync>>>,
}
impl UndoArena {
    fn take_typed_batch<T: Send + Sync + 'static>(
        &mut self,
        key: &'static str,
        capacity: usize,
    ) -> Box<UndoTypedBatch<T>> {
        if let Some(bucket) = self.spare_typed.get_mut(&TypeId::of::<T>())
            && let Some(raw) = bucket.pop()
        {
            let mut batch = raw.downcast::<UndoTypedBatch<T>>().unwrap();
            batch.key = key;
            batch.entries.clear();
            if batch.entries.capacity() < capacity {
                batch.entries.reserve(capacity - batch.entries.len());
            }
            return batch;
        }
        Box::new(UndoTypedBatch {
            key,
            entries: Vec::with_capacity(capacity),
        })
    }
    fn recycle_typed_batch(&mut self, mut batch: Box<dyn UndoBatch>) {
        batch.clear_entries();
        let bucket = self.spare_typed.entry(batch.value_type_id()).or_default();
        if bucket.len() < 4 {
            bucket.push(batch.into_any());
        }
    }
    pub fn clear(&mut self) {
        let mut records = std::mem::take(&mut self.records);
        for record in records.drain(..) {
            if let Undo::TypedBatch(batch) = record {
                self.recycle_typed_batch(batch);
            }
        }
        self.records = records;
        self.poses.clear();
        self.prior_history.clear();
        if let Some(mut old) = self.prior_history_map.take()
            && let Some(map) = Arc::get_mut(&mut old)
        {
            map.clear();
            self.spare_history = Some(old);
        }
    }
    pub fn take_prior_history(&mut self, world: &mut Arc<World>, clock_name: &'static str) {
        self.prior_history.clear();
        if let Some(mut old) = self.prior_history_map.take()
            && let Some(map) = Arc::get_mut(&mut old)
        {
            map.clear();
            self.spare_history = Some(old);
        }
        if world.substep_history.is_empty() {
            return;
        }
        let mut any_match = false;
        let mut all_match = true;
        for &(c, _) in world.substep_history.values() {
            if c == clock_name {
                any_match = true;
            } else {
                all_match = false;
                if any_match {
                    break;
                }
            }
        }
        if !any_match {
            return;
        }
        if all_match {
            // Fast O(1) swap when every entry belongs to this clock: avoids retaining & copying
            // thousands of entries while reusing the backing hash table capacity next substep.
            let replacement = self
                .spare_history
                .take()
                .unwrap_or_else(|| Arc::new(crate::scene::SubstepHistory::default()));
            let old = std::mem::replace(&mut Arc::make_mut(world).substep_history, replacement);
            self.prior_history_map = Some(old);
            return;
        }
        let removed = &mut self.prior_history;
        Arc::make_mut(&mut Arc::make_mut(world).substep_history).retain(|&id, entry| {
            let keep = entry.0 != clock_name;
            if !keep {
                removed.push((id, *entry));
            }
            keep
        });
    }
    pub fn restore_prior_history(&mut self, world: &mut Arc<World>, clock_name: &'static str) {
        if let Some(old) = self.prior_history_map.take() {
            Arc::make_mut(world).substep_history = old;
            return;
        }
        if world
            .substep_history
            .values()
            .any(|(c, _)| *c == clock_name)
            || !self.prior_history.is_empty()
        {
            let history = Arc::make_mut(&mut Arc::make_mut(world).substep_history);
            history.retain(|_, (c, _)| *c != clock_name);
            history.extend(self.prior_history.drain(..));
        }
    }
    pub fn rollback(&mut self, world: &mut World) {
        let mut records = std::mem::take(&mut self.records);
        for record in records.drain(..).rev() {
            match record {
                Undo::TypedBatch(mut batch) => {
                    batch.restore(world);
                    self.recycle_typed_batch(batch);
                }
                other => other.restore(world, &self.poses),
            }
        }
        self.records = records;
        self.poses.clear();
    }
    fn capture(&mut self, world: &World, ids: impl Iterator<Item = Id>) -> std::ops::Range<usize> {
        let start = self.poses.len();
        self.poses
            .extend(ids.filter_map(|id| Some((id, world.entities.get(&id)?.local))));
        start..self.poses.len()
    }
    fn push(&mut self, record: Undo) {
        self.records.push(record);
    }
}
enum Undo {
    Pose(std::ops::Range<usize>),
    PublishedPose {
        owner: Id,
        range: std::ops::Range<usize>,
    },
    RawComponent {
        id: Id,
        key: &'static str,
        prior_typed: Option<Box<dyn RestorableTyped>>,
        prior_raw: Option<Value>,
    },
    TypedBatch(Box<dyn UndoBatch>),
    Other(Edit),
}

impl Undo {
    fn restore(self, world: &mut World, poses: &[(Id, Mat4)]) {
        match self {
            Self::Pose(range) => {
                for &(id, local) in &poses[range] {
                    world.entities.set_local_if_present(id, local);
                }
            }
            Self::PublishedPose { owner, range } => {
                world.entities.revert_published_pose(owner);
                for &(id, local) in &poses[range] {
                    world.entities.set_local_if_present(id, local);
                }
            }
            Self::RawComponent {
                id,
                key,
                prior_typed,
                prior_raw,
            } => {
                if let Some(restorable) = prior_typed {
                    world.entities.restore_typed_erased(key, id, restorable);
                    world.binding_changed(key);
                } else if let Some(raw) = prior_raw {
                    world.set_setting_if_present(id, key, raw);
                } else {
                    world.remove_typed_component(id, key);
                }
            }
            Self::TypedBatch(mut batch) => batch.restore(world),
            Self::Other(revert) => revert(world),
        }
    }
}

impl Change {
    fn capture_undo(
        &self,
        world: &World,
        arena: &mut UndoArena,
        counts: Option<&mut super::CommitCounts>,
    ) -> Option<Undo> {
        Some(match self {
            Self::Mesh(id, _) => {
                let id = *id;
                let prior = world.entities.get(&id)?.mesh.clone()?;
                Undo::Other(Box::new(move |w| w.entities.replace_mesh(id, prior)))
            }
            Self::Pose(pose) => {
                let range = arena.capture(world, pose.entries().iter().map(|&(id, _)| id));
                if let Some(c) = counts {
                    c.undo_pose_bytes += range.len() * size_of::<Mat4>();
                }
                Undo::Pose(range)
            }
            Self::PublishedPose(owner, layout, _) => {
                let range = arena.capture(world, layout.joints().iter().copied());
                if let Some(c) = counts {
                    c.undo_pose_bytes += range.len() * size_of::<Mat4>();
                }
                Undo::PublishedPose {
                    owner: *owner,
                    range,
                }
            }
            Self::RawComponent(..) | Self::TypedBatch(..) => {
                unreachable!("component updates capture undo inline")
            }
            Self::Resource(key, _, _) => {
                let key = *key;
                let old = world.simulation_resources.get(key).cloned();
                let old_rebaser = world.resource_rebasers.get(key).copied();
                Undo::Other(Box::new(move |w| {
                    match old {
                        Some(old) => {
                            w.simulation_resources.insert(key, old);
                        }
                        None => {
                            w.simulation_resources.remove(key);
                        }
                    }
                    match old_rebaser {
                        Some(rebaser) => {
                            w.resource_rebasers.insert(key, rebaser);
                        }
                        None => {
                            w.resource_rebasers.remove(key);
                        }
                    }
                }))
            }
            Self::Whole(_) => {
                let old = world.clone();
                Undo::Other(Box::new(move |w| *w = old))
            }
        })
    }

    pub(super) fn apply(self, world: &mut World, undo: Option<&mut UndoArena>) {
        self.apply_timed(world, undo, None, None, None);
    }

    pub(super) fn apply_timed(
        self,
        world: &mut World,
        undo: Option<&mut UndoArena>,
        capture: Option<&mut Duration>,
        mut counts: Option<&mut super::CommitCounts>,
        fixed_clock: Option<&'static str>,
    ) {
        if let Self::TypedBatch(batch) = self {
            batch.apply_timed(world, undo, capture, counts);
            return;
        }
        if let Some(c) = counts.as_deref_mut() {
            match &self {
                Self::RawComponent(..) => {
                    c.writes += 1;
                    c.components += 1;
                }
                Self::Pose(p) => {
                    c.writes += p.len().max(1);
                    c.pose_bytes += p.matrix_bytes();
                }
                Self::PublishedPose(_, _, locals) => {
                    c.writes += 1;
                    c.pose_bytes += size_of_val(locals.as_slice());
                }
                _ => c.writes += 1,
            }
        }
        if let Self::RawComponent(id, key, value) = self {
            let started = if undo.is_some() {
                capture.as_ref().map(|_| Instant::now())
            } else {
                None
            };
            if let Some((prior_typed, prior_raw)) =
                world.entities.write_raw_capturing(id, key, value)
            {
                world.binding_changed(key);
                if let Some(undo) = undo {
                    undo.push(Undo::RawComponent {
                        id,
                        key,
                        prior_typed,
                        prior_raw,
                    });
                    if let (Some(total), Some(started)) = (capture, started) {
                        *total += started.elapsed();
                    }
                    if let Some(c) = counts {
                        c.undo_records += 1;
                    }
                }
            }
            return;
        }
        if let Some(undo) = undo
            && let Some(entry) = super::timed(capture, || {
                self.capture_undo(world, undo, counts.as_deref_mut())
            })
        {
            undo.push(entry);
            if let Some(c) = counts {
                c.undo_records += 1;
            }
        }
        match self {
            Self::Pose(pose) => {
                if let Some(clock) = fixed_clock {
                    record_substep_priors(world, clock, pose.entries().iter().copied());
                }
                pose.apply(world);
            }
            Self::PublishedPose(owner, layout, locals) => match fixed_clock {
                Some(clock) => {
                    let history = Arc::make_mut(&mut world.substep_history);
                    world
                        .entities
                        .publish_pose_with(owner, layout, locals, |id, prior| {
                            history.entry(id).or_insert((clock, prior));
                        });
                }
                None => world.entities.publish_pose(owner, layout, locals),
            },
            Self::RawComponent(..) | Self::TypedBatch(..) => unreachable!(),
            Self::Resource(key, value, rebaser) => {
                world.simulation_resources.insert(key, value);
                if let Some(rebaser) = rebaser {
                    world.resource_rebasers.insert(key, rebaser);
                }
            }
            Self::Mesh(id, mesh) => world.entities.replace_mesh(id, mesh),
            Self::Whole(edit) => edit(world),
        }
    }
}

/// Remember the start-of-substep transform of every entity this change moves (first write wins).
fn record_substep_priors(
    world: &mut World,
    clock: &'static str,
    writes: impl Iterator<Item = (Id, Mat4)>,
) {
    let entities = &world.entities;
    let mut history: Option<&mut crate::scene::SubstepHistory> = None;
    for (id, next_local) in writes {
        let Some(e) = entities.get(&id) else {
            continue;
        };
        if e.local == next_local {
            continue;
        }
        if history.is_none() {
            history = Some(Arc::make_mut(&mut world.substep_history));
        }
        history
            .as_mut()
            .expect("history map")
            .entry(id)
            .or_insert((clock, e.local));
    }
}
