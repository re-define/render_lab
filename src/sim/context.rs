use super::{Edit, SimulationData, SystemAccess, transforms::BoundTargets};
use crate::scene::{EntityWrite, Id, LocalPose, PoseLayout, World, pool::RestorableTyped};
use anyhow::{Context, Result, ensure};
use glam::Mat4;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use std::{
    any::{Any, TypeId},
    borrow::Cow,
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

pub(super) trait UndoBatch: Send + Sync {
    fn restore(&mut self, world: &mut World);
    fn clear_entries(&mut self);
    fn value_type_id(&self) -> TypeId;
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync>;
}

struct TypedBatch<T> {
    key: &'static str,
    entries: Vec<(Id, T, bool)>,
}

enum PreviousTyped<T> {
    Absent,
    Typed(T),
    Raw(Value),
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
                    if !world.entities.rows.contains_key(&id) {
                        continue;
                    }
                    let mut had_raw = false;
                    if world
                        .entities
                        .rows
                        .get(&id)
                        .is_some_and(|r| r.components.contains_key(self.key))
                        && let Some(row) = Arc::make_mut(&mut world.entities.rows).get_mut(&id)
                    {
                        had_raw = row.components.remove(self.key).is_some();
                    }
                    if had_raw {
                        world.entities.clear_raw_owners();
                    }
                    let rows = Arc::make_mut(&mut world.entities.rows);
                    let existed = world
                        .entities
                        .pool
                        .restore_value::<T>(self.key, rows, id, value);
                    if !existed {
                        world.entities.clear_mixed_owners();
                        world.entities.sync_signature(id);
                    }
                    world.entities.mark_dirty(id);
                    world.entities.record_write(
                        id,
                        if existed || had_raw {
                            EntityWrite::TypedValue(self.key)
                        } else {
                            EntityWrite::TypedMembership(self.key)
                        },
                    );
                    world.binding_changed(self.key);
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
        let mut binding_dirty = false;
        let mut slow_entries: Vec<(Id, T, bool)> = Vec::new();
        if let Some(col) = world.entities.pool.column_mut_existing::<T>(self.key) {
            for (id, value, binding) in self.entries {
                match col.upsert_existing_capturing(id, value) {
                    Ok(prior) => {
                        if binding {
                            binding_dirty = true;
                        }
                        batch.entries.push((id, PreviousTyped::Typed(prior)));
                    }
                    Err(value) => slow_entries.push((id, value, binding)),
                }
            }
            world
                .entities
                .record_typed_value_batch(self.key, batch.entries.iter().map(|&(id, _)| id));
        } else {
            slow_entries = self.entries;
        }
        for (id, value, binding) in slow_entries {
            if !world.entities.rows.contains_key(&id) {
                continue;
            }
            let mut prior_raw = None;
            if world
                .entities
                .rows
                .get(&id)
                .is_some_and(|r| r.components.contains_key(self.key))
                && let Some(row) = Arc::make_mut(&mut world.entities.rows).get_mut(&id)
            {
                prior_raw = row.components.remove(self.key);
            }
            if prior_raw.is_some() {
                world.entities.clear_raw_owners();
            }
            let rows = Arc::make_mut(&mut world.entities.rows);
            let prior = world
                .entities
                .pool
                .upsert_capturing::<T>(self.key, rows, id, value);
            if prior.is_none() {
                world.entities.clear_mixed_owners();
            }
            let existed = prior.is_some() || prior_raw.is_some();
            if !existed {
                world.entities.sync_signature(id);
            }
            world.entities.mark_dirty(id);
            world.entities.record_write(
                id,
                if existed {
                    EntityWrite::TypedValue(self.key)
                } else {
                    EntityWrite::TypedMembership(self.key)
                },
            );
            if binding {
                binding_dirty = true;
            }
            let prev = if let Some(val) = prior {
                PreviousTyped::Typed(val)
            } else if let Some(raw) = prior_raw {
                PreviousTyped::Raw(raw)
            } else {
                PreviousTyped::Absent
            };
            batch.entries.push((id, prev));
        }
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
                    let rows = Arc::make_mut(&mut world.entities.rows);
                    restorable.restore(&mut world.entities.pool, rows, id);
                    world.entities.clear_raw_owners();
                    world
                        .entities
                        .record_write(id, EntityWrite::TypedValue(key));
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
