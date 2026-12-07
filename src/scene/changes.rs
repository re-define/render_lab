//! Bounded, multi-reader edit history. Each extractor keeps its own cursor.
use super::pool::{RestorableTyped, TypedPool};
use super::*;
use std::{
    collections::{HashMap, HashSet, VecDeque},
    ops::Deref,
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

const RETAINED_EPOCHS: usize = 8;

/// Local transforms prepared against a simulation snapshot before any edit commits.
pub struct LocalPose(Vec<(Id, Mat4)>);
impl LocalPose {
    pub(crate) fn matrix_bytes(&self) -> usize {
        self.0.len() * size_of::<Mat4>()
    }
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
    pub(crate) fn entries(&self) -> &[(Id, Mat4)] {
        &self.0
    }
    pub(crate) fn append(&mut self, mut other: Self) {
        self.0.append(&mut other.0);
    }
    pub fn prepare(
        world: &World,
        transforms: impl IntoIterator<Item = (Id, Mat4)>,
    ) -> Result<Self> {
        Self::prepare_checked(world, transforms, |_| Ok(()))
    }
    pub(crate) fn prepare_checked(
        world: &World,
        transforms: impl IntoIterator<Item = (Id, Mat4)>,
        check: impl Fn(Id) -> Result<()>,
    ) -> Result<Self> {
        let transforms: Vec<_> = transforms.into_iter().collect();
        for (id, local) in &transforms {
            check(*id)?;
            anyhow::ensure!(world.entities.contains_key(id), "missing pose entity {id}");
            anyhow::ensure!(local.is_finite(), "non-finite local pose for entity {id}");
        }
        Ok(Self(transforms))
    }
    /// Preserve input order for duplicate joints. An earlier structural edit may have removed a row.
    pub fn apply(self, world: &mut World) {
        for (id, local) in self.0 {
            world.entities.set_local_if_present(id, local);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Write {
    Structure,
    Inspect,
    Local,
    Material,
    Appearance,
    Texture,
    Light,
    GeometryAssets,
    GeometryBinding,
    Mesh,
    Component(&'static str),
    TypedValue(&'static str),
    TypedMembership(&'static str),
}

impl Write {
    pub(crate) fn component_key(self) -> Option<&'static str> {
        match self {
            Self::Component(key) | Self::TypedMembership(key) | Self::TypedValue(key) => Some(key),
            _ => None,
        }
    }
}

pub(crate) struct Cursor {
    identity: Arc<()>,
    sequence: u64,
}

/// A bounded list of identity changes shared by residency readers. Revisions are unique
/// across world snapshots so a reader on another branch can safely rebuild its baseline.
#[derive(Clone, Default)]
pub(super) struct IdChanges {
    pub(super) revision: u64,
    edits: VecDeque<(u64, Id)>,
}
impl IdChanges {
    fn next_revision() -> u64 {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        NEXT.fetch_add(1, Ordering::Relaxed)
    }
    pub(super) fn touch(&mut self, id: Id) {
        const RETAINED: usize = 128;
        if self.edits.len() == RETAINED {
            self.edits.pop_front();
        }
        self.edits.push_back((self.revision, id));
        self.revision = Self::next_revision();
    }
    fn invalidate(&mut self) {
        self.edits.clear();
        self.revision = Self::next_revision();
    }
    /// True when the observer needs to recheck every cached page.
    pub(super) fn changed_since(&self, revision: u64, changed: &mut Vec<Id>) -> bool {
        if revision == self.revision {
            return false;
        }
        let Some(start) = self.edits.iter().position(|&(from, _)| from == revision) else {
            return true;
        };
        changed.extend(self.edits.iter().skip(start).map(|&(_, id)| id));
        false
    }
}

/// Taking a snapshot seals its epoch. Repeated writes to one property occupy one entry
/// until any reader takes a new cursor. A slow reader can consume several sealed epochs.
#[derive(Default)]
struct Journal {
    identity: Arc<()>,
    epoch: u64,
    sealed: AtomicBool,
    history: VecDeque<Epoch>,
    pose_revision: u64,
}

#[derive(Default)]
struct Epoch {
    writes: HashSet<(Id, Write), super::entity_rows::FastBuildHasher>,
    poses: HashMap<Id, PublishedPose, super::entity_rows::FastBuildHasher>,
}

pub(crate) struct Edits<'a>(std::collections::vec_deque::Iter<'a, Epoch>);
impl Edits<'_> {
    pub fn writes(&self) -> impl Iterator<Item = (Id, Write)> + '_ {
        self.0
            .clone()
            .flat_map(|epoch| epoch.writes.iter().copied())
    }
    pub fn poses(&self) -> impl Iterator<Item = &PublishedPose> {
        self.0.clone().flat_map(|epoch| epoch.poses.values())
    }
}

/// Stable local-joint order for a pose producer. Validate the binding once at rig setup.
#[derive(Clone, Debug)]
pub struct PoseLayout(Arc<[Id]>);
impl PoseLayout {
    pub fn new(ids: impl IntoIterator<Item = Id>) -> Result<Self> {
        let ids: Arc<[Id]> = ids.into_iter().collect();
        ensure!(
            !ids.is_empty() && ids.iter().copied().collect::<HashSet<_>>().len() == ids.len(),
            "pose layout needs distinct joints"
        );
        Ok(Self(ids))
    }
    pub fn joints(&self) -> &[Id] {
        &self.0
    }
}
/// The latest complete authored pose in this journal epoch, with the union of
/// changes since it opened. Older snapshots retain their own immutable palette.
pub(crate) struct PublishedPose {
    pub revision: u64,
    pub joints: Arc<[Id]>,
    pub locals: Vec<Mat4>,
    dirty: Vec<u64>,
}
impl PublishedPose {
    pub fn changes(&self) -> impl Iterator<Item = (Id, Mat4)> + '_ {
        self.dirty
            .iter()
            .enumerate()
            .flat_map(move |(word, &mask)| {
                let mut remaining = mask;
                std::iter::from_fn(move || {
                    if remaining == 0 {
                        return None;
                    }
                    let index = word * 64 + remaining.trailing_zeros() as usize;
                    remaining &= remaining - 1;
                    Some((self.joints[index], self.locals[index]))
                })
            })
    }
}
impl Journal {
    fn invalidate(&mut self) {
        if !self.history.is_empty() || *self.sealed.get_mut() {
            *self = Self::default();
        }
    }
    fn current(&mut self) -> &mut Epoch {
        if self.history.is_empty() || *self.sealed.get_mut() {
            *self.sealed.get_mut() = false;
            self.epoch = self.epoch.checked_add(1).expect("ECS epoch exhausted");
            let mut batch = if self.history.len() == RETAINED_EPOCHS {
                self.history.pop_front().unwrap()
            } else {
                Epoch::default()
            };
            batch.writes.clear();
            batch.poses.clear();
            self.history.push_back(batch);
        }
        self.history.back_mut().unwrap()
    }
    fn write(&mut self, id: Id, kind: Write) {
        self.current().writes.insert((id, kind));
    }
}

/// Ordered scene entities. Shared access is read-only. All mutable access is journaled.
#[derive(Default, Deserialize)]
#[serde(transparent)]
pub struct Entities {
    pub(crate) rows: Arc<super::EntityRows>,
    #[serde(skip)]
    pub(crate) pool: TypedPool,
    #[serde(skip)]
    hierarchy_revision: u64,
    // Monotonically allocated IDs use generation zero. Reused or explicitly inserted
    // IDs below the domain high-water mark get a distinct lifetime for motion history.
    #[serde(skip)]
    highest_global_id: Id,
    #[serde(skip)]
    highest_regional_id: Id,
    #[serde(skip)]
    incarnations: Arc<HashMap<Id, u64>>,
    #[serde(skip)]
    journal: Journal,
    #[serde(skip)]
    pub(super) proxy_edits: IdChanges,
    #[serde(skip)]
    raw_owners: OnceLock<BTreeMap<String, Vec<Id>>>,
    #[serde(skip)]
    mixed_owners: OnceLock<BTreeMap<String, Vec<Id>>>,
}
impl Clone for Entities {
    fn clone(&self) -> Self {
        Self {
            rows: self.rows.clone(),
            pool: self.pool.clone(),
            hierarchy_revision: self.hierarchy_revision,
            highest_global_id: self.highest_global_id,
            highest_regional_id: self.highest_regional_id,
            incarnations: self.incarnations.clone(),
            journal: Default::default(),
            proxy_edits: self.proxy_edits.clone(),
            raw_owners: Default::default(),
            mixed_owners: Default::default(),
        }
    }
}
impl Deref for Entities {
    type Target = super::EntityRows;
    fn deref(&self) -> &Self::Target {
        &self.rows
    }
}
impl<'a> IntoIterator for &'a Entities {
    type Item = (&'a Id, &'a Entity);
    type IntoIter = super::entity_rows::RowIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        self.rows.iter()
    }
}
pub(crate) type PriorRaw = (Option<Box<dyn RestorableTyped>>, Option<Value>);

enum RowChange<'a> {
    Written { previous: Option<&'a Entity> },
    DiscardStored,
}

impl Entities {
    /// Raw row edits may change a name or parent. Typed value and local-pose updates preserve this revision.
    pub(crate) fn hierarchy_source(&self) -> &Arc<()> {
        &self.journal.identity
    }
    pub(crate) fn hierarchy_revision(&self) -> u64 {
        self.hierarchy_revision
    }
    pub(crate) fn clear_raw_owners(&mut self) {
        self.raw_owners.take();
        self.mixed_owners.take();
    }
    pub(crate) fn clear_mixed_owners(&mut self) {
        self.mixed_owners.take();
    }
    pub(crate) fn replace_mesh(&mut self, id: Id, mesh: Arc<Mesh>) {
        if let Some(row) = self.edit(id, Write::Mesh) {
            row.mesh = Some(mesh);
        }
    }
    pub(crate) fn record_write(&mut self, id: Id, kind: Write) {
        self.journal.write(id, kind);
    }
    pub(crate) fn record_typed_value_batch(
        &mut self,
        key: &'static str,
        ids: impl Iterator<Item = Id>,
    ) {
        let writes = &mut self.journal.current().writes;
        let kind = Write::TypedValue(key);
        for id in ids {
            writes.insert((id, kind));
            if !self.rows.is_dirty(id) {
                Arc::make_mut(&mut self.rows).mark_dirty(id);
            }
        }
    }
}

/// Prior component state captured for rollback when committing a typed batch.
pub(crate) enum PreviousTyped<T> {
    Absent,
    Typed(T),
    Raw(Value),
}

impl Entities {
    /// Commit a batch of typed component writes while capturing prior state for rollback.
    /// Returns whether any written entry requested binding invalidation.
    pub(crate) fn apply_typed_batch_capturing<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        key: &'static str,
        entries: Vec<(Id, T, bool)>,
        out: &mut Vec<(Id, PreviousTyped<T>)>,
    ) -> bool {
        let mut binding_dirty = false;
        let mut slow_entries: Vec<(Id, T, bool)> = Vec::new();
        let start = out.len();
        if let Some(col) = self.pool.column_mut_existing::<T>(key) {
            for (id, value, binding) in entries {
                match col.upsert_existing_capturing(id, value) {
                    Ok(prior) => {
                        if binding {
                            binding_dirty = true;
                        }
                        out.push((id, PreviousTyped::Typed(prior)));
                    }
                    Err(value) => slow_entries.push((id, value, binding)),
                }
            }
            self.record_typed_value_batch(key, out[start..].iter().map(|&(id, _)| id));
        } else {
            slow_entries = entries;
        }
        for (id, value, binding) in slow_entries {
            if !self.rows.contains_key(&id) {
                continue;
            }
            let mut prior_raw = None;
            if self
                .rows
                .get(&id)
                .is_some_and(|r| r.components.contains_key(key))
                && let Some(row) = Arc::make_mut(&mut self.rows).get_mut(&id)
            {
                prior_raw = row.components.remove(key);
            }
            if prior_raw.is_some() {
                self.clear_raw_owners();
            }
            let rows = Arc::make_mut(&mut self.rows);
            let prior = self.pool.upsert_capturing::<T>(key, rows, id, value);
            if prior.is_none() {
                self.clear_mixed_owners();
            }
            let existed = prior.is_some() || prior_raw.is_some();
            if !existed {
                self.sync_signature(id);
            }
            self.mark_dirty(id);
            self.record_write(
                id,
                if existed {
                    Write::TypedValue(key)
                } else {
                    Write::TypedMembership(key)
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
            out.push((id, prev));
        }
        binding_dirty
    }

    /// Restore a previously captured typed value into an entity, maintaining raw/mixed owner caches
    /// and entity signatures. Returns `true` when the entity still existed.
    pub(crate) fn restore_typed_value<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        key: &'static str,
        id: Id,
        value: T,
    ) -> bool {
        if !self.rows.contains_key(&id) {
            return false;
        }
        let mut had_raw = false;
        if self
            .rows
            .get(&id)
            .is_some_and(|r| r.components.contains_key(key))
            && let Some(row) = Arc::make_mut(&mut self.rows).get_mut(&id)
        {
            had_raw = row.components.remove(key).is_some();
        }
        if had_raw {
            self.clear_raw_owners();
        }
        let rows = Arc::make_mut(&mut self.rows);
        let existed = self.pool.restore_value::<T>(key, rows, id, value);
        if !existed {
            self.clear_mixed_owners();
            self.sync_signature(id);
        }
        self.mark_dirty(id);
        self.record_write(
            id,
            if existed || had_raw {
                Write::TypedValue(key)
            } else {
                Write::TypedMembership(key)
            },
        );
        true
    }

    /// Restore a type-erased typed component value previously overwritten by a raw setting write.
    pub(crate) fn restore_typed_erased(
        &mut self,
        key: &'static str,
        id: Id,
        restorable: Box<dyn super::pool::RestorableTyped>,
    ) {
        let rows = Arc::make_mut(&mut self.rows);
        restorable.restore(&mut self.pool, rows, id);
        self.clear_raw_owners();
        self.mark_dirty(id);
        self.record_write(id, Write::TypedValue(key));
    }
}

impl Entities {
    /// Update already-present typed values inline and record journal/dirty marks with zero
    /// intermediate ID buffer allocation; returns `(binding_dirty, slow_entries)`.
    pub(crate) fn apply_typed_existing_in_place<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        key: &'static str,
        entries: Vec<(Id, T, bool)>,
    ) -> (bool, Vec<(Id, T, bool)>) {
        let Some(col) = self.pool.column_mut_existing::<T>(key) else {
            return (false, entries);
        };
        let mut binding_dirty = false;
        let mut slow = Vec::new();
        let writes = &mut self.journal.current().writes;
        let kind = Write::TypedValue(key);
        for (id, value, binding) in entries {
            match col.upsert_existing_in_place(id, value) {
                Ok(()) => {
                    if binding {
                        binding_dirty = true;
                    }
                    writes.insert((id, kind));
                    if !self.rows.is_dirty(id) {
                        Arc::make_mut(&mut self.rows).mark_dirty(id);
                    }
                }
                Err(value) => slow.push((id, value, binding)),
            }
        }
        (binding_dirty, slow)
    }
    pub fn has_component(&self, id: Id, key: &str) -> bool {
        self.pool.contains(key, id)
            || self
                .rows
                .get(&id)
                .is_some_and(|e| e.components.contains_key(key))
    }

    /// Dense zero-allocation typed query over all entities hydrated in column `key`.
    pub fn query_typed<'a, T: 'static>(
        &'a self,
        key: &'static str,
    ) -> Result<Box<dyn Iterator<Item = (Id, &'a T)> + 'a>> {
        let Some(col) = self.pool.column::<T>(key)? else {
            return Ok(Box::new(std::iter::empty()));
        };
        Ok(Box::new(col.iter()))
    }

    /// Dense typed join over entities hydrated in both columns `key_a` and `key_b`.
    /// Iterates the smaller column and performs O(1) sparse lookups into the larger column.
    pub fn query_typed_pair<'a, A: 'static, B: 'static>(
        &'a self,
        key_a: &'static str,
        key_b: &'static str,
    ) -> Result<Box<dyn Iterator<Item = (Id, &'a A, &'a B)> + 'a>> {
        let (Some(col_a), Some(col_b)) =
            (self.pool.column::<A>(key_a)?, self.pool.column::<B>(key_b)?)
        else {
            return Ok(Box::new(std::iter::empty()));
        };
        if col_a.len() <= col_b.len() {
            Ok(Box::new(col_a.iter().filter_map(move |(id, a)| {
                col_b.get(id).map(|b| (id, a, b))
            })))
        } else {
            Ok(Box::new(col_b.iter().filter_map(move |(id, b)| {
                col_a.get(id).map(|a| (id, a, b))
            })))
        }
    }
    /// Clone an entity row with any hydrated typed components materialized onto `Entity::components`.
    pub fn export_entity(&self, id: Id) -> Result<Option<Entity>> {
        let Some(mut row) = self.rows.get(&id).cloned() else {
            return Ok(None);
        };
        self.pool.export_into(id, &mut row.components)?;
        Ok(Some(row))
    }
    pub(crate) fn set_local_if_present(&mut self, id: Id, local: Mat4) -> Option<()> {
        if self.rows.get(&id)?.local == local {
            return Some(());
        }
        let row = Arc::make_mut(&mut self.rows).get_mut(&id)?;
        row.local = local;
        self.journal.write(id, Write::Local);
        Some(())
    }
    fn raw_owner_map(&self) -> &BTreeMap<String, Vec<Id>> {
        self.raw_owners.get_or_init(|| {
            let mut index = BTreeMap::<String, Vec<Id>>::new();
            for (&id, row) in self.rows.iter() {
                for key in row.components.keys() {
                    index.entry(key.clone()).or_default().push(id);
                }
            }
            for ids in index.values_mut() {
                ids.sort_unstable();
            }
            index
        })
    }
    /// Stable ID order, including when a component has several owners.
    pub fn component_owners(&self, key: &str) -> &[Id] {
        let raw = self.raw_owner_map().get(key);
        let typed = self.pool.owners(key);
        match (typed, raw) {
            (Some(t), None) => t,
            (None, Some(r)) => r.as_slice(),
            (None, None) => &[],
            (Some(_), Some(_)) => {
                let mixed = self.mixed_owners.get_or_init(|| {
                    let mut map = self.raw_owner_map().clone();
                    for (k, ids) in &mut map {
                        if let Some(t) = self.pool.owners(k) {
                            ids.extend_from_slice(t);
                            ids.sort_unstable();
                            ids.dedup();
                        }
                    }
                    map
                });
                mixed.get(key).map_or(&[], Vec::as_slice)
            }
        }
    }
    pub(crate) fn cursor(&self) -> Cursor {
        self.journal.sealed.store(true, Ordering::Relaxed);
        Cursor {
            identity: self.journal.identity.clone(),
            sequence: self.journal.epoch,
        }
    }
    pub(crate) fn revert_published_pose(&mut self, owner: Id) {
        if let Some(epoch) = self.journal.history.back_mut() {
            epoch.poses.remove(&owner);
        }
    }

    pub(crate) fn publish_pose(&mut self, owner: Id, layout: PoseLayout, locals: Vec<Mat4>) {
        self.publish_pose_with(owner, layout, locals, |_, _| {});
    }
    /// Publish a pose and report `(joint, previous local)` for every joint whose transform changes.
    pub(crate) fn publish_pose_with(
        &mut self,
        owner: Id,
        layout: PoseLayout,
        locals: Vec<Mat4>,
        mut on_change: impl FnMut(Id, Mat4),
    ) {
        let joints = layout.0;
        debug_assert_eq!(joints.len(), locals.len());
        // Read-only scan up to the first edit only when `rows` is shared with a snapshot.
        let first_idx = if Arc::strong_count(&self.rows) > 1 {
            let Some(first) = joints
                .iter()
                .zip(&locals)
                .position(|(id, local)| self.rows.get(id).is_some_and(|r| r.local != *local))
            else {
                return;
            };
            first
        } else {
            0
        };
        let rows = Arc::make_mut(&mut self.rows);
        let journal = &mut self.journal;
        let mut changed = joints
            .iter()
            .zip(&locals)
            .enumerate()
            .skip(first_idx)
            .filter_map(|(i, (&id, local))| {
                let prior = rows.update_if(
                    &id,
                    |row| row.local != *local,
                    |row| std::mem::replace(&mut row.local, *local),
                )?;
                on_change(id, prior);
                Some(i)
            });
        let Some(first) = changed.next() else {
            return;
        };
        journal.pose_revision = journal
            .pose_revision
            .checked_add(1)
            .expect("pose versions exhausted");
        let revision = journal.pose_revision;
        let epoch = journal.current();
        if let Some(old) = epoch.poses.get(&owner)
            && !Arc::ptr_eq(&old.joints, &joints)
            && *old.joints != *joints
        {
            for (id, _) in old.changes() {
                epoch.writes.insert((id, Write::Local));
            }
            epoch.poses.remove(&owner);
        }
        let word_count = joints.len().div_ceil(64);
        let pose = epoch.poses.entry(owner).or_insert_with(|| PublishedPose {
            revision,
            joints: joints.clone(),
            locals: Vec::new(),
            dirty: vec![0; word_count],
        });
        for index in std::iter::once(first).chain(changed) {
            pose.dirty[index / 64] |= 1 << (index % 64);
        }
        pose.revision = revision;
        pose.locals = locals;
    }
    pub(crate) fn changes(&self, cursor: &Cursor) -> Option<Edits<'_>> {
        if !Arc::ptr_eq(&self.journal.identity, &cursor.identity) {
            return None;
        }
        let count = usize::try_from(self.journal.epoch.checked_sub(cursor.sequence)?).ok()?;
        let start = self.journal.history.len().checked_sub(count)?;
        Some(Edits(self.journal.history.range(start..)))
    }
    /// A raw row edit may alter several fields. Asset layouts and extension membership
    /// use full reconciliation; sparse rows are checked against their old bindings.
    ///
    /// Note: callers that add/remove structural components via `&mut Entity` should prefer
    /// `set_typed_component` / `remove_typed_component` or call `sync_signature` afterwards so
    /// archetype chunk groups stay aligned.
    pub fn get_mut(&mut self, id: &Id) -> Option<&mut Entity> {
        if !self.rows.contains_key(id) {
            return None;
        }
        self.touch_proxy(*id);
        self.hierarchy_revision = self.hierarchy_revision.wrapping_add(1);
        self.raw_owners.take();
        self.mixed_owners.take();
        let demoted = {
            let row = Arc::make_mut(&mut self.rows).get_mut(id)?;
            self.pool.demote_entity(*id, &mut row.components)
        };
        if demoted {
            self.sync_signature(*id);
        }
        let row = Arc::make_mut(&mut self.rows).get_mut(id)?;
        if Self::inspectable(row) {
            self.journal.write(*id, Write::Inspect);
        } else {
            self.journal.invalidate();
        }
        Some(row)
    }
    pub(crate) fn inspectable(e: &Entity) -> bool {
        e.mesh.is_none()
            && e.geometry_assets.is_none()
            && e.skin.is_none()
            && e.skin_binding.is_none()
            && e.light.is_none()
            && e.texture.is_none()
            && e.components.is_empty()
    }
    pub(super) fn edit(&mut self, id: Id, kind: Write) -> Option<&mut Entity> {
        if !self.rows.contains_key(&id) {
            return None;
        }
        let mut clear = false;
        if let Write::Component(key) = kind {
            let removed_typed = self.pool.remove_id(key, id);
            clear = removed_typed
                || self
                    .rows
                    .get(&id)
                    .is_some_and(|r| !r.components.contains_key(key));
        }
        if clear {
            self.raw_owners.take();
            self.mixed_owners.take();
        }
        self.journal.write(id, kind);
        Arc::make_mut(&mut self.rows).get_mut(&id)
    }
    pub(crate) fn write_raw_capturing(
        &mut self,
        id: Id,
        key: &'static str,
        value: Value,
    ) -> Option<PriorRaw> {
        let row = Arc::make_mut(&mut self.rows).get_mut(&id)?;
        let prior_typed = self.pool.take_restorable(key, id);
        let prior_raw = row.components.remove(key);
        row.components.insert(key.to_owned(), value);
        if prior_raw.is_none() || prior_typed.is_some() {
            self.clear_raw_owners();
        }
        self.journal.write(id, Write::Component(key));
        Some((prior_typed, prior_raw))
    }
    pub(crate) fn entity_signature(e: &Entity, pool: &TypedPool, id: Id) -> u64 {
        let mut h = raw_entity_signature_prefix(e);
        let mut keys: Vec<&str> = e.components.keys().map(String::as_str).collect();
        if pool.has_any_for_entity(id) {
            keys.extend(pool.entity_keys(id).map(|k| k as &str));
            keys.sort_unstable();
            keys.dedup();
        }
        hash_component_keys(&mut h, keys);
        h
    }
}

#[inline]
fn fnv_mix(h: &mut u64, v: u64) {
    *h = (*h ^ v).wrapping_mul(0x0000_0100_0000_01b3);
}

fn raw_entity_signature_prefix(e: &Entity) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let structural = u64::from(e.instance.is_some())
        | (u64::from(e.light.is_some()) << 1)
        | (u64::from(e.mesh.is_some()) << 2)
        | (u64::from(e.skin.is_some()) << 3)
        | (u64::from(e.skin_binding.is_some()) << 4)
        | (u64::from(e.plant.is_some()) << 5)
        | (u64::from(e.has_material()) << 6)
        | (u64::from(e.texture.is_some()) << 7);
    fnv_mix(&mut h, structural);
    h
}

fn hash_component_keys<'a>(h: &mut u64, keys: impl IntoIterator<Item = &'a str>) {
    for key in keys {
        for &b in key.as_bytes() {
            fnv_mix(h, u64::from(b));
        }
        fnv_mix(h, 0xff);
    }
}

/// Signature of a deserialized [`Entity`] prior to typed-component pool hydration.
pub(super) fn raw_entity_signature(e: &Entity) -> u64 {
    let mut h = raw_entity_signature_prefix(e);
    hash_component_keys(&mut h, e.components.keys().map(String::as_str));
    h
}

impl Entities {
    #[inline]
    pub fn mark_dirty(&mut self, id: Id) {
        if !self.rows.is_dirty(id) {
            Arc::make_mut(&mut self.rows).mark_dirty(id);
        }
    }
    pub fn dirty_ids(&self) -> Vec<Id> {
        self.rows.dirty_ids()
    }
    pub fn dirty_chunk_count(&self) -> usize {
        self.rows.dirty_chunk_count()
    }
    pub fn clear_dirty(&mut self) {
        Arc::make_mut(&mut self.rows).clear_dirty();
    }
    pub fn slot_handle(&self, id: Id) -> Option<super::EntitySlot> {
        self.rows.slot_handle(id)
    }
    pub fn resolve_slot(&self, handle: super::EntitySlot) -> Option<Id> {
        self.rows.resolve_slot(handle)
    }
    pub fn slot_meta(&self, id: Id) -> Option<super::SlotMeta> {
        self.rows.slot_meta(id)
    }
    #[cfg(test)]
    pub(super) fn rows_storage_group(&self, id: Id) -> Option<super::StorageGroup> {
        self.rows.group_of(id)
    }
    pub(crate) fn relocate_region(&mut self, id: Id, region: Option<[i64; 2]>) -> bool {
        let Some(old) = self.rows.group_of(id) else {
            return false;
        };
        let new = super::StorageGroup {
            region,
            signature: old.signature,
        };
        if old == new {
            return false;
        }
        Arc::make_mut(&mut self.rows).relocate(id, new)
    }
    pub(crate) fn sync_signature(&mut self, id: Id) {
        let Some(old) = self.rows.group_of(id) else {
            return;
        };
        let Some(row) = self.rows.get(&id) else {
            return;
        };
        let signature = Self::entity_signature(row, &self.pool, id);
        if old.signature != signature {
            Arc::make_mut(&mut self.rows).relocate(
                id,
                super::StorageGroup {
                    region: old.region,
                    signature,
                },
            );
        }
    }
    pub(super) fn remove_extension(&mut self, id: Id, key: &'static str) {
        let removed_typed = self.pool.remove_id(key, id);
        let mut removed_raw = false;
        if self
            .rows
            .get(&id)
            .is_some_and(|e| e.components.contains_key(key))
            && let Some(e) = Arc::make_mut(&mut self.rows).get_mut(&id)
        {
            removed_raw = e.components.discard(key);
        }
        if removed_raw {
            self.clear_raw_owners();
        } else if removed_typed {
            self.clear_mixed_owners();
        }
        if removed_typed || removed_raw {
            self.sync_signature(id);
            self.journal.write(id, Write::Component(key));
        }
    }
    pub(crate) fn plain_leaf(e: &Entity) -> bool {
        let Entity {
            name: _,
            parent: _,
            local: _,
            instance,
            mesh,
            surface_vertices,
            geometry_assets,
            texture,
            texture_pages,
            material,
            material_instance,
            light,
            skin,
            skin_binding,
            animation,
            meshlets,
            hierarchy,
            topology,
            plant,
            components,
        } = e;
        (instance.is_some() || light.is_some() || components.contains_key(super::keys::COLLIDER))
            && components
                .keys()
                .all(|k| super::keys::is_leaf_allowed_key(k.as_str()))
            && mesh.is_none()
            && surface_vertices.is_none()
            && geometry_assets.is_none()
            && skin.is_none()
            && skin_binding.is_none()
            && texture.is_none()
            && texture_pages.is_none()
            && material.is_none()
            && material_instance.is_none()
            && animation.is_none()
            && meshlets.is_none()
            && hierarchy.is_none()
            && topology.is_none()
            && plant.is_none()
    }
    pub(super) fn touch_proxy(&mut self, id: Id) {
        if (regions::FIRST..1u64 << 63).contains(&id) {
            self.proxy_edits.touch(id);
        }
    }
    fn structure_changed(&mut self, id: Id, change: RowChange<'_>) {
        self.hierarchy_revision = self.hierarchy_revision.wrapping_add(1);
        self.touch_proxy(id);
        let stored = self.rows.get(&id);
        let (old, new) = match change {
            RowChange::Written { previous } => (previous, stored),
            RowChange::DiscardStored => (stored, None),
        };
        // Removed rows can include components exported from the typed pool. Only remove
        // IDs actually present in the raw index, and rebuild mixed lists on demand.
        self.mixed_owners.take();
        if let Some(owners) = self.raw_owners.get_mut() {
            for key in old.into_iter().flat_map(|e| e.components.keys()) {
                if !new.is_some_and(|e| e.components.contains_key(key))
                    && let Some(ids) = owners.get_mut(key)
                    && let Ok(index) = ids.binary_search(&id)
                {
                    ids.remove(index);
                    if ids.is_empty() {
                        owners.remove(key);
                    }
                }
            }
            for key in new.into_iter().flat_map(|e| e.components.keys()) {
                let ids = owners.entry(key.clone()).or_default();
                if let Err(index) = ids.binary_search(&id) {
                    ids.insert(index, id);
                }
            }
        }
        if !old.into_iter().chain(new).all(Self::plain_leaf) {
            self.journal.invalidate();
            return;
        }
        let writes = &mut self.journal.current().writes;
        writes.insert((id, Write::Structure));
        super::keys::for_each_leaf_allowed_key(|key| {
            let before = old.is_some_and(|e| e.components.contains_key(key));
            let after = new.is_some_and(|e| e.components.contains_key(key));
            if before || after {
                writes.insert((id, Write::Component(key)));
            }
        });
    }
    pub(crate) fn incarnation(&self, id: Id) -> u64 {
        self.incarnations.get(&id).copied().unwrap_or(0)
    }
    fn remember_highest_id(&mut self) {
        if self.highest_global_id == 0 && self.highest_regional_id == 0 {
            self.highest_global_id = self.rows.max_global_id().unwrap_or(0);
            self.highest_regional_id = self
                .rows
                .max_id()
                .filter(|&id| id >= regions::FIRST)
                .unwrap_or(0);
        }
    }
    pub(super) fn shift_animation_tracks(
        &mut self,
        id: Id,
        shift: glam::Vec3,
        is_root: impl Fn(Id) -> bool,
    ) {
        Arc::make_mut(&mut self.rows).update_if(
            &id,
            |e| e.animation.is_some(),
            |e| super::regions::origin::shift_track_keys(e, shift, is_root),
        );
    }
    pub fn insert(&mut self, id: Id, entity: Entity) -> Option<Entity> {
        let region = self.rows.group_of(id).and_then(|g| g.region);
        self.insert_in_region(id, entity, region)
    }
    pub(crate) fn insert_in_region(
        &mut self,
        id: Id,
        entity: Entity,
        region: Option<[i64; 2]>,
    ) -> Option<Entity> {
        self.remember_highest_id();
        let high = if id < regions::FIRST {
            &mut self.highest_global_id
        } else {
            &mut self.highest_regional_id
        };
        if id <= *high {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
            Arc::make_mut(&mut self.incarnations).insert(id, NEXT.fetch_add(1, Ordering::Relaxed));
        } else {
            *high = id;
        }
        let signature = Self::entity_signature(&entity, &TypedPool::default(), id);
        let group = super::StorageGroup { region, signature };
        let (mut old, _) = Arc::make_mut(&mut self.rows).insert_in(id, entity, group);
        if let Some(prev) = &mut old {
            self.pool.demote_entity(id, &mut prev.components);
        } else {
            self.pool.remove_entity_all(id);
        }
        self.structure_changed(
            id,
            RowChange::Written {
                previous: old.as_ref(),
            },
        );
        old
    }
    pub fn remove(&mut self, id: &Id) -> Option<Entity> {
        self.remember_highest_id();
        if !self.rows.contains_key(id) {
            return None;
        }
        let mut row = Arc::make_mut(&mut self.rows).remove(id)?;
        self.pool.demote_entity(*id, &mut row.components);
        if self.incarnations.contains_key(id) {
            Arc::make_mut(&mut self.incarnations).remove(id);
        }
        self.structure_changed(
            *id,
            RowChange::Written {
                previous: Some(&row),
            },
        );
        Some(row)
    }
    /// Component-free rendering leaves across a verified batch of whole 16 KiB chunks publish
    /// only structure edits and unlink all `Arc<Chunk<Entity>>` handles in one pass.
    pub(super) fn discard_plain_chunks(
        &mut self,
        chunks: &[(u32, usize)],
    ) -> Vec<Arc<super::entity_rows::Chunk<Entity>>> {
        if chunks.is_empty() {
            return Vec::new();
        }
        self.remember_highest_id();
        let removed = Arc::make_mut(&mut self.rows).discard_whole_chunks(chunks);
        let total: usize = removed.iter().map(|c| c.ids.len()).sum();
        self.hierarchy_revision = self.hierarchy_revision.wrapping_add(total as u64);
        let writes = &mut self.journal.current().writes;
        writes.reserve(total);
        let check_incarnations = !self.incarnations.is_empty();
        let overflow_proxy = total > 128;
        let mut touched_any_proxy = false;
        for chunk in &removed {
            for &id in &chunk.ids {
                writes.insert((id, Write::Structure));
                if (regions::FIRST..1u64 << 63).contains(&id) {
                    if overflow_proxy {
                        touched_any_proxy = true;
                    } else {
                        self.proxy_edits.touch(id);
                    }
                }
                if check_incarnations && self.incarnations.contains_key(&id) {
                    Arc::make_mut(&mut self.incarnations).remove(&id);
                }
            }
        }
        if touched_any_proxy {
            self.proxy_edits.invalidate();
        }
        removed
    }
    /// Discard a batch of regional roots. Publishes structure edits and batch-cleans typed columns
    /// without redundant JSON demotion, then unlinks/compacts chunks grouped by runtime location.
    pub(super) fn discard_batch(&mut self, ids: &[Id]) -> usize {
        self.remember_highest_id();
        let mut had_typed = false;
        for &id in ids {
            if self.pool.has_any_for_entity(id) {
                had_typed = true;
                let keys: Vec<_> = self.pool.entity_keys(id).collect();
                self.structure_changed(id, RowChange::DiscardStored);
                if self.rows.get(&id).is_some_and(Self::plain_leaf) {
                    let writes = &mut self.journal.current().writes;
                    for key in keys {
                        writes.insert((id, Write::Component(key)));
                    }
                } else {
                    self.journal.invalidate();
                }
            } else {
                self.structure_changed(id, RowChange::DiscardStored);
            }
            if self.incarnations.contains_key(&id) {
                Arc::make_mut(&mut self.incarnations).remove(&id);
            }
        }
        if had_typed {
            self.pool.remove_batch(ids);
            self.mixed_owners.take();
        }
        Arc::make_mut(&mut self.rows).discard_batch(ids)
    }
    fn editable_rows(&mut self) -> &mut super::EntityRows {
        self.hierarchy_revision = self.hierarchy_revision.wrapping_add(1);
        self.raw_owners.take();
        self.mixed_owners.take();
        self.journal.invalidate();
        self.proxy_edits.invalidate();
        let rows = Arc::make_mut(&mut self.rows);
        self.pool.demote_all(rows);
        rows
    }
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut Entity> {
        self.editable_rows().iter_mut().map(|(_, row)| row)
    }
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&Id, &mut Entity)> {
        self.editable_rows().iter_mut()
    }
    pub fn retain(&mut self, keep: impl FnMut(&Id, &mut Entity) -> bool) {
        self.remember_highest_id();
        self.editable_rows().retain(keep);
        if !self.incarnations.is_empty() {
            Arc::make_mut(&mut self.incarnations).retain(|id, _| self.rows.contains_key(id));
        }
    }
}
impl World {
    pub fn set_local(&mut self, id: Id, local: Mat4) -> Result<()> {
        ensure!(
            local.is_finite(),
            "non-finite local transform at entity {id}"
        );
        if self.substep_history.contains_key(&id) {
            Arc::make_mut(&mut self.substep_history).remove(&id);
        }
        self.entities
            .set_local_if_present(id, local)
            .context("missing transform entity")
    }
    /// Update an existing light, validating its new world-space direction before either edit commits.
    pub fn set_light_instance(&mut self, id: Id, light: Light, local: Mat4) -> Result<()> {
        let entity = self.entities.get(&id).context("missing light entity")?;
        let old = *entity.light.as_deref().context("entity has no light")?;
        let parent_model = entity
            .parent
            .map_or(Ok(Mat4::IDENTITY), |p| self.world_transform(p))?;
        light.validate(parent_model * local)?;
        if old != light {
            self.entities.edit(id, Write::Light).unwrap().light = Some(Box::new(light));
        }
        self.set_local(id, local)
    }
    /// Replace a texture asset while retaining its entity ID and all material bindings.
    pub fn set_texture(&mut self, id: Id, texture: Arc<Texture>) -> Result<()> {
        let old = self
            .entities
            .get(&id)
            .and_then(|e| e.texture.as_ref())
            .context("missing texture entity")?;
        if !Arc::ptr_eq(old, &texture) {
            if let Some(spec) = &self.entities[&id].texture_pages {
                ensure!(
                    spec.tail_extent() == [texture.width, texture.height],
                    "replacement must match the virtual texture tail"
                );
            }
            texture.validate()?;
            if old.height == 2 && texture.height != 2 {
                ensure!(
                    !self.entities.values().any(|e| e
                        .resolved_material(self)
                        .ok()
                        .flatten()
                        .is_some_and(|m| m.pbr_map == Some(PbrMap::SurfacePalette(id)))),
                    "a referenced PBR surface palette must retain two rows"
                );
            }
            self.entities.edit(id, Write::Texture).unwrap().texture = Some(texture);
        }
        Ok(())
    }
    pub fn set_appearance(&mut self, id: Id, appearance: Appearance) -> Result<()> {
        let current = self
            .entities
            .get(&id)
            .and_then(|e| e.instance.as_ref())
            .context("missing render instance")?;
        if current.appearance != appearance {
            self.entities
                .edit(id, Write::Appearance)
                .unwrap()
                .instance
                .as_mut()
                .unwrap()
                .appearance = appearance;
        }
        Ok(())
    }
    pub fn set_material_parameters(
        &mut self,
        id: Id,
        parameters: MaterialParameters,
    ) -> Result<()> {
        let source = self
            .entities
            .get(&id)
            .and_then(|e| e.material_instance.as_ref())
            .context("missing material instance")?;
        if source.parameters != parameters {
            let parent = self
                .entities
                .get(&source.definition)
                .and_then(|e| e.material.as_ref())
                .context("missing material definition")?;
            let next = MaterialInstance {
                definition: source.definition,
                parameters,
            };
            next.resolve(parent).validate(self)?;
            self.entities
                .edit(id, Write::Material)
                .unwrap()
                .material_instance = Some(Box::new(next));
        }
        Ok(())
    }
    pub fn set_material(&mut self, id: Id, material: Material) -> Result<()> {
        let old = self
            .entities
            .get(&id)
            .and_then(|e| e.material.as_deref())
            .context("missing material entity")?;
        if old != &material {
            material.validate(self)?;
            self.entities.edit(id, Write::Material).unwrap().material = Some(Box::new(material));
        }
        Ok(())
    }
    pub(crate) fn set_setting(&mut self, id: Id, key: &'static str, value: Value) {
        self.set_setting_if_present(id, key, value)
            .expect("missing component entity");
    }
    pub(crate) fn set_setting_if_present(
        &mut self,
        id: Id,
        key: &'static str,
        value: Value,
    ) -> Option<()> {
        self.binding_changed(key);
        self.entities
            .edit(id, Write::Component(key))?
            .components
            .insert(key.into(), value);
        Some(())
    }
}

#[cfg(test)]
mod component_index_tests {
    use super::*;
    #[test]
    fn replacement_and_removal_reconcile_raw_and_typed_owners() {
        let mut w = World::default();
        let a = w.spawn(Entity::default());
        let b = w.spawn(Entity::default());
        w.set_typed_component(a, "shared", 1u32);
        w.set_setting(b, "shared", 2.into());
        assert_eq!(w.entities.component_owners("shared"), [a, b]);
        let replacement = Entity {
            components: [
                ("shared".into(), 3.into()),
                ("plugin.new".into(), true.into()),
            ]
            .into(),
            ..Default::default()
        };
        w.entities.insert(a, replacement);
        assert_eq!(w.entities.component_owners("shared"), [a, b]);
        assert_eq!(w.entities.component_owners("plugin.new"), [a]);
        w.entities.remove(&a);
        assert_eq!(w.entities.component_owners("shared"), [b]);
        assert!(w.entities.component_owners("plugin.new").is_empty());
    }
    #[test]
    fn owner_index_tracks_membership_for_sparse_and_unrestricted_edits() {
        let mut w = World::default();
        let a = w.spawn(Entity::default());
        let b = w.spawn(Entity::default());
        assert!(w.first_raw_component("type").is_none());
        w.set_setting(b, "type", 1.into());
        w.set_setting(a, "type", 2.into());
        assert_eq!(w.entities.component_owners("type"), [a, b]);
        w.set_setting(a, "type", 3.into());
        assert_eq!(w.first_raw_component("type"), Some((a, &Value::from(3))));
        w.entities.get_mut(&a).unwrap().components.remove("type");
        assert_eq!(w.entities.component_owners("type"), [b]);
        let mut copy = w.clone();
        copy.entities.remove(&b);
        assert!(copy.entities.component_owners("type").is_empty());
        for e in w.entities.values_mut() {
            e.components.insert("type".into(), true.into());
        }
        assert_eq!(w.entities.component_owners("type"), [a, b]);
        w.entities.retain(|&id, _| id == a);
        assert_eq!(w.entities.component_owners("type"), [a]);
        w.entities.insert(a, Entity::default());
        assert!(w.first_raw_component("type").is_none());
    }
    #[test]
    fn regional_placement_ids_do_not_force_global_spawns_into_incarnations() {
        let mut w = World::default();
        w.entities
            .insert_in_region(regions::FIRST + 42, Entity::default(), Some([1, 2]));
        assert!(w.entities.incarnations.is_empty());
        let g1 = w.spawn(Entity::default());
        let g2 = w.spawn(Entity::default());
        assert!(g1 < regions::FIRST && g2 < regions::FIRST);
        assert!(
            w.entities.incarnations.is_empty(),
            "global spawns after regional activation must not populate incarnations"
        );
        // Reusing a lower regional id still increments incarnation as expected.
        w.entities
            .insert_in_region(regions::FIRST + 1, Entity::default(), Some([1, 2]));
        assert!(w.entities.incarnations.contains_key(&(regions::FIRST + 1)));
    }
}
