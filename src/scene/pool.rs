//! CoW TypeId-checked dense sparse-set component columns with lazy JSON projection.
use super::{ComponentSet, Entity, Id};
use anyhow::{Result, bail};
use serde::{Serialize, Serializer, ser::SerializeMap};
use serde_json::Value;
use std::{
    any::{Any, TypeId},
    collections::{BTreeMap, HashMap},
    sync::{Arc, OnceLock},
};

type CachedJson = OnceLock<std::result::Result<Box<Value>, String>>;

pub(crate) struct TypedColumn<T> {
    dense_ids: Vec<Id>,
    dense_values: Vec<Arc<T>>,
    sparse: super::IdMap<usize>,
    sorted_ids: OnceLock<Vec<Id>>,
    json_cache: OnceLock<Vec<CachedJson>>,
}

impl<T> Default for TypedColumn<T> {
    fn default() -> Self {
        Self {
            dense_ids: Vec::new(),
            dense_values: Vec::new(),
            sparse: Default::default(),
            sorted_ids: OnceLock::new(),
            json_cache: OnceLock::new(),
        }
    }
}

impl<T> Clone for TypedColumn<T> {
    fn clone(&self) -> Self {
        Self {
            dense_ids: self.dense_ids.clone(),
            dense_values: self.dense_values.clone(),
            sparse: self.sparse.clone(),
            sorted_ids: OnceLock::new(),
            json_cache: OnceLock::new(),
        }
    }
}

impl<T> TypedColumn<T> {
    pub fn ids(&self) -> &[Id] {
        self.sorted_ids.get_or_init(|| {
            let mut ids = self.dense_ids.clone();
            ids.sort_unstable();
            ids
        })
    }

    pub fn is_empty(&self) -> bool {
        self.dense_ids.is_empty()
    }

    pub fn contains(&self, id: Id) -> bool {
        self.sparse.contains_key(&id)
    }

    pub fn get_arc(&self, id: Id) -> Option<&Arc<T>> {
        self.sparse.get(&id).map(|&idx| &self.dense_values[idx])
    }
}

impl<T: Clone> TypedColumn<T> {
    /// Update an already-present entity in place via `Arc::make_mut` without touching `EntityRows`.
    #[inline]
    pub(crate) fn upsert_existing_in_place(
        &mut self,
        id: Id,
        value: T,
    ) -> std::result::Result<(), T> {
        let Some(&idx) = self.sparse.get(&id) else {
            return Err(value);
        };
        *Arc::make_mut(&mut self.dense_values[idx]) = value;
        if let Some(slots) = self.json_cache.get_mut()
            && let Some(slot) = slots.get_mut(idx)
        {
            slot.take();
        }
        Ok(())
    }

    /// Update in place via `Arc::make_mut` when `id` exists (zero heap alloc in steady state).
    /// Returns `true` if `id` already existed, `false` if newly inserted.
    pub(crate) fn upsert_in_place(&mut self, id: Id, value: T) -> bool {
        if let Some(&idx) = self.sparse.get(&id) {
            *Arc::make_mut(&mut self.dense_values[idx]) = value;
            if let Some(slots) = self.json_cache.get_mut()
                && let Some(slot) = slots.get_mut(idx)
            {
                slot.take();
            }
            true
        } else {
            self.insert_arc_new(id, Arc::new(value));
            false
        }
    }
}

impl<T> TypedColumn<T> {
    /// Update an already-present entity's `Arc<T>` without touching `EntityRows`.
    /// Returns `Ok(prior_arc)` when `id` was already stored in this typed column, or `Err(value)`
    /// when `id` is not yet present in the column.
    #[inline]
    pub(crate) fn upsert_existing_capturing(
        &mut self,
        id: Id,
        value: T,
    ) -> std::result::Result<Arc<T>, T> {
        let Some(&idx) = self.sparse.get(&id) else {
            return Err(value);
        };
        let old = std::mem::replace(&mut self.dense_values[idx], Arc::new(value));
        if let Some(slots) = self.json_cache.get_mut()
            && let Some(slot) = slots.get_mut(idx)
        {
            slot.take();
        }
        Ok(old)
    }

    /// Swap `Arc<T>` and return the previous `Arc<T>` for zero-clone substep undo capture.
    pub(crate) fn upsert_capturing(&mut self, id: Id, value: T) -> Option<Arc<T>> {
        if let Some(&idx) = self.sparse.get(&id) {
            let old = std::mem::replace(&mut self.dense_values[idx], Arc::new(value));
            if let Some(slots) = self.json_cache.get_mut()
                && let Some(slot) = slots.get_mut(idx)
            {
                slot.take();
            }
            Some(old)
        } else {
            self.insert_arc_new(id, Arc::new(value));
            None
        }
    }

    pub(crate) fn restore_arc(&mut self, id: Id, arc: Arc<T>) {
        if let Some(&idx) = self.sparse.get(&id) {
            self.dense_values[idx] = arc;
            if let Some(slots) = self.json_cache.get_mut()
                && let Some(slot) = slots.get_mut(idx)
            {
                slot.take();
            }
        } else {
            self.insert_arc_new(id, arc);
        }
    }

    fn insert_arc_new(&mut self, id: Id, arc: Arc<T>) {
        let idx = self.dense_ids.len();
        self.dense_ids.push(id);
        self.dense_values.push(arc);
        self.sparse.insert(id, idx);
        if let Some(slots) = self.json_cache.get_mut() {
            slots.push(OnceLock::new());
        }
        self.sorted_ids.take();
    }

    pub(crate) fn remove(&mut self, id: Id) -> Option<Arc<T>> {
        let idx = self.sparse.remove(&id)?;
        self.dense_ids.swap_remove(idx);
        let removed = self.dense_values.swap_remove(idx);
        if let Some(&moved) = self.dense_ids.get(idx) {
            *self.sparse.get_mut(&moved).unwrap() = idx;
        }
        if let Some(slots) = self.json_cache.get_mut() {
            slots.swap_remove(idx);
        }
        self.sorted_ids.take();
        Some(removed)
    }
}

impl<T: Serialize> TypedColumn<T> {
    fn json_at(&self, id: Id) -> Result<Option<&Value>> {
        let Some(&idx) = self.sparse.get(&id) else {
            return Ok(None);
        };
        let slots = self
            .json_cache
            .get_or_init(|| (0..self.dense_ids.len()).map(|_| OnceLock::new()).collect());
        slots[idx]
            .get_or_init(|| {
                serde_json::to_value(self.dense_values[idx].as_ref())
                    .map(Box::new)
                    .map_err(|e| e.to_string())
            })
            .as_deref()
            .map(Some)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
}

pub(crate) trait RestorableTyped: Send + Sync {
    fn restore(self: Box<Self>, pool: &mut TypedPool, rows: &mut super::EntityRows, id: Id);
}

struct RestorableEntry<T> {
    key: &'static str,
    value: Arc<T>,
}

impl<T: Clone + Serialize + Send + Sync + 'static> RestorableTyped for RestorableEntry<T> {
    fn restore(self: Box<Self>, pool: &mut TypedPool, rows: &mut super::EntityRows, id: Id) {
        if let Some(row) = rows.get_mut(&id) {
            row.components.remove(self.key);
        }
        pool.column_mut::<T>(self.key, rows)
            .restore_arc(id, self.value);
    }
}

trait ErasedColumn: Send + Sync {
    fn clone_box(&self) -> Box<dyn ErasedColumn>;
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn ids(&self) -> &[Id];
    fn contains(&self, id: Id) -> bool;
    fn raw_json(&self, id: Id) -> Result<Option<&Value>>;
    fn export_json(&self, id: Id) -> Result<Option<Value>>;
    fn remove_id(&mut self, id: Id) -> bool;
    fn remove_batch(&mut self, ids: &[Id]) -> usize;
    fn detach(&mut self, id: Id, key: &str, target: &mut ComponentSet) -> bool;
    fn take_restorable(&mut self, key: &'static str, id: Id) -> Option<Box<dyn RestorableTyped>>;
    fn demote_all(&mut self, key: &'static str, rows: &mut super::EntityRows);
}

struct ColumnHolder<T>(Arc<TypedColumn<T>>);

impl<T: Clone + Serialize + Send + Sync + 'static> ErasedColumn for ColumnHolder<T> {
    fn clone_box(&self) -> Box<dyn ErasedColumn> {
        Box::new(Self(self.0.clone()))
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn ids(&self) -> &[Id] {
        self.0.ids()
    }
    fn contains(&self, id: Id) -> bool {
        self.0.contains(id)
    }
    fn raw_json(&self, id: Id) -> Result<Option<&Value>> {
        self.0.json_at(id)
    }
    fn export_json(&self, id: Id) -> Result<Option<Value>> {
        if let Some(cached) = self.0.json_at(id)? {
            return Ok(Some(cached.clone()));
        }
        Ok(None)
    }
    fn remove_id(&mut self, id: Id) -> bool {
        if !self.0.contains(id) {
            return false;
        }
        Arc::make_mut(&mut self.0).remove(id).is_some()
    }
    fn remove_batch(&mut self, ids: &[Id]) -> usize {
        if self.0.is_empty() || !ids.iter().any(|&id| self.0.contains(id)) {
            return 0;
        }
        let col = Arc::make_mut(&mut self.0);
        let mut removed = 0;
        for &id in ids {
            if col.remove(id).is_some() {
                removed += 1;
            }
        }
        removed
    }
    fn detach(&mut self, id: Id, key: &str, target: &mut ComponentSet) -> bool {
        if !self.0.contains(id) {
            return false;
        }
        target.attach(key, Arc::make_mut(&mut self.0).remove(id).unwrap());
        true
    }
    fn take_restorable(&mut self, key: &'static str, id: Id) -> Option<Box<dyn RestorableTyped>> {
        if !self.0.contains(id) {
            return None;
        }
        let value = Arc::make_mut(&mut self.0).remove(id)?;
        Some(Box::new(RestorableEntry { key, value }))
    }
    fn demote_all(&mut self, key: &'static str, rows: &mut super::EntityRows) {
        if self.0.is_empty() {
            return;
        }
        let col = std::mem::take(Arc::make_mut(&mut self.0));
        for (id, arc) in col.dense_ids.into_iter().zip(col.dense_values) {
            if let Some(row) = rows.get_mut(&id) {
                row.components.attach(key, arc);
            }
        }
    }
}

struct ColumnSlot {
    key: &'static str,
    type_id: TypeId,
    col: Box<dyn ErasedColumn>,
}

impl Clone for ColumnSlot {
    fn clone(&self) -> Self {
        Self {
            key: self.key,
            type_id: self.type_id,
            col: self.col.clone_box(),
        }
    }
}

#[derive(Default, Clone)]
pub(crate) struct TypedPool {
    slots: Vec<ColumnSlot>,
    by_key: HashMap<&'static str, usize>,
}

impl TypedPool {
    pub fn get_arc<T: 'static>(&self, key: &str, id: Id) -> Result<Option<&Arc<T>>> {
        let Some(&slot_idx) = self.by_key.get(key) else {
            return Ok(None);
        };
        let slot = &self.slots[slot_idx];
        if slot.type_id != TypeId::of::<T>() {
            if slot.col.contains(id) {
                bail!("component type mismatch");
            }
            return Ok(None);
        }
        let holder = slot.col.as_any().downcast_ref::<ColumnHolder<T>>().unwrap();
        Ok(holder.0.get_arc(id))
    }

    /// Fast path: borrow an existing typed column of matching `TypeId` without touching `EntityRows`.
    pub(crate) fn column_mut_existing<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        key: &str,
    ) -> Option<&mut TypedColumn<T>> {
        let &slot_idx = self.by_key.get(key)?;
        if self.slots[slot_idx].type_id != TypeId::of::<T>() {
            return None;
        }
        let holder = self.slots[slot_idx]
            .col
            .as_any_mut()
            .downcast_mut::<ColumnHolder<T>>()?;
        Some(Arc::make_mut(&mut holder.0))
    }

    pub fn column_mut<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        key: &'static str,
        rows: &mut super::EntityRows,
    ) -> &mut TypedColumn<T> {
        let tid = TypeId::of::<T>();
        if let Some(&slot_idx) = self.by_key.get(key) {
            if self.slots[slot_idx].type_id != tid {
                self.slots[slot_idx].col.demote_all(key, rows);
                self.slots[slot_idx] = ColumnSlot {
                    key,
                    type_id: tid,
                    col: Box::new(ColumnHolder(Arc::new(TypedColumn::<T>::default()))),
                };
            }
            let holder = self.slots[slot_idx]
                .col
                .as_any_mut()
                .downcast_mut::<ColumnHolder<T>>()
                .unwrap();
            return Arc::make_mut(&mut holder.0);
        }
        let slot_idx = self.slots.len();
        self.slots.push(ColumnSlot {
            key,
            type_id: tid,
            col: Box::new(ColumnHolder(Arc::new(TypedColumn::<T>::default()))),
        });
        self.by_key.insert(key, slot_idx);
        let holder = self.slots[slot_idx]
            .col
            .as_any_mut()
            .downcast_mut::<ColumnHolder<T>>()
            .unwrap();
        Arc::make_mut(&mut holder.0)
    }

    pub fn owners(&self, key: &str) -> Option<&[Id]> {
        let &slot_idx = self.by_key.get(key)?;
        let ids = self.slots[slot_idx].col.ids();
        (!ids.is_empty()).then_some(ids)
    }

    pub fn contains(&self, key: &str, id: Id) -> bool {
        self.by_key
            .get(key)
            .is_some_and(|&idx| self.slots[idx].col.contains(id))
    }

    pub fn has_any_for_entity(&self, id: Id) -> bool {
        self.slots.iter().any(|s| s.col.contains(id))
    }

    pub fn entity_keys(&self, id: Id) -> impl Iterator<Item = &'static str> + '_ {
        self.slots
            .iter()
            .filter(move |s| s.col.contains(id))
            .map(|s| s.key)
    }

    pub fn raw_json(&self, key: &str, id: Id) -> Result<Option<&Value>> {
        let Some(&slot_idx) = self.by_key.get(key) else {
            return Ok(None);
        };
        self.slots[slot_idx].col.raw_json(id)
    }

    pub fn remove_id(&mut self, key: &str, id: Id) -> bool {
        let Some(&slot_idx) = self.by_key.get(key) else {
            return false;
        };
        self.slots[slot_idx].col.remove_id(id)
    }

    pub fn take_restorable(
        &mut self,
        key: &'static str,
        id: Id,
    ) -> Option<Box<dyn RestorableTyped>> {
        let &slot_idx = self.by_key.get(key)?;
        self.slots[slot_idx].col.take_restorable(key, id)
    }

    pub fn remove_entity_all(&mut self, id: Id) -> bool {
        let mut any = false;
        for slot in &mut self.slots {
            any |= slot.col.remove_id(id);
        }
        any
    }

    pub fn remove_batch(&mut self, ids: &[Id]) -> usize {
        if self.slots.is_empty() || ids.is_empty() {
            return 0;
        }
        let mut removed = 0;
        for slot in &mut self.slots {
            removed += slot.col.remove_batch(ids);
        }
        removed
    }

    pub fn demote_entity(&mut self, id: Id, components: &mut ComponentSet) -> bool {
        let mut any = false;
        for slot in &mut self.slots {
            any |= slot.col.detach(id, slot.key, components);
        }
        any
    }

    pub fn export_into(&self, id: Id, components: &mut ComponentSet) -> Result<()> {
        for slot in &self.slots {
            if let Some(val) = slot.col.export_json(id)? {
                components.insert(slot.key.to_owned(), val);
            }
        }
        Ok(())
    }

    pub fn demote_all(&mut self, rows: &mut super::EntityRows) {
        for slot in &mut self.slots {
            slot.col.demote_all(slot.key, rows);
        }
    }
}

pub(crate) struct EntityWithPool<'a> {
    pub id: Id,
    pub entity: &'a Entity,
    pub pool: &'a TypedPool,
}

impl Serialize for EntityWithPool<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        if !self.pool.has_any_for_entity(self.id) {
            return self.entity.serialize(serializer);
        }
        struct MergedComponents<'a> {
            id: Id,
            raw: &'a ComponentSet,
            pool: &'a TypedPool,
        }
        impl Serialize for MergedComponents<'_> {
            fn serialize<S: Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                let mut entries: BTreeMap<&str, &Value> = BTreeMap::new();
                for k in self.raw.keys() {
                    if let Some(v) = self.raw.get(k) {
                        entries.insert(k.as_str(), v);
                    }
                }
                for key in self.pool.entity_keys(self.id) {
                    let v = self
                        .pool
                        .raw_json(key, self.id)
                        .map_err(serde::ser::Error::custom)?;
                    if let Some(v) = v {
                        entries.insert(key, v);
                    }
                }
                let mut map = serializer.serialize_map(Some(entries.len()))?;
                for (k, v) in entries {
                    map.serialize_entry(k, v)?;
                }
                map.end()
            }
        }
        self.entity.serialize_with_components(
            MergedComponents {
                id: self.id,
                raw: &self.entity.components,
                pool: self.pool,
            },
            serializer,
        )
    }
}
