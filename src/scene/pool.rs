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
    dense_values: Vec<T>,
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

impl<T: Clone> Clone for TypedColumn<T> {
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

    pub fn len(&self) -> usize {
        self.dense_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dense_ids.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (Id, &T)> + '_ {
        self.dense_ids.iter().copied().zip(self.dense_values.iter())
    }

    pub fn contains(&self, id: Id) -> bool {
        self.sparse.contains_key(&id)
    }

    pub fn get(&self, id: Id) -> Option<&T> {
        self.sparse.get(&id).map(|&idx| &self.dense_values[idx])
    }

    /// Update an already-present entity inline without touching `EntityRows` or allocating.
    #[inline]
    pub(crate) fn upsert_existing_in_place(
        &mut self,
        id: Id,
        value: T,
    ) -> std::result::Result<(), T> {
        let Some(&idx) = self.sparse.get(&id) else {
            return Err(value);
        };
        self.dense_values[idx] = value;
        if let Some(slots) = self.json_cache.get_mut()
            && let Some(slot) = slots.get_mut(idx)
        {
            slot.take();
        }
        Ok(())
    }

    /// Update inline when `id` exists (zero heap alloc in steady state).
    /// Returns `true` if `id` already existed, `false` if newly inserted.
    pub(crate) fn upsert_in_place(&mut self, id: Id, value: T) -> bool {
        if let Some(&idx) = self.sparse.get(&id) {
            self.dense_values[idx] = value;
            if let Some(slots) = self.json_cache.get_mut()
                && let Some(slot) = slots.get_mut(idx)
            {
                slot.take();
            }
            true
        } else {
            self.insert_new(id, value);
            false
        }
    }

    /// Swap an already-present entity's value inline and return the previous value with zero alloc.
    /// Returns `Ok(prior)` when `id` was already stored in this typed column, or `Err(value)`
    /// when `id` is not yet present in the column.
    #[inline]
    pub(crate) fn upsert_existing_capturing(
        &mut self,
        id: Id,
        value: T,
    ) -> std::result::Result<T, T> {
        let Some(&idx) = self.sparse.get(&id) else {
            return Err(value);
        };
        let old = std::mem::replace(&mut self.dense_values[idx], value);
        if let Some(slots) = self.json_cache.get_mut()
            && let Some(slot) = slots.get_mut(idx)
        {
            slot.take();
        }
        Ok(old)
    }

    /// Swap value inline and return the previous value for zero-alloc substep undo capture.
    pub(crate) fn upsert_capturing(&mut self, id: Id, value: T) -> Option<T> {
        if let Some(&idx) = self.sparse.get(&id) {
            let old = std::mem::replace(&mut self.dense_values[idx], value);
            if let Some(slots) = self.json_cache.get_mut()
                && let Some(slot) = slots.get_mut(idx)
            {
                slot.take();
            }
            Some(old)
        } else {
            self.insert_new(id, value);
            None
        }
    }

    pub(crate) fn restore_value(&mut self, id: Id, value: T) {
        if let Some(&idx) = self.sparse.get(&id) {
            self.dense_values[idx] = value;
            if let Some(slots) = self.json_cache.get_mut()
                && let Some(slot) = slots.get_mut(idx)
            {
                slot.take();
            }
        } else {
            self.insert_new(id, value);
        }
    }

    fn insert_new(&mut self, id: Id, value: T) {
        let idx = self.dense_ids.len();
        self.dense_ids.push(id);
        self.dense_values.push(value);
        self.sparse.insert(id, idx);
        if let Some(slots) = self.json_cache.get_mut() {
            slots.push(OnceLock::new());
        }
        self.sorted_ids.take();
    }

    pub(crate) fn remove(&mut self, id: Id) -> Option<T> {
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
                serde_json::to_value(&self.dense_values[idx])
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
    value: T,
}

impl<T: Clone + Serialize + Send + Sync + 'static> RestorableTyped for RestorableEntry<T> {
    fn restore(self: Box<Self>, pool: &mut TypedPool, rows: &mut super::EntityRows, id: Id) {
        if let Some(row) = rows.get_mut(&id) {
            row.components.remove(self.key);
        }
        pool.restore_value::<T>(self.key, rows, id, self.value);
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
        target.attach(
            key,
            Arc::new(Arc::make_mut(&mut self.0).remove(id).unwrap()),
        );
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
        for (id, value) in col.dense_ids.into_iter().zip(col.dense_values) {
            if let Some(row) = rows.get_mut(&id) {
                row.components.attach(key, Arc::new(value));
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
    /// Per-entity active slot bitmask for slots `0..64`, giving O(1) presence checks and
    /// O(popcount) iteration/demotion/removal instead of scanning all registered columns.
    entity_masks: super::IdMap<u64>,
    /// Overflow active slot indices for entities occupying any column slot `>= 64`.
    entity_overflow: super::IdMap<Vec<usize>>,
}

impl TypedPool {
    #[inline]
    fn mark_present(&mut self, id: Id, slot_idx: usize) {
        if slot_idx < 64 {
            *self.entity_masks.entry(id).or_insert(0) |= 1u64 << slot_idx;
        } else {
            let list = self.entity_overflow.entry(id).or_default();
            if !list.contains(&slot_idx) {
                list.push(slot_idx);
            }
        }
    }

    #[inline]
    fn mark_absent(&mut self, id: Id, slot_idx: usize) {
        if slot_idx < 64 {
            if let Some(mask) = self.entity_masks.get_mut(&id) {
                *mask &= !(1u64 << slot_idx);
                if *mask == 0 {
                    self.entity_masks.remove(&id);
                }
            }
        } else if let Some(list) = self.entity_overflow.get_mut(&id) {
            if let Some(pos) = list.iter().position(|&idx| idx == slot_idx) {
                list.swap_remove(pos);
            }
            if list.is_empty() {
                self.entity_overflow.remove(&id);
            }
        }
    }

    fn clear_slot_from_masks(&mut self, slot_idx: usize) {
        if slot_idx < 64 {
            let bit = 1u64 << slot_idx;
            self.entity_masks.retain(|_, mask| {
                *mask &= !bit;
                *mask != 0
            });
        } else {
            self.entity_overflow.retain(|_, list| {
                if let Some(pos) = list.iter().position(|&idx| idx == slot_idx) {
                    list.swap_remove(pos);
                }
                !list.is_empty()
            });
        }
    }

    fn active_slots(&self, id: Id) -> Vec<usize> {
        let mut out = Vec::new();
        if let Some(&mask) = self.entity_masks.get(&id) {
            let mut bits = mask;
            while bits != 0 {
                let idx = bits.trailing_zeros() as usize;
                out.push(idx);
                bits &= bits - 1;
            }
        }
        if let Some(extra) = self.entity_overflow.get(&id) {
            out.extend_from_slice(extra);
        }
        out
    }

    pub fn get<T: 'static>(&self, key: &str, id: Id) -> Result<Option<&T>> {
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
        Ok(holder.0.get(id))
    }

    pub(crate) fn column<T: 'static>(&self, key: &str) -> Result<Option<&TypedColumn<T>>> {
        let Some(&slot_idx) = self.by_key.get(key) else {
            return Ok(None);
        };
        let slot = &self.slots[slot_idx];
        if slot.type_id != TypeId::of::<T>() {
            if !slot.col.ids().is_empty() {
                bail!("component type mismatch for key `{key}`");
            }
            return Ok(None);
        }
        Ok(slot
            .col
            .as_any()
            .downcast_ref::<ColumnHolder<T>>()
            .map(|h| h.0.as_ref()))
    }

    /// Fast path: borrow an existing typed column of matching `TypeId` without touching `EntityRows`.
    /// Callers must only mutate values of already-present entities (no membership changes).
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

    fn ensure_slot<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        key: &'static str,
        rows: &mut super::EntityRows,
    ) -> usize {
        let tid = TypeId::of::<T>();
        if let Some(&slot_idx) = self.by_key.get(key) {
            if self.slots[slot_idx].type_id != tid {
                self.slots[slot_idx].col.demote_all(key, rows);
                self.clear_slot_from_masks(slot_idx);
                self.slots[slot_idx] = ColumnSlot {
                    key,
                    type_id: tid,
                    col: Box::new(ColumnHolder(Arc::new(TypedColumn::<T>::default()))),
                };
            }
            return slot_idx;
        }
        let slot_idx = self.slots.len();
        self.slots.push(ColumnSlot {
            key,
            type_id: tid,
            col: Box::new(ColumnHolder(Arc::new(TypedColumn::<T>::default()))),
        });
        self.by_key.insert(key, slot_idx);
        slot_idx
    }

    pub(crate) fn upsert_in_place<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        key: &'static str,
        rows: &mut super::EntityRows,
        id: Id,
        value: T,
    ) -> bool {
        let slot_idx = self.ensure_slot::<T>(key, rows);
        let holder = self.slots[slot_idx]
            .col
            .as_any_mut()
            .downcast_mut::<ColumnHolder<T>>()
            .unwrap();
        let existed = Arc::make_mut(&mut holder.0).upsert_in_place(id, value);
        if !existed {
            self.mark_present(id, slot_idx);
        }
        existed
    }

    pub(crate) fn upsert_capturing<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        key: &'static str,
        rows: &mut super::EntityRows,
        id: Id,
        value: T,
    ) -> Option<T> {
        let slot_idx = self.ensure_slot::<T>(key, rows);
        let holder = self.slots[slot_idx]
            .col
            .as_any_mut()
            .downcast_mut::<ColumnHolder<T>>()
            .unwrap();
        let prior = Arc::make_mut(&mut holder.0).upsert_capturing(id, value);
        if prior.is_none() {
            self.mark_present(id, slot_idx);
        }
        prior
    }

    pub(crate) fn restore_value<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        key: &'static str,
        rows: &mut super::EntityRows,
        id: Id,
        value: T,
    ) -> bool {
        let slot_idx = self.ensure_slot::<T>(key, rows);
        let holder = self.slots[slot_idx]
            .col
            .as_any_mut()
            .downcast_mut::<ColumnHolder<T>>()
            .unwrap();
        let col = Arc::make_mut(&mut holder.0);
        let existed = col.contains(id);
        col.restore_value(id, value);
        if !existed {
            self.mark_present(id, slot_idx);
        }
        existed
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
        self.entity_masks.get(&id).is_some_and(|&m| m != 0)
            || self
                .entity_overflow
                .get(&id)
                .is_some_and(|list| !list.is_empty())
    }

    pub fn entity_keys(&self, id: Id) -> impl Iterator<Item = &'static str> + '_ {
        let mut mask = self.entity_masks.get(&id).copied().unwrap_or(0);
        let low = std::iter::from_fn(move || {
            if mask == 0 {
                return None;
            }
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            Some(self.slots[idx].key)
        });
        let high = self
            .entity_overflow
            .get(&id)
            .into_iter()
            .flat_map(|list| list.iter().map(|&idx| self.slots[idx].key));
        low.chain(high)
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
        let removed = self.slots[slot_idx].col.remove_id(id);
        if removed {
            self.mark_absent(id, slot_idx);
        }
        removed
    }

    pub fn take_restorable(
        &mut self,
        key: &'static str,
        id: Id,
    ) -> Option<Box<dyn RestorableTyped>> {
        let &slot_idx = self.by_key.get(key)?;
        let out = self.slots[slot_idx].col.take_restorable(key, id);
        if out.is_some() {
            self.mark_absent(id, slot_idx);
        }
        out
    }

    pub fn remove_entity_all(&mut self, id: Id) -> bool {
        let active = self.active_slots(id);
        if active.is_empty() {
            return false;
        }
        let mut any = false;
        for slot_idx in active {
            any |= self.slots[slot_idx].col.remove_id(id);
        }
        self.entity_masks.remove(&id);
        self.entity_overflow.remove(&id);
        any
    }

    pub fn remove_batch(&mut self, ids: &[Id]) -> usize {
        if self.slots.is_empty() || ids.is_empty() {
            return 0;
        }
        let mut removed = 0;
        for (slot_idx, slot) in self.slots.iter_mut().enumerate() {
            let count = slot.col.remove_batch(ids);
            if count > 0 {
                removed += count;
                for &id in ids {
                    if slot_idx < 64 {
                        if let Some(mask) = self.entity_masks.get_mut(&id) {
                            *mask &= !(1u64 << slot_idx);
                            if *mask == 0 {
                                self.entity_masks.remove(&id);
                            }
                        }
                    } else if let Some(list) = self.entity_overflow.get_mut(&id) {
                        if let Some(pos) = list.iter().position(|&idx| idx == slot_idx) {
                            list.swap_remove(pos);
                        }
                        if list.is_empty() {
                            self.entity_overflow.remove(&id);
                        }
                    }
                }
            }
        }
        removed
    }

    pub fn demote_entity(&mut self, id: Id, components: &mut ComponentSet) -> bool {
        let active = self.active_slots(id);
        if active.is_empty() {
            return false;
        }
        let mut any = false;
        for slot_idx in active {
            let slot = &mut self.slots[slot_idx];
            any |= slot.col.detach(id, slot.key, components);
        }
        self.entity_masks.remove(&id);
        self.entity_overflow.remove(&id);
        any
    }

    pub fn export_into(&self, id: Id, components: &mut ComponentSet) -> Result<()> {
        for slot_idx in self.active_slots(id) {
            let slot = &self.slots[slot_idx];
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
        self.entity_masks.clear();
        self.entity_overflow.clear();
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Entity, MaterialDefinition, Skin, Texture, World};

    #[test]
    fn typed_pool_bitmask_and_dense_queries_track_membership_and_overflow() -> Result<()> {
        let mut world = World::default();
        let a = world.spawn(Entity::default());
        let b = world.spawn(Entity::default());
        let c = world.spawn(Entity::default());

        assert!(!world.entities.pool.has_any_for_entity(a));
        world.set_typed_component(a, "test.vel", 1.5f32);
        world.set_typed_component(b, "test.vel", 2.5f32);
        world.set_typed_component(b, "test.mass", 10u32);
        world.set_typed_component(c, "test.mass", 20u32);

        assert!(world.entities.pool.has_any_for_entity(a));
        let keys_b: Vec<_> = world.entities.pool.entity_keys(b).collect();
        assert_eq!(keys_b, vec!["test.vel", "test.mass"]);

        let mut vels: Vec<_> = world.query_typed::<f32>("test.vel")?.collect();
        vels.sort_by_key(|(id, _)| *id);
        assert_eq!(vels, vec![(a, &1.5f32), (b, &2.5f32)]);

        let joined: Vec<_> = world
            .query_typed_pair::<f32, u32>("test.vel", "test.mass")?
            .collect();
        assert_eq!(joined, vec![(b, &2.5f32, &10u32)]);

        // Exercise >64 column overflow bitmask path cleanly.
        let mut overflow_keys = Vec::new();
        for i in 0..68 {
            let key: &'static str = Box::leak(format!("test.overflow.{i}").into_boxed_str());
            overflow_keys.push(key);
            world.set_typed_component(a, key, i as u32);
        }
        assert_eq!(world.entities.pool.entity_keys(a).count(), 69);
        world.remove_typed_component(a, overflow_keys[67]);
        assert_eq!(world.entities.pool.entity_keys(a).count(), 68);
        world.entities.remove(&a);
        assert!(!world.entities.pool.has_any_for_entity(a));
        Ok(())
    }

    #[test]
    fn world_resolve_handles_all_pooled_asset_namespaces() -> Result<()> {
        use crate::scene::assets::{TypedAssetPayload, WorldAssets};
        let mut world = World::default();
        let joint = world.spawn(Entity::default());

        let mesh_h = WorldAssets::acquire_typed(
            world.assets_mut(),
            &[1; 32],
            &TypedAssetPayload::Mesh(Arc::new(crate::scene::Mesh {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                normals: vec![[0., 0., 1.]; 3],
                indices: vec![0, 1, 2],
                ..Default::default()
            })),
        )
        .0;
        let tex_h = WorldAssets::acquire_typed(
            world.assets_mut(),
            &[2; 32],
            &TypedAssetPayload::Texture(Arc::new(Texture {
                width: 1,
                height: 1,
                rgba: vec![255; 4],
            })),
        )
        .0;
        let mat_h = WorldAssets::acquire_typed(
            world.assets_mut(),
            &[3; 32],
            &TypedAssetPayload::Material(Arc::new(MaterialDefinition {
                texture: Some(tex_h.entity_id()),
                ..Default::default()
            })),
        )
        .0;
        let skin_h = WorldAssets::acquire_typed(
            world.assets_mut(),
            &[4; 32],
            &TypedAssetPayload::Skin(Arc::new(Skin {
                joints: vec![joint],
                inverse_bind: vec![glam::Mat4::IDENTITY],
            })),
        )
        .0;
        let anim_h = WorldAssets::acquire_typed(
            world.assets_mut(),
            &[5; 32],
            &TypedAssetPayload::Animation(Arc::new(Vec::new())),
        )
        .0;

        assert!(world.resolve_mesh(mesh_h.entity_id()).is_some());
        assert!(world.resolve_texture(tex_h.entity_id()).is_some());
        assert!(world.resolve_material(mat_h.entity_id()).is_some());
        assert!(world.resolve_has_material(mat_h.entity_id()));
        assert!(world.resolve_skin(skin_h.entity_id()).is_some());
        assert!(world.resolve_animation(anim_h.entity_id()).is_some());

        let inst = world.spawn(Entity {
            instance: Some(crate::scene::Instance::new(
                mesh_h.entity_id(),
                Some(mat_h.entity_id()),
            )),
            skin_binding: Some(skin_h.entity_id()),
            ..Default::default()
        });
        assert!(world.entities.contains_key(&inst));
        world.validate()?;
        Ok(())
    }
}
