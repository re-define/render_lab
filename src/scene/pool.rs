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
    sparse: HashMap<Id, usize>,
    json_cache: OnceLock<Vec<CachedJson>>,
}

impl<T> Default for TypedColumn<T> {
    fn default() -> Self {
        Self {
            dense_ids: Vec::new(),
            dense_values: Vec::new(),
            sparse: HashMap::new(),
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
            json_cache: OnceLock::new(),
        }
    }
}

impl<T> TypedColumn<T> {
    pub fn ids(&self) -> &[Id] {
        &self.dense_ids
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
        if self.dense_ids.last().is_none_or(|&last| id > last) {
            let idx = self.dense_ids.len();
            self.dense_ids.push(id);
            self.dense_values.push(arc);
            self.sparse.insert(id, idx);
        } else if let Err(idx) = self.dense_ids.binary_search(&id) {
            self.dense_ids.insert(idx, id);
            self.dense_values.insert(idx, arc);
            for (pos, &moved_id) in self.dense_ids[idx..].iter().enumerate() {
                self.sparse.insert(moved_id, idx + pos);
            }
        }
        self.json_cache.take();
    }

    pub(crate) fn remove(&mut self, id: Id) -> Option<Arc<T>> {
        let idx = self.sparse.remove(&id)?;
        self.dense_ids.remove(idx);
        let removed = self.dense_values.remove(idx);
        for (pos, &moved_id) in self.dense_ids[idx..].iter().enumerate() {
            self.sparse.insert(moved_id, idx + pos);
        }
        self.json_cache.take();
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
    fn restore(self: Box<Self>, pool: &mut TypedPool, rows: &mut BTreeMap<Id, Entity>, id: Id);
}

struct RestorableEntry<T> {
    key: &'static str,
    value: Arc<T>,
}

impl<T: Clone + Serialize + Send + Sync + 'static> RestorableTyped for RestorableEntry<T> {
    fn restore(self: Box<Self>, pool: &mut TypedPool, rows: &mut BTreeMap<Id, Entity>, id: Id) {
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
    fn remove_to_json(&mut self, id: Id) -> Option<Value>;
    fn take_restorable(&mut self, key: &'static str, id: Id) -> Option<Box<dyn RestorableTyped>>;
    fn demote_all(&mut self, key: &'static str, rows: &mut BTreeMap<Id, Entity>);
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
    fn remove_to_json(&mut self, id: Id) -> Option<Value> {
        if !self.0.contains(id) {
            return None;
        }
        let arc = Arc::make_mut(&mut self.0).remove(id)?;
        serde_json::to_value(arc.as_ref()).ok()
    }
    fn take_restorable(&mut self, key: &'static str, id: Id) -> Option<Box<dyn RestorableTyped>> {
        if !self.0.contains(id) {
            return None;
        }
        let value = Arc::make_mut(&mut self.0).remove(id)?;
        Some(Box::new(RestorableEntry { key, value }))
    }
    fn demote_all(&mut self, key: &'static str, rows: &mut BTreeMap<Id, Entity>) {
        if self.0.is_empty() {
            return;
        }
        let col = std::mem::take(Arc::make_mut(&mut self.0));
        for (id, arc) in col.dense_ids.into_iter().zip(col.dense_values) {
            if let Some(row) = rows.get_mut(&id)
                && let Ok(val) = serde_json::to_value(arc.as_ref())
            {
                row.components.insert(key.to_owned(), val);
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
        if !slot.col.contains(id) {
            return Ok(None);
        }
        if slot.type_id != TypeId::of::<T>() {
            bail!("component type mismatch");
        }
        let holder = slot.col.as_any().downcast_ref::<ColumnHolder<T>>().unwrap();
        Ok(holder.0.get_arc(id))
    }

    pub fn column_mut<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        key: &'static str,
        rows: &mut BTreeMap<Id, Entity>,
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

    pub fn demote_entity(&mut self, id: Id, components: &mut ComponentSet) -> bool {
        let mut any = false;
        for slot in &mut self.slots {
            if let Some(val) = slot.col.remove_to_json(id) {
                components.insert(slot.key.to_owned(), val);
                any = true;
            }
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

    pub fn demote_all(&mut self, rows: &mut BTreeMap<Id, Entity>) {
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
        #[derive(Serialize)]
        struct Projected<'a> {
            name: &'a str,
            parent: &'a Option<Id>,
            local: &'a glam::Mat4,
            instance: &'a Option<super::Instance>,
            mesh: &'a Option<Arc<super::Mesh>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            geometry_assets: &'a Option<Arc<super::GeometryAssets>>,
            texture: &'a Option<Arc<super::Texture>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            gaussian_payload: &'a Option<Arc<Vec<u8>>>,
            material: &'a Option<super::Material>,
            #[serde(skip_serializing_if = "Option::is_none")]
            light: &'a Option<super::Light>,
            skin: &'a Option<super::Skin>,
            skin_binding: &'a Option<Id>,
            animation: &'a Option<Arc<Vec<super::Track>>>,
            meshlets: &'a Option<Arc<Vec<super::Meshlet>>>,
            hierarchy: &'a Option<Arc<Vec<super::ClusterNode>>>,
            topology: &'a Option<Arc<Vec<super::Edge>>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            plant: &'a Option<Arc<super::PlantGeometry>>,
            components: MergedComponents<'a>,
        }
        let e = self.entity;
        Projected {
            name: &e.name,
            parent: &e.parent,
            local: &e.local,
            instance: &e.instance,
            mesh: &e.mesh,
            geometry_assets: &e.geometry_assets,
            texture: &e.texture,
            gaussian_payload: &e.gaussian_payload,
            material: &e.material,
            light: &e.light,
            skin: &e.skin,
            skin_binding: &e.skin_binding,
            animation: &e.animation,
            meshlets: &e.meshlets,
            hierarchy: &e.hierarchy,
            topology: &e.topology,
            plant: &e.plant,
            components: MergedComponents {
                id: self.id,
                raw: &e.components,
                pool: self.pool,
            },
        }
        .serialize(serializer)
    }
}
