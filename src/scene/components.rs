use super::pool::EntityWithPool;
use super::*;
use serde::{Serializer, de::DeserializeOwned};
use std::borrow::Cow;

impl World {
    pub(crate) fn binding_changed(&mut self, key: &'static str) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        self.binding_edits
            .insert(key, NEXT.fetch_add(1, Ordering::Relaxed));
    }

    pub fn raw_component(&self, id: Id, key: &str) -> Option<&Value> {
        if let Ok(Some(v)) = self.entities.pool.raw_json(key, id) {
            return Some(v);
        }
        self.entities.get(&id)?.components.get(key)
    }

    /// Systems can bind before the first interactive placement enters simulation range.
    pub(crate) fn can_spawn_component(&self, key: &str) -> bool {
        !self.entities.component_owners(key).is_empty()
            || self
                .regions
                .as_ref()
                .is_some_and(|index| index.can_spawn_component(key))
            || self.region_changes.contains_component(key)
    }

    /// First entity (in stable ID order) carrying this serialized extension key.
    pub fn first_raw_component(&self, key: &str) -> Option<(Id, &Value)> {
        let &id = self.entities.component_owners(key).first()?;
        Some((id, self.raw_component(id, key)?))
    }

    pub(crate) fn typed_component<T: Clone + DeserializeOwned + 'static>(
        &self,
        id: Id,
        key: &'static str,
    ) -> Result<Option<Cow<'_, T>>> {
        if let Some(arc) = self.entities.pool.get_arc::<T>(key, id)? {
            return Ok(Some(Cow::Borrowed(arc.as_ref())));
        }
        match self.entities.get(&id) {
            Some(row) => row.components.read_raw(key),
            None => Ok(None),
        }
    }

    pub(crate) fn set_typed_component<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        id: Id,
        key: &'static str,
        value: T,
    ) {
        assert!(
            self.set_typed_if_present(id, key, value, true),
            "missing component entity"
        );
    }

    pub(crate) fn remove_typed_component(&mut self, id: Id, key: &'static str) {
        self.entities.remove_extension(id, key);
        self.binding_changed(key);
    }

    pub(crate) fn binding_version(&self, key: &'static str) -> u64 {
        self.binding_edits.get(key).copied().unwrap_or(0)
    }

    /// Dynamic writes preserve the binding version; introducing a key still invalidates membership.
    pub(crate) fn set_typed_if_present<T: Clone + Serialize + Send + Sync + 'static>(
        &mut self,
        id: Id,
        key: &'static str,
        value: T,
        changes_binding: bool,
    ) -> bool {
        if !self.entities.rows.contains_key(&id) {
            return false;
        }
        let mut had_raw = false;
        if self
            .entities
            .rows
            .get(&id)
            .is_some_and(|r| r.components.contains_key(key))
            && let Some(row) = Arc::make_mut(&mut self.entities.rows).get_mut(&id)
        {
            had_raw = row.components.discard(key);
        }
        if had_raw {
            self.entities.clear_raw_owners();
        }
        let rows = Arc::make_mut(&mut self.entities.rows);
        let existed = self
            .entities
            .pool
            .column_mut::<T>(key, rows)
            .upsert_in_place(id, value);
        if !existed {
            self.entities.clear_mixed_owners();
        }
        let write = if existed || had_raw {
            self.entities.mark_dirty(id);
            super::changes::Write::TypedValue(key)
        } else {
            self.entities.sync_signature(id);
            self.entities.mark_dirty(id);
            super::changes::Write::TypedMembership(key)
        };
        self.entities.record_write(id, write);
        if changes_binding {
            self.binding_changed(key);
        }
        true
    }

    pub(crate) fn hydrate_components<
        T: Clone + DeserializeOwned + Serialize + Send + Sync + 'static,
    >(
        &mut self,
        key: &'static str,
    ) -> Result<()> {
        let decoded = self
            .entities
            .component_owners(key)
            .iter()
            .copied()
            .filter(|&id| !self.entities.pool.contains(key, id))
            .map(|id| {
                Ok((
                    id,
                    self.entities[&id]
                        .components
                        .read_raw::<T>(key)?
                        .context("missing extension owner")?
                        .into_owned(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        for (id, value) in decoded {
            self.set_typed_component(id, key, value);
        }
        Ok(())
    }
}

impl Serialize for World {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.serialize_with_clocks(&self.clocks, self.regions.as_deref(), serializer)
    }
}
impl World {
    pub(super) fn serialize_with_clocks<S: Serializer>(
        &self,
        clocks: &BTreeMap<String, super::ClockCheckpoint>,
        regions: Option<&super::regions::WorldIndex>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        struct SavedRows<'a>(&'a World);
        impl Serialize for SavedRows<'_> {
            fn serialize<S: Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                let pool = &self.0.entities.pool;
                let mut rows: Vec<_> = self
                    .0
                    .entities
                    .iter()
                    .filter(|(id, _)| {
                        **id < super::regions::FIRST
                            || (!self.0.region_owned_row(**id)
                                && !self.0.partition.visual_rows.contains(id))
                    })
                    .collect();
                rows.sort_unstable_by_key(|&(&id, _)| id);
                serializer.collect_map(
                    rows.into_iter()
                        .map(|(&id, entity)| (id, EntityWithPool { id, entity, pool })),
                )
            }
        }
        #[derive(Serialize)]
        struct Document<'a> {
            version: u32,
            time_seconds: f64,
            #[serde(skip_serializing_if = "BTreeMap::is_empty")]
            clocks: &'a BTreeMap<String, super::ClockCheckpoint>,
            #[serde(skip_serializing_if = "Option::is_none")]
            control_target: Option<Option<Id>>,
            entities: SavedRows<'a>,
            #[serde(skip_serializing_if = "Option::is_none")]
            regions: Option<&'a super::regions::WorldIndex>,
            region_origin: [i64; 2],
            #[serde(skip_serializing_if = "std::collections::BTreeSet::is_empty")]
            region_dirty_cells: &'a std::collections::BTreeSet<[i64; 2]>,
            #[serde(skip_serializing_if = "super::regions::Changes::is_empty")]
            region_changes: super::regions::Changes,
        }
        Document {
            version: self.version,
            time_seconds: self.time_seconds,
            clocks,
            control_target: self.control_selection(),
            entities: SavedRows(self),
            regions,
            region_origin: self.region_origin,
            region_dirty_cells: &self.region_dirty_cells,
            region_changes: self
                .saved_region_changes()
                .map_err(serde::ser::Error::custom)?,
        }
        .serialize(serializer)
    }
}
