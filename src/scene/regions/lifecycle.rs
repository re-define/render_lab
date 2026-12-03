//! Simulation residency is independent of a placement's durable ID and its visual proxies.
use super::*;

/// Logical state of a placement in this world. In-flight reads and drawing a proxy do not create an entity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlacementState {
    /// Authored data can reconstruct the placement without a saved override.
    Authored,
    /// A simulation incarnation exists. Its local contact pages may still be arriving.
    Active { contact_ready: bool },
    /// Saved changes are indexed at the last world-space cell.
    Dormant { cell: [i64; 2] },
    /// An explicit deletion, preserved across late I/O, future visits and save/load.
    Destroyed,
}

pub(super) struct Activation {
    pub id: Id,
    pub prototype: u32,
    pub entity: Entity,
    pub original: Entity,
    pub shift: Vec3,
    pub fresh: bool,
}

impl World {
    /// Diagnostic lookup. A cold, unmodified ID requires a lookup in the on-disk object index.
    pub fn placement_state(&self, id: Id) -> Result<Option<PlacementState>> {
        let Some(index) = &self.regions else {
            return Ok(None);
        };
        if self.region_live.contains_key(&id) {
            return Ok(Some(if self.entities.contains_key(&id) {
                PlacementState::Active {
                    contact_ready: self.region_contact_ready(id),
                }
            } else {
                PlacementState::Destroyed
            }));
        }
        if let Some(saved) = self.region_changes.records.get(&id) {
            return Ok(Some(match saved {
                Some(delta) => PlacementState::Dormant {
                    cell: absolute(delta.origin, tile(delta.entity.local.w_axis.truncate())),
                },
                None => PlacementState::Destroyed,
            }));
        }
        Ok(index.object_cell(id)?.map(|_| PlacementState::Authored))
    }

    pub(super) fn activate_placement(
        &mut self,
        activation: Activation,
        index: &WorldIndex,
    ) -> Result<bool> {
        let Activation {
            id,
            prototype,
            entity,
            mut original,
            shift,
            fresh,
        } = activation;
        ensure!(
            !self.entities.contains_key(&id),
            "world placement ID collision"
        );
        let actor = index.is_actor(prototype);
        let (entity, root_template, members) =
            index.prepare_group(id, prototype, entity, original, self)?;
        original = root_template;
        let shape = contact_shape(&original)?;
        let has_spring = entity.components.contains_key(crate::physics::SPRING);
        self.entities.insert(id, entity);
        let mut originals = Vec::with_capacity(members.len());
        for (child, entity, baseline) in members {
            self.entities.insert(child, entity);
            originals.push((child, baseline));
        }
        // Finish fallible initialization with the full hierarchy present. On failure discard every row.
        if shift != Vec3::ZERO {
            let restored = (|| -> Result<()> {
                if actor || has_spring || !self.region_rebase_hooks.is_empty() {
                    self.rebase_root_components(id, shift)?;
                }
                let player = crate::animation::playback::rebase_placement_player(self, id, shift)?;
                if fresh
                    && (actor
                        || player
                        || has_spring
                        || self.entities.pool.has_any_for_entity(id)
                        || self.entities[&id].components != original.components)
                {
                    original = self
                        .entities
                        .export_entity(id)?
                        .context("missing regional entity")?;
                }
                for (child, baseline) in &mut originals {
                    if crate::animation::playback::rebase_placement_player(self, *child, shift)?
                        && fresh
                    {
                        *baseline = self
                            .entities
                            .export_entity(*child)?
                            .context("missing prefab child")?;
                    }
                }
                Ok(())
            })();
            if let Err(error) = restored {
                for (child, _) in originals.into_iter().rev() {
                    self.retire_row(child);
                }
                self.retire_row(id);
                return Err(error);
            }
        }
        if actor {
            self.set_actor_cell(
                id,
                Some(self.region_cell_at(self.entities[&id].local.w_axis.truncate())),
            );
        }
        for (child, _) in &originals {
            self.invalidate_region_bindings(*child);
        }
        self.invalidate_region_bindings(id);
        static NEXT_BIRTH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        self.region_live.insert(
            id,
            LiveRow {
                birth: NEXT_BIRTH.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                prototype,
                shape,
                original,
                members: originals,
            },
        );
        Ok(actor)
    }

    pub(super) fn hibernate_placement(&mut self, id: Id) -> Result<()> {
        if !self.entities.contains_key(&id) {
            return self.destroy_placement(id);
        }
        let live = self
            .region_live
            .get(&id)
            .context("missing live placement")?;
        // A serializer can reject a game component. Keep the live incarnation available for recovery.
        if let Some(value) = changed(id, live, self)? {
            Arc::make_mut(&mut self.region_changes).insert(id, value);
        } else if self.region_changes.records.contains_key(&id) {
            Arc::make_mut(&mut self.region_changes).remove(&id);
        }
        self.retire_placement(id);
        Ok(())
    }

    fn retire_placement(&mut self, id: Id) {
        if let Some(row) = self.region_live.remove(&id) {
            // A gameplay edit may already have removed the entity row.
            if !self.entities.contains_key(&id) {
                self.entities.touch_proxy(id);
            }
            for (child, _) in row.members.into_iter().rev() {
                self.retire_row(child);
            }
        }
        self.retire_row(id);
    }
    fn retire_row(&mut self, id: Id) {
        self.invalidate_region_bindings(id);
        self.set_actor_cell(id, None);
        self.region_blocked.remove(&id);
        if self.substep_history.contains_key(&id) {
            Arc::make_mut(&mut self.substep_history).remove(&id);
        }
        self.entities.remove(&id);
    }

    pub fn destroy_placement(&mut self, id: Id) -> Result<()> {
        if matches!(self.region_changes.records.get(&id), Some(None)) {
            return Ok(());
        }
        let index = self.regions.as_ref().context("no region directory")?;
        let cell = index.object_cell(id)?.context("unknown placement")?;
        if !index.coarse.is_empty() || !index.packages.is_empty() {
            if let Some(cell) = cell {
                self.region_dirty_cells.insert(cell);
            } else {
                self.region_dirty_cells.extend(
                    index
                        .regions
                        .iter()
                        .map(|p| p.tile)
                        .filter(|&tile| index.has_coarse(tile)),
                );
            }
        }
        self.retire_placement(id);
        Arc::make_mut(&mut self.region_changes).insert(id, None);
        Ok(())
    }
}
