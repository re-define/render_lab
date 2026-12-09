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
        if self.partition.live.contains_key(&id) {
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
        let cell = self.region_cell_at(entity.local.w_axis.truncate());
        let has_spring = entity.components.contains_key(crate::scene::keys::SPRING);
        self.entities.insert_in_region(id, entity, Some(cell));
        let mut originals = Vec::with_capacity(members.len());
        for (child, entity, baseline) in members {
            self.entities.insert_in_region(child, entity, Some(cell));
            originals.push((child, baseline));
        }
        // Finish fallible initialization with the full hierarchy present. On failure discard every row.
        if shift != Vec3::ZERO {
            let restored = (|| -> Result<()> {
                if actor || has_spring || !self.partition.rebase_hooks.is_empty() {
                    self.rebase_root_components(id, shift)?;
                }
                let player = crate::scene::hooks::run_default_placement_rebase(self, id, shift)?;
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
                    if crate::scene::hooks::run_default_placement_rebase(self, *child, shift)?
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
        if self.partition.track_stream_deltas {
            let mut ids = Vec::with_capacity(1 + originals.len());
            ids.push(id);
            ids.extend(originals.iter().map(|(child, _)| *child));
            self.partition
                .stream_deltas
                .push(RegionStreamDelta::Activated { cell, ids });
        }
        let live_group = crate::scene::StorageGroup {
            region: Some(cell),
            signature: 0,
        };
        static NEXT_BIRTH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        self.partition.live.insert_in(
            id,
            LiveRow {
                birth: NEXT_BIRTH.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                prototype,
                shape,
                original,
                members: originals,
            },
            live_group,
        );
        Ok(actor)
    }

    fn is_clean_leaf_chunk(&self, group_id: u32, chunk_idx: usize) -> bool {
        let Some((ids, rows)) = self.entities.rows.chunk_slice(group_id, chunk_idx) else {
            return false;
        };
        if !self.region_changes.records.is_empty()
            && ids
                .iter()
                .any(|id| self.region_changes.records.contains_key(id))
        {
            return false;
        }
        let pool = &self.entities.pool;
        let live = &self.partition.live;
        ids.iter().zip(rows).all(|(id, row)| {
            row.components.is_empty()
                && crate::scene::Entities::plain_leaf(row)
                && !pool.has_any_for_entity(*id)
                && live.get(id).is_some_and(|baseline| {
                    baseline.members.is_empty()
                        && baseline.original.components.is_empty()
                        && unchanged_fields(row, &baseline.original)
                })
        })
    }

    /// Stage one 16 KiB runtime chunk at a time (grouped by owning region and component signature).
    /// Clean whole chunks unlink in one batch; a failed checkpoint leaves that chunk live.
    pub(super) fn hibernate_placements(
        &mut self,
        ids: &[Id],
        start: Instant,
        time_budget: Duration,
    ) -> Result<usize> {
        let mut grouped = Vec::with_capacity(ids.len());
        let mut missing = Vec::new();
        for &id in ids {
            if let Some(meta) = self.entities.slot_meta(id) {
                grouped.push((meta.group_id, meta.chunk, id));
            } else {
                missing.push(id);
            }
        }
        grouped.sort_unstable_by_key(|&(group_id, chunk, _)| (group_id, chunk));

        let mut clean_chunks = Vec::new();
        let mut slow_slices = Vec::new();
        let mut clean_count = 0usize;
        // Visit higher chunk indices first so whole-chunk unlinks never shift lower indices.
        for slice in grouped
            .chunk_by(|a, b| a.0 == b.0 && a.1 == b.1)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
        {
            let group = slice[0].0;
            let chunk_idx = slice[0].1 as usize;
            let full_chunk = self
                .entities
                .rows
                .chunk_ids(group, chunk_idx)
                .is_some_and(|c| c.len() == slice.len());
            if full_chunk
                && (clean_count == 0 || start.elapsed() <= time_budget)
                && self.is_clean_leaf_chunk(group, chunk_idx)
            {
                clean_chunks.push((group, chunk_idx));
                clean_count += slice.len();
            } else {
                slow_slices.push(slice);
            }
        }

        let mut retired = 0usize;
        let mut live_retired = Vec::with_capacity(ids.len());
        if !clean_chunks.is_empty() {
            let removed = self.entities.discard_plain_chunks(&clean_chunks);
            let clear_extra = !self.partition.actor_owners.is_empty()
                || !self.partition.blocked.is_empty()
                || !self.substep_history.is_empty();
            for chunk in &removed {
                retired += chunk.ids.len();
                live_retired.extend_from_slice(&chunk.ids);
                if self.partition.track_stream_deltas && !chunk.ids.is_empty() {
                    self.partition
                        .stream_deltas
                        .push(RegionStreamDelta::Hibernated {
                            ids: chunk.ids.clone(),
                        });
                }
                if clear_extra {
                    for &id in &chunk.ids {
                        self.clear_row_state(id);
                    }
                }
            }
        }

        let mut slow_ids = Vec::new();
        for slice in slow_slices {
            slow_ids.extend(slice.iter().map(|&(_, _, id)| id));
        }
        let mut pending = slow_ids.as_slice();
        while !pending.is_empty() {
            if retired > 0 && start.elapsed() > time_budget {
                self.partition.live.discard_batch(&live_retired);
                return Ok(retired);
            }
            let mut edits = Vec::new();
            let mut count = 0;
            for &id in pending {
                if count > 0 && start.elapsed() > time_budget {
                    break;
                }
                let live = self
                    .partition
                    .live
                    .get(&id)
                    .context("missing live placement")?;
                match changed(id, live, self) {
                    Ok(Some(None)) => break,
                    Ok(Some(Some(saved))) => edits.push((id, Some(saved))),
                    Ok(None) if self.region_changes.records.contains_key(&id) => {
                        edits.push((id, None))
                    }
                    Ok(None) => {}
                    Err(err) => {
                        self.partition.live.discard_batch(&live_retired);
                        return Err(err);
                    }
                }
                count += 1;
            }
            if count == 0 {
                self.partition.live.discard_batch(&live_retired);
                live_retired.clear();
                self.destroy_placement(pending[0])?;
                count = 1;
            } else {
                for (id, saved) in edits {
                    let changes = Arc::make_mut(&mut self.region_changes);
                    if let Some(saved) = saved {
                        changes.insert(id, Some(saved));
                    } else {
                        changes.remove(&id);
                    }
                }
                let roots = &pending[..count];
                let children: Vec<_> = roots
                    .iter()
                    .flat_map(|id| {
                        self.partition.live[id]
                            .members
                            .iter()
                            .rev()
                            .map(|(child, _)| *child)
                    })
                    .collect();
                if self.partition.track_stream_deltas {
                    let mut ids = Vec::with_capacity(roots.len() + children.len());
                    ids.extend_from_slice(roots);
                    ids.extend_from_slice(&children);
                    if !ids.is_empty() {
                        self.partition
                            .stream_deltas
                            .push(RegionStreamDelta::Hibernated { ids });
                    }
                }
                for child in children {
                    self.retire_row(child);
                }
                for &id in roots {
                    self.unlink_row(id);
                }
                live_retired.extend_from_slice(roots);
                self.entities.discard_batch(roots);
            }
            retired += count;
            pending = &pending[count..];
        }
        self.partition.live.discard_batch(&live_retired);
        for id in missing {
            if retired > 0 && start.elapsed() > time_budget {
                return Ok(retired);
            }
            self.destroy_placement(id)?;
            retired += 1;
        }
        Ok(retired)
    }

    fn retire_row(&mut self, id: Id) {
        self.unlink_row(id);
        self.entities.remove(&id);
    }
    fn unlink_row(&mut self, id: Id) {
        self.invalidate_region_bindings(id);
        self.clear_row_state(id);
    }
    fn clear_row_state(&mut self, id: Id) {
        self.set_actor_cell(id, None);
        self.partition.blocked.remove(&id);
        if self.substep_history.contains_key(&id) {
            Arc::make_mut(&mut self.substep_history).remove(&id);
        }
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
        if self.partition.live.contains_key(&id) && !self.entities.contains_key(&id) {
            self.entities.touch_proxy(id);
        }
        let mut destroyed_ids = Vec::new();
        if self.partition.track_stream_deltas {
            destroyed_ids.push(id);
        }
        if let Some(row) = self.partition.live.remove(&id) {
            for (child, _) in row.members.into_iter().rev() {
                if self.partition.track_stream_deltas {
                    destroyed_ids.push(child);
                }
                self.retire_row(child);
            }
        }
        self.retire_row(id);
        if self.partition.track_stream_deltas && !destroyed_ids.is_empty() {
            self.partition
                .stream_deltas
                .push(RegionStreamDelta::Destroyed { ids: destroyed_ids });
        }
        Arc::make_mut(&mut self.region_changes).insert(id, None);
        Ok(())
    }
}

struct Candidates {
    pub required: Vec<(Id, [f32; 4])>,
    pub departing: Vec<Id>,
    pub spawn: Vec<Activation>,
    pub requested_activations: usize,
}
pub(super) struct Transitions {
    pub required: Vec<(Id, [f32; 4])>,
    pub just_activated: BTreeSet<Id>,
    pub activated: usize,
    pub hibernated: usize,
    pub deferred: usize,
}

impl Residency {
    pub(super) fn advance_placements(
        &self,
        world: &mut World,
        actors: &[Vec3],
        focus: &[Vec3],
        npc_pages: BTreeSet<usize>,
        stages: &mut ResidencyTimings,
        lap: &mut impl FnMut() -> u64,
    ) -> Result<Transitions> {
        let start = Instant::now();
        let Candidates {
            mut required,
            departing,
            spawn,
            requested_activations,
        } = self.activation_candidates(world, actors, focus, npc_pages)?;
        let row_limit = self.policy.rows_per_tick;
        let time_budget = Duration::from_millis(self.policy.row_budget_ms);
        stages.candidates = lap();
        let mut activated = 0;
        let mut just_activated = BTreeSet::new();
        for activation in spawn.into_iter().take(row_limit) {
            if activated > 0 && start.elapsed() > time_budget {
                break;
            }
            let id = activation.id;
            if world.activate_placement(activation, &self.index)? {
                just_activated.insert(id);
            }
            activated += 1;
        }
        stages.activate = lap();
        let requested_departures = departing.len();
        let hibernated = world.hibernate_placements(
            &departing[..row_limit.min(requested_departures)],
            start,
            time_budget,
        )?;
        stages.hibernate = lap();
        required.retain(|(id, _)| !world.partition.live.contains_key(id));
        Ok(Transitions {
            required,
            just_activated,
            activated,
            hibernated,
            deferred: (requested_activations - activated) + (requested_departures - hibernated),
        })
    }
    fn activation_candidates(
        &self,
        world: &World,
        actors: &[Vec3],
        focus: &[Vec3],
        npc_pages: BTreeSet<usize>,
    ) -> Result<Candidates> {
        let near = |model: Mat4, shape, r: f32| {
            let b = footprint(shape, model);
            actors.iter().any(|&a| intersects(b, a, r))
        };
        let keep = |model: Mat4, proto: u32, shape, r: f32| {
            if self.index.is_actor(proto) {
                let radius = self.policy.actor_radius + r - self.policy.activate_radius;
                focus
                    .iter()
                    .any(|&p| distance2(model.w_axis.truncate(), p) <= radius * radius)
            } else {
                near(model, shape, r)
            }
        };
        let mut required = Vec::new();
        let spawn_cap = self.policy.rows_per_tick;
        let mut departing = Vec::new();
        for (&id, live) in &world.partition.live {
            if world.entities.get(&id).is_none_or(|e| {
                !keep(
                    e.local,
                    live.prototype,
                    live.shape,
                    self.policy.retain_radius,
                )
            }) {
                departing.push(id);
            }
        }
        let mut spawn = Vec::new();
        let mut requested_activations = 0;
        let mut close = npc_pages;
        self.extend_contact_pages(&mut close, actors, self.policy.activate_radius);
        for i in close {
            let Some(rows) = self.pages.get(&i) else {
                continue;
            };
            for row in rows.iter() {
                let id = row.id();
                let model = row.model(self.origin);
                let local = self.catalog.descriptors[&i]
                    .local_templates
                    .get(&row.prototype);
                let prototype = self
                    .index
                    .shared(row.prototype)
                    .or_else(|| local.map(|p| &p.template))
                    .context("missing placement template")?;
                let shape = local
                    .map(|p| p.shape)
                    .or_else(|| self.shapes.get(&row.prototype).copied())
                    .flatten();
                if !prototype.interactive
                    || world.region_changes.records.contains_key(&id)
                    || !keep(model, row.prototype, shape, self.policy.activate_radius)
                {
                    continue;
                }
                if !regional_actor(prototype) || near(model, shape, self.policy.activate_radius) {
                    required.push((id, footprint(shape, model)));
                }
                if !world.partition.live.contains_key(&id) {
                    requested_activations += 1;
                    if spawn.len() == spawn_cap {
                        continue;
                    }
                    let mut e = prototype.entity.clone();
                    if let Some(field) = rows.fields.get(&row.prototype) {
                        e.components.insert(
                            crate::scene::keys::HEIGHTFIELD.into(),
                            serde_json::to_value(field)?,
                        );
                    }
                    let shift = e.local.w_axis.truncate() - model.w_axis.truncate();
                    e.local = model;
                    spawn.push(Activation {
                        id,
                        prototype: row.prototype,
                        entity: e.clone(),
                        original: e,
                        shift,
                        fresh: true,
                    });
                }
            }
        }
        let mut nearby =
            world
                .region_changes
                .near(actors, self.policy.activate_radius, self.origin);
        nearby.extend(
            world
                .region_changes
                .near(focus, self.policy.actor_radius, self.origin)
                .into_iter()
                .filter(|id| {
                    world.region_changes.records[id]
                        .as_ref()
                        .is_some_and(|d| self.index.is_actor(d.prototype))
                }),
        );
        for id in nearby {
            let Some(d) = &world.region_changes.records[&id] else {
                continue;
            };
            let shift = cell_offset(self.origin, d.origin);
            let rebase = Mat4::from_translation(-shift);
            let model = rebase * d.entity.local;
            let bounds = footprint(
                world.region_changes.shapes.get(&id).copied().flatten(),
                model,
            );
            let interactive = actors
                .iter()
                .any(|&a| intersects(bounds, a, self.policy.activate_radius));
            let wanted = if self.index.is_actor(d.prototype) {
                keep(
                    model,
                    d.prototype,
                    world.region_changes.shapes.get(&id).copied().flatten(),
                    self.policy.activate_radius,
                )
            } else {
                interactive
            };
            if world.partition.live.contains_key(&id) || !wanted {
                continue;
            }
            required.push((id, bounds));
            requested_activations += 1;
            if spawn.len() < spawn_cap {
                let mut original = d
                    .contact_original
                    .as_ref()
                    .or_else(|| self.index.shared(d.prototype).map(|p| &p.entity))
                    .context("missing original contact prototype")?
                    .clone();
                original.local = rebase * d.authored;
                let mut entity = d.entity.clone();
                entity.local = model;
                spawn.push(Activation {
                    id,
                    prototype: d.prototype,
                    entity,
                    original,
                    shift,
                    fresh: false,
                });
            }
        }

        Ok(Candidates {
            required,
            departing,
            spawn,
            requested_activations,
        })
    }
}
