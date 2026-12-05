//! Camera, actor and predicted contact interests select pages before I/O and simulation publication.
use super::*;
use std::collections::HashSet;

pub(super) struct VisualPages {
    pub visual: HashSet<usize>,
    pub preload: BTreeSet<usize>,
    pub visible_cells: BTreeSet<[i64; 2]>,
    pub visible: Vec<(usize, bool)>,
}

pub(super) struct ContactPages {
    pub npc_pages: BTreeSet<usize>,
    pub prepared_actors: BTreeSet<Id>,
    pub anticipated: Vec<Vec3>,
    pub current_contact: BTreeSet<usize>,
    pub contact: BTreeSet<usize>,
}

impl Residency {
    pub(super) fn changed_visual_cells(&self, world: &World) -> BTreeSet<[i64; 2]> {
        let mut changed_cells = BTreeSet::new();
        for (&id, live) in &world.partition.live {
            if self.index.is_actor(live.prototype) {
                continue;
            }
            let row = world.entities.get(&id);
            let current = row.map(|e| e.local);
            if current != Some(live.original.local) || row.is_some_and(|e| e.instance.is_some()) {
                changed_cells.insert(absolute(
                    self.origin,
                    tile(live.original.local.w_axis.truncate()),
                ));
                if let Some(m) = current {
                    changed_cells.insert(absolute(self.origin, tile(m.w_axis.truncate())));
                }
            }
        }
        changed_cells
    }

    pub(super) fn visual_interest(
        &self,
        world: &World,
        views: &[Vec3],
        changed_cells: &BTreeSet<[i64; 2]>,
    ) -> VisualPages {
        let dirty = |tile: &[i64; 2]| {
            world.region_dirty_cells.contains(tile)
                || world.region_changes.displaced.contains_key(tile)
                || changed_cells.contains(tile)
        };
        let detail_radius = self.index.visual_radius * self.policy.detail_radius_fraction;
        let mut visual = HashSet::new();
        let mut preload = BTreeSet::new();
        let mut visible_cells = BTreeSet::new();
        let mut visible = Vec::new();
        for (slot, r) in self.catalog.view_cells.iter().enumerate() {
            let pages = &self.catalog.view_pages[r.pages.clone()];
            let local = cell_offset(r.tile, self.origin);
            let cell_distance = |p: Vec3| {
                let d = p - local;
                let x = d.x - d.x.clamp(0., CELL);
                let z = d.z - d.z.clamp(0., CELL);
                x * x + z * z
            };
            let dist = views
                .iter()
                .copied()
                .map(cell_distance)
                .fold(f32::INFINITY, f32::min);
            let in_view = dist <= self.index.visual_radius * self.index.visual_radius;
            let fine = r.coarse.is_none() || dirty(&r.tile) || self.coarse_stream.failed(r.tile);
            let selected = fine || dist <= detail_radius * detail_radius;
            if in_view {
                visible_cells.insert(r.tile);
                visible.push((slot, selected));
                if selected {
                    visual.extend(pages.iter().copied());
                }
            }
            let finer = detail_radius + self.index.prefetch_margin;
            if fine
                || dist <= finer * finer
                || self
                    .predicted_views
                    .iter()
                    .any(|&p| cell_distance(p) <= finer * finer)
            {
                preload.extend(pages.iter().copied());
            }
        }
        VisualPages {
            visual,
            preload,
            visible_cells,
            visible,
        }
    }

    pub(super) fn contact_interest(
        &self,
        world: &World,
        actors: &[Vec3],
        focus: &[Vec3],
    ) -> ContactPages {
        let mut npc_pages = BTreeSet::new();
        for &p in focus {
            self.catalog.actors.within(
                p,
                self.policy.actor_radius + self.policy.contact_prefetch_m,
                self.origin,
                |ids| npc_pages.extend(ids),
            );
        }
        let mut anticipated = Vec::new();
        let mut prepared_actors = BTreeSet::new();
        for i in &npc_pages {
            if let Some(rows) = self.pages.get(i) {
                for row in rows.iter() {
                    if !world.partition.live.contains_key(&row.id())
                        && !world.region_changes.records.contains_key(&row.id())
                    {
                        let p = row.model(self.origin).w_axis.truncate();
                        if focus.iter().any(|&f| {
                            distance2(p, f)
                                <= (self.policy.actor_radius + self.policy.contact_prefetch_m)
                                    .powi(2)
                        }) {
                            anticipated.push(p);
                            prepared_actors.insert(row.id());
                        }
                    }
                }
            }
        }
        for id in world.region_changes.near(
            focus,
            self.policy.actor_radius + self.policy.contact_prefetch_m,
            self.origin,
        ) {
            if !world.partition.live.contains_key(&id)
                && let Some(d) = &world.region_changes.records[&id]
                && self.index.is_actor(d.prototype)
            {
                prepared_actors.insert(id);
                anticipated
                    .push(cell_offset(d.origin, self.origin) + d.entity.local.w_axis.truncate());
            }
        }
        let mut current_contact = BTreeSet::new();
        let radius = self.policy.retain_radius;
        self.extend_contact_pages(&mut current_contact, actors, radius);
        let mut contact = current_contact.clone();
        self.extend_contact_pages(&mut contact, &anticipated, radius);
        self.extend_contact_pages(&mut contact, &self.predicted_contacts, radius);
        ContactPages {
            npc_pages,
            prepared_actors,
            anticipated,
            current_contact,
            contact,
        }
    }

    fn contact_candidates(&self, p: Vec3, radius: f32, mut visit: impl FnMut(usize)) {
        self.catalog.broad.iter().copied().for_each(&mut visit);
        self.catalog
            .contacts
            .within(p, radius, self.origin, |items| {
                items.iter().copied().for_each(&mut visit)
            });
    }

    fn touches_contact(&self, page: usize, p: Vec3, radius: f32) -> bool {
        let r = &self.catalog.descriptors[&page];
        intersects(r.bounds, p - cell_offset(r.tile, self.origin), radius)
    }

    pub(super) fn extend_contact_pages(
        &self,
        pages: &mut BTreeSet<usize>,
        sources: &[Vec3],
        radius: f32,
    ) {
        for &p in sources {
            self.contact_candidates(p, radius, |page| {
                if !pages.contains(&page) && self.touches_contact(page, p, radius) {
                    pages.insert(page);
                }
            });
        }
    }

    pub(super) fn missing_contact_at(&self, p: Vec3, radius: f32) -> bool {
        let mut missing = false;
        self.contact_candidates(p, radius, |page| {
            if !missing && !self.pages.contains_key(&page) {
                missing = self.touches_contact(page, p, radius);
            }
        });
        missing
    }
}
