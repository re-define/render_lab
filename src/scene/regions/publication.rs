//! Publish immutable regional proxy blocks and coverage for all active views.
use super::*;
pub(super) struct Interest<'a> {
    pub views: &'a [Vec3],
    pub focus: &'a [Vec3],
    pub visible: Vec<(usize, bool)>,
    pub visible_cells: &'a BTreeSet<[i64; 2]>,
    pub changed_cells: &'a BTreeSet<[i64; 2]>,
}
pub(super) struct Report {
    pub missing_visual: usize,
    pub detailed_cells: usize,
    pub partial_cells: usize,
    pub uncovered_cells: usize,
    pub coarse_cells: usize,
    pub proxy_pages_checked: usize,
    pub proxy_pages: u64,
    pub proxy_motion: u64,
    pub coverage: u64,
}
impl Residency {
    pub(super) fn publish_proxies(
        &mut self,
        world: &World,
        interest: Interest<'_>,
        lap: &mut impl FnMut() -> u64,
    ) -> Result<Report> {
        let Interest {
            views,
            focus,
            visible,
            visible_cells,
            changed_cells,
        } = interest;
        let mut missing_visual = 0;
        let mut coarse = BTreeSet::new();
        let mut fine_pages = BTreeSet::new();
        let motions = &world.partition.proxy_motion;
        let now_s = world.time_seconds();
        let simulation_radius =
            self.policy.actor_radius + self.policy.retain_radius - self.policy.activate_radius;
        let sample = |mut p: Proxy, policy: ProxyMotion| {
            let origin = p.model.w_axis.truncate();
            let distance = focus
                .iter()
                .map(|at| distance2(*at, origin))
                .fold(f32::INFINITY, f32::min)
                .sqrt();
            if distance > simulation_radius {
                (policy.sample)(&mut p, now_s, distance - simulation_radius);
            }
            p
        };
        let sample_dormant = |p: Proxy| {
            motions
                .iter()
                .find(|m| (m.accepts)(p.mesh))
                .map_or(p, |&m| sample(p, m))
        };
        let (mut detailed_cells, mut partial_cells, mut uncovered_cells) = (0, 0, 0);
        let mut holes = Vec::new();
        for (slot, selected) in visible {
            let cell = &self.catalog.view_cells[slot];
            let pages = &self.catalog.view_pages[cell.pages.clone()];
            let ready = pages.iter().filter(|i| self.pages.contains_key(i)).count();
            if selected {
                missing_visual += pages.len() - ready;
            }
            let tile = cell.tile;
            if (!selected || ready != pages.len())
                && !world.region_dirty_cells.contains(&tile)
                && !world.region_changes.displaced.contains_key(&tile)
                && !changed_cells.contains(&tile)
                && self.coarse_stream.available(cell.coarse)
            {
                coarse.insert(tile);
                continue;
            }
            if selected {
                fine_pages.extend(pages.iter().copied());
            }
            if ready != pages.len()
                && !world.region_dirty_cells.contains(&tile)
                && !world.region_changes.displaced.contains_key(&tile)
            {
                let [x, z] = tile;
                if let (Ok(x), Ok(z)) = (
                    i32::try_from(i128::from(x) - i128::from(self.origin[0])),
                    i32::try_from(i128::from(z) - i128::from(self.origin[1])),
                ) {
                    holes.push([x, z]);
                }
            }
            if ready == pages.len() {
                detailed_cells += 1;
            } else if ready == 0 {
                uncovered_cells += 1;
            } else {
                partial_cells += 1;
            }
        }
        let before_coarse = self.coarse_pages.len();
        self.coarse_pages.retain(|t, _| coarse.contains(t));
        let mut coarse_rebuild = before_coarse != self.coarse_pages.len();
        let (next_membership, full_check, changed_ids) = self.proxy_membership.changes(world);
        let mut proxy_pages_checked = 0;
        for &tile in &coarse {
            if self
                .coarse_pages
                .get(&tile)
                .is_some_and(|p| !p.needs_membership_check(full_check, &changed_ids))
            {
                continue;
            }
            proxy_pages_checked += 1;
            let (first, rows) = self.coarse_stream.rows(tile);
            let omitted_coarse = |id: Id, key_present: bool| {
                key_present
                    && (world.region_changes.records.get(&id).is_some_and(|delta| {
                        delta
                            .as_ref()
                            .is_none_or(|d| self.index.is_actor(d.prototype))
                    }) || world.partition.live.get(&id).is_some_and(|live| {
                        self.index.is_actor(live.prototype)
                            || world
                                .entities
                                .get(&id)
                                .is_some_and(|e| e.instance.is_some())
                    }))
            };
            let mut omitted: Vec<_> = rows
                .iter()
                .enumerate()
                .filter_map(|(n, proxy)| {
                    let id = proxy.key.map_or(
                        crate::scene::id::COARSE_PROXY_BASE + (first + n) as u64,
                        |key| FIRST + key,
                    );
                    omitted_coarse(id, proxy.key.is_some()).then_some(id)
                })
                .collect();
            omitted.sort_unstable();
            if self
                .coarse_pages
                .get(&tile)
                .is_some_and(|p| p.omitted == omitted)
            {
                continue;
            }
            let interest_cell = Some([0.; 2]);
            let mut proxies = Vec::new();
            let mut animated = Vec::new();
            for (n, proxy) in rows.iter().enumerate() {
                let id = proxy.key.map_or(
                    crate::scene::id::COARSE_PROXY_BASE + (first + n) as u64,
                    |key| FIRST + key,
                );
                if omitted.binary_search(&id).is_ok() {
                    continue;
                }
                let p = Proxy {
                    appearance: Default::default(),
                    interest_cell,
                    id,
                    mesh: proxy.mesh,
                    model: proxy.local,
                };
                if let Some(&motion) = motions.iter().find(|m| (m.accepts)(p.mesh)) {
                    animated.push((p, motion));
                } else {
                    proxies.push(p);
                }
            }
            self.coarse_pages.insert(
                tile,
                ProxyPage {
                    keys: key_bounds(rows.iter().filter_map(|p| p.key.map(|key| FIRST + key))),
                    omitted,
                    rows: ProxyBlock::new(tile, proxies),
                    animated,
                },
            );
            coarse_rebuild = true;
        }
        let before = self.proxy_pages.len();
        self.proxy_pages.retain(|i, _| fine_pages.contains(i));
        let mut rebuild = coarse_rebuild || before != self.proxy_pages.len();
        for i in fine_pages {
            let Some(rows) = self.pages.get(&i) else {
                continue;
            };
            if self
                .proxy_pages
                .get(&i)
                .is_some_and(|p| !p.needs_membership_check(full_check, &changed_ids))
            {
                continue;
            }
            proxy_pages_checked += 1;
            let omitted: Vec<_> = rows
                .iter()
                .map(Placement::id)
                .filter(|id| {
                    world.region_changes.records.contains_key(id)
                        || world.partition.live.contains_key(id)
                })
                .collect();
            if self
                .proxy_pages
                .get(&i)
                .is_some_and(|p| p.omitted == omitted)
            {
                continue;
            }
            let tile = self.catalog.descriptors[&i].tile;
            let interest_cell = self.index.has_coarse(tile).then_some([0.; 2]);
            let mut proxies = Vec::new();
            let mut animated = Vec::new();
            for row in rows.iter() {
                let id = row.id();
                if world.region_changes.records.contains_key(&id)
                    || world.partition.live.contains_key(&id)
                {
                    continue;
                }
                let local = row.model(tile);
                let p = Proxy {
                    appearance: self
                        .index
                        .shared(row.prototype)
                        .and_then(|p| p.entity.instance.as_ref())
                        .map(|i| i.appearance)
                        .unwrap_or_default(),
                    interest_cell,
                    id,
                    mesh: self
                        .index
                        .shared(row.prototype)
                        .context("missing visual prototype")?
                        .mesh,
                    model: local,
                };
                if let Some(&motion) = motions.iter().find(|m| (m.accepts)(p.mesh)) {
                    animated.push((p, motion));
                } else {
                    proxies.push(p);
                }
            }
            self.proxy_pages.insert(
                i,
                ProxyPage {
                    keys: key_bounds(rows.iter().map(Placement::id)),
                    omitted,
                    rows: ProxyBlock::new(tile, proxies),
                    animated,
                },
            );
            rebuild = true;
        }
        let proxy_pages = lap();
        let dynamic_proxy =
            |id: Id, prototype: u32, model: Mat4, mesh: Option<Id>, entity: &Entity| {
                if self.index.shared(prototype)?.contact_only() {
                    return None;
                }
                let pos = model.w_axis.truncate();
                let cell = absolute(self.origin, tile(pos));
                let actor = self.index.is_actor(prototype);
                if !actor && coarse.contains(&cell) {
                    return None;
                }
                let interest_cell = (!actor && self.index.has_coarse(cell)).then(|| {
                    let c = cell_offset(cell, self.origin);
                    [c.x, c.z]
                });
                let p = Proxy {
                    appearance: entity
                        .instance
                        .as_ref()
                        .map(|i| i.appearance)
                        .unwrap_or_default(),
                    id,
                    mesh: mesh.unwrap_or(self.index.shared(prototype)?.mesh),
                    model,
                    interest_cell,
                };
                views
                    .iter()
                    .any(|&eye| p.visible_from(eye, self.index.visual_radius))
                    .then_some(p)
            };
        let mut overrides: Vec<_> = world
            .region_changes
            .near(views, self.index.visual_radius + CELL, self.origin)
            .into_iter()
            .filter_map(|id| {
                if world.partition.live.contains_key(&id) {
                    return None;
                }
                let d = world.region_changes.records[&id].as_ref()?;
                let model =
                    Mat4::from_translation(cell_offset(d.origin, self.origin)) * d.entity.local;
                dynamic_proxy(
                    id,
                    d.prototype,
                    model,
                    d.entity.components.get(PROXY_MESH).and_then(|m| m.as_u64()),
                    &d.entity,
                )
                .map(sample_dormant)
            })
            .collect();
        for page in self.proxy_pages.values().chain(self.coarse_pages.values()) {
            let offset = cell_offset(page.rows.cell, self.origin);
            overrides.extend(
                page.animated
                    .iter()
                    .map(|&(p, m)| sample(p.translated(offset), m)),
            );
        }
        for (&id, row) in &world.partition.live {
            if let Some(e) = world.entities.get(&id)
                && e.instance.is_none()
                && let Some(proxy) = dynamic_proxy(
                    id,
                    row.prototype,
                    e.local,
                    world.raw_component(id, PROXY_MESH).and_then(|m| m.as_u64()),
                    e,
                )
            {
                overrides.push(proxy);
            }
        }
        if self.overrides[..] != overrides[..]
            || (!overrides.is_empty() && self.overrides.cell != self.origin)
        {
            self.overrides = ProxyBlock::new(self.origin, overrides);
            rebuild = true;
        }
        if rebuild {
            self.publish_proxy_blocks();
        }
        self.proxy_membership = next_membership;
        let proxy_motion = lap();
        if !self.catalog.missing.is_empty() {
            for &eye in views {
                visit(eye, self.index.visual_radius, self.origin, |cell| {
                    let p = cell_offset(cell, self.origin);
                    if !visible_cells.contains(&cell)
                        && !world.region_dirty_cells.contains(&cell)
                        && !world.region_changes.displaced.contains_key(&cell)
                        && !changed_cells.contains(&cell)
                        && !self.catalog.ready(
                            &self.index,
                            self.origin,
                            p + Vec3::new(CELL / 2., 0., CELL / 2.),
                            CELL,
                        )
                        && let (Ok(x), Ok(z)) = (
                            i32::try_from(i128::from(cell[0]) - i128::from(self.origin[0])),
                            i32::try_from(i128::from(cell[1]) - i128::from(self.origin[1])),
                        )
                    {
                        holes.push([x, z]);
                    }
                });
            }
            holes.sort_unstable();
            holes.dedup();
        }
        if self.coverage_holes.as_ref() != holes {
            self.coverage_holes = holes.into();
        }
        let coverage = lap();
        Ok(Report {
            missing_visual,
            detailed_cells,
            partial_cells,
            uncovered_cells,
            coarse_cells: coarse.len(),
            proxy_pages_checked,
            proxy_pages,
            proxy_motion,
            coverage,
        })
    }
}
