//! Contact samples for one tick. Ranges keep the actor's current and next-step positions together.
use super::*;
use std::{collections::HashMap, ops::Range};

/// Query surface for controlled actor candidates, decoupled from `crate::movement`.
pub trait ActorDrivers {
    fn candidates(&self, world: &World) -> Vec<Id>;
    fn target(&self, world: &World) -> Option<Id>;
}

/// Viewpoints and live placement leases keep nearby regional actors in simulation.
pub(super) struct Focus {
    pub(super) points: Vec<Vec3>,
    leased: Range<usize>,
}

impl Focus {
    pub(super) fn leased(&self) -> &[Vec3] {
        &self.points[self.leased.clone()]
    }
}

#[derive(Default)]
pub(super) struct ActorContacts {
    pub(super) points: Vec<Vec3>,
    ranges: HashMap<Id, Range<usize>>,
}

impl ActorContacts {
    pub(super) fn clear(&mut self) {
        self.points.clear();
        self.ranges.clear();
    }

    fn begin(&mut self, actors: &[(Id, Vec3)]) -> Result<()> {
        self.clear();
        self.ranges.reserve(actors.len());
        self.points.reserve(actors.len());
        for &(id, position) in actors {
            ensure!(position.is_finite(), "non-finite actor interest for {id}");
            ensure!(
                self.ranges.insert(id, 0..0).is_none(),
                "duplicate actor interest for {id}"
            );
        }
        Ok(())
    }

    fn track(&mut self, id: Id, position: Vec3, next_step: Option<Vec3>) {
        let start = self.points.len();
        self.points.push(position);
        self.points.extend(next_step);
        *self.ranges.get_mut(&id).expect("validated actor") = start..self.points.len();
    }

    fn position(&self, id: Id) -> Option<Vec3> {
        self.ranges
            .get(&id)
            .and_then(|r| self.points[r.clone()].first())
            .copied()
    }

    pub(super) fn contains(&self, id: Id) -> bool {
        self.ranges.contains_key(&id)
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (Id, &[Vec3])> {
        self.ranges
            .iter()
            .map(|(&id, r)| (id, &self.points[r.clone()]))
    }
}

impl Residency {
    pub(super) fn focus_sources(&mut self, world: &World, views: &[Vec3]) -> Focus {
        self.leases
            .retain(|id, lease| lease.strong_count() > 0 && world.entities.contains_key(id));
        let mut points = Vec::with_capacity(views.len() + self.leases.len());
        points.extend_from_slice(views);
        points.extend(self.leases.keys().map(|&id| actor_position(world, id)));
        let leased = views.len()..points.len();
        Focus { points, leased }
    }

    /// Collect world-space positions through the live parent hierarchy, including bodies without input drivers.
    pub fn advance_drivers(
        &mut self,
        world: &mut World,
        views: &[Vec3],
        movement: &impl ActorDrivers,
        dt: f32,
    ) -> Result<()> {
        self.advance_drivers_with_positions(world, views, movement, |_| None, dt)
    }

    /// Like [`Self::advance_drivers`], but queries `live_positions` (e.g., from `PhysicsSnapshot`
    /// in Async physics mode) before falling back to Game Thread `World` transforms.
    pub fn advance_drivers_with_positions(
        &mut self,
        world: &mut World,
        views: &[Vec3],
        movement: &impl ActorDrivers,
        live_positions: impl Fn(Id) -> Option<Vec3>,
        dt: f32,
    ) -> Result<()> {
        let started = Instant::now();
        let mut ids = movement.candidates(world);
        ids.extend(world.active_region_actors());
        ids.extend_from_slice(
            world
                .entities
                .component_owners(crate::scene::keys::LINEAR_BODY),
        );
        ids.extend_from_slice(
            world
                .entities
                .component_owners(crate::scene::keys::CHARACTER_BODY),
        );
        ids.sort_unstable();
        ids.dedup();
        ids.retain(|&id| {
            prefab::owner(id).is_none()
                && !world
                    .raw_component(id, LOCAL_SIMULATION)
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
        });
        let sources = ids
            .into_iter()
            .map(|id| {
                (
                    id,
                    live_positions(id).unwrap_or_else(|| actor_position(world, id)),
                )
            })
            .collect::<Vec<_>>();
        let controlled = movement.target(world);
        self.advance_actors_with_focus(world, views, &sources, controlled, dt)?;
        self.counts.advance_us = started.elapsed().as_micros() as u64;
        Ok(())
    }

    /// Commit cell membership after movement, so position, ownership and the extracted frame agree.
    pub fn complete_actor_step(&mut self, world: &mut World) {
        self.complete_actor_step_with_positions(world, |_| None);
    }

    /// Like [`Self::complete_actor_step`], using live positions from `PhysicsSnapshot` when running
    /// physics asynchronously off the Main Thread.
    pub fn complete_actor_step_with_positions(
        &mut self,
        world: &mut World,
        live_positions: impl Fn(Id) -> Option<Vec3>,
    ) {
        let changes: Vec<_> = world
            .partition
            .actor_owners
            .iter()
            .filter_map(|(&id, &old)| {
                let cell = world.entities.contains_key(&id).then(|| {
                    let pos = live_positions(id).unwrap_or_else(|| actor_position(world, id));
                    absolute(self.origin, tile(pos))
                });
                (cell != Some(old)).then_some((id, cell))
            })
            .collect();
        for (id, cell) in changes {
            self.counts.actor_migrations += usize::from(world.set_actor_cell(id, cell));
        }
    }
    pub(super) fn update_actor_readiness(
        &self,
        world: &mut World,
        required_sources: &[Vec3],
        keyed: &ActorContacts,
        contact: &BTreeSet<usize>,
        prepared_actors: &BTreeSet<Id>,
        transitions: &lifecycle::Transitions,
    ) {
        let missing_contact: Vec<_> = contact
            .iter()
            .filter(|i| !self.pages.contains_key(i))
            .map(|&i| &self.catalog.descriptors[&i])
            .collect();
        let activated_shapes_ready = |sources: &[Vec3]| {
            transitions.required.iter().all(|(_, bounds)| {
                sources
                    .iter()
                    .all(|&p| !intersects(*bounds, p, self.policy.activate_radius))
            })
        };
        let ready = |sources: &[Vec3]| {
            sources.iter().all(|&p| {
                self.catalog
                    .ready(&self.index, self.origin, p, self.policy.activate_radius)
            }) && activated_shapes_ready(sources)
                && missing_contact.iter().all(|r| {
                    let offset = cell_offset(r.tile, self.origin);
                    sources
                        .iter()
                        .all(|&p| !intersects(r.bounds, p - offset, self.policy.activate_radius))
                })
        };
        world.partition.blocked.clear();
        world.partition.waiting = keyed.points.is_empty() && !ready(required_sources);
        for (&id, live) in &world.partition.live {
            if self.index.is_actor(live.prototype)
                && !keyed.contains(id)
                && let Some(entity) = world.entities.get(&id)
                && {
                    let pos = entity.local.w_axis.truncate();
                    (transitions.just_activated.contains(&id) && !prepared_actors.contains(&id))
                        || !self.catalog.ready(
                            &self.index,
                            self.origin,
                            pos,
                            self.policy.activate_radius,
                        )
                        || !activated_shapes_ready(&[pos])
                        || self.missing_contact_at(pos, self.policy.activate_radius)
                }
            {
                world.partition.blocked.insert(id);
            }
        }
        for (id, sources) in keyed.iter() {
            let blocked = if sources.is_empty() {
                world.entities.contains_key(&id)
            } else {
                !ready(sources)
            };
            if blocked {
                world.partition.blocked.insert(id);
            }
        }
    }
    /// Track separately identified actors, prefetching their bounded velocity projection.
    pub fn advance_actors(
        &mut self,
        world: &mut World,
        views: &[Vec3],
        actors: &[(Id, Vec3)],
        dt: f32,
    ) -> Result<()> {
        let controlled = world.control_selection().flatten();
        self.advance_actors_with_focus(world, views, actors, controlled, dt)
    }
    fn advance_actors_with_focus(
        &mut self,
        world: &mut World,
        views: &[Vec3],
        actors: &[(Id, Vec3)],
        controlled: Option<Id>,
        dt: f32,
    ) -> Result<()> {
        ensure!(dt.is_finite() && dt >= 0., "invalid interest interval");
        ensure!(
            views.iter().all(|p| p.is_finite()),
            "non-finite world interest"
        );
        let mut contacts = std::mem::take(&mut self.actor_scratch);
        let result = contacts.begin(actors).and_then(|()| {
            self.advance_identified(world, views, actors, controlled, dt, &mut contacts)
        });
        if result.is_ok() {
            std::mem::swap(&mut self.previous_actors, &mut contacts);
        }
        self.actor_scratch = contacts;
        result
    }

    fn advance_identified(
        &mut self,
        world: &mut World,
        views: &[Vec3],
        actors: &[(Id, Vec3)],
        controlled: Option<Id>,
        dt: f32,
        contacts: &mut ActorContacts,
    ) -> Result<()> {
        self.rebase(world.region_origin);
        self.predicted_views.clear();
        self.predicted_contacts.clear();
        if dt > 0. && views.len() == self.previous_views.len() && self.index.prefetch_margin > 0. {
            for (&view, &old) in views.iter().zip(&self.previous_views) {
                let offset = (view - old) * Vec3::new(1., 0., 1.);
                if offset != Vec3::ZERO && offset.length() <= self.index.prefetch_margin {
                    let ahead = (offset * (self.policy.prediction_seconds / dt))
                        .clamp_length_max(self.index.prefetch_margin);
                    self.predicted_views.push(view + ahead);
                }
            }
        }
        self.previous_views.clear();
        self.previous_views.extend_from_slice(views);
        let mut focus = self.focus_sources(world, views);
        focus.points.extend(
            actors
                .iter()
                .filter(|(id, _)| !world.partition.live.contains_key(id) || Some(*id) == controlled)
                .map(|p| p.1),
        );
        let retain =
            self.policy.actor_radius + self.policy.retain_radius - self.policy.activate_radius;
        let mut migrations = 0;
        for &(id, p) in actors {
            migrations +=
                usize::from(world.set_actor_cell(id, Some(absolute(self.origin, tile(p)))));
            if world.partition.live.contains_key(&id)
                && !focus
                    .points
                    .iter()
                    .any(|&v| distance2(v, p) <= retain * retain)
            {
                continue;
            }
            let mut next_step = None;
            if dt > 0.
                && let Some(previous) = self.previous_actors.position(id)
            {
                let moved = p - previous;
                if moved != Vec3::ZERO && moved.length() <= self.policy.retain_radius {
                    let ahead = (moved / dt * self.policy.prediction_seconds)
                        .clamp_length_max(self.policy.contact_prefetch_m);
                    self.predicted_contacts.push(p + ahead);
                    next_step = Some(p + moved);
                }
            }
            contacts.track(id, p, next_step);
        }
        self.update(
            world,
            views,
            &contacts.points,
            contacts,
            &focus,
            Instant::now(),
        )?;
        self.counts.actor_migrations = migrations;
        Ok(())
    }
}
