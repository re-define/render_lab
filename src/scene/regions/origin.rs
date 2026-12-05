//! Floating origin transition for simulation, persistent deltas and interpolated poses.
use super::*;
/// Application hook for components containing absolute positions in a root entity's parent frame.
/// Subtract the supplied shift from positions. Directions, velocities and child-local values stay unchanged.
pub type RebaseRoot = fn(&mut World, Id, Vec3) -> Result<()>;
impl World {
    pub fn register_region_rebase(&mut self, hook: RebaseRoot) {
        if !self
            .partition
            .rebase_hooks
            .iter()
            .any(|h| std::ptr::fn_addr_eq(*h, hook))
        {
            self.partition.rebase_hooks.push(hook);
        }
    }
    pub(super) fn rebase_root_components(&mut self, id: Id, shift: Vec3) -> Result<()> {
        crate::movement::rebase_root_motion(self, id, shift)?;
        // Hooks may update components on this root. Take a stable snapshot of the registry.
        for hook in self.partition.rebase_hooks.clone() {
            hook(self, id, shift)?;
        }
        Ok(())
    }
    fn apply_rebase_in_place(&mut self, origin: [i64; 2], shift: Vec3) -> Result<()> {
        let roots: BTreeSet<_> = self
            .entities
            .iter()
            .filter_map(|(&id, e)| e.parent.is_none().then_some(id))
            .collect();
        let move_model = |mut m: Mat4| {
            m.w_axis -= shift.extend(0.);
            m
        };
        // set_local discards the old interpolation sample; transform both ends of the interval.
        let mut history = std::mem::take(&mut self.substep_history);
        let history_mut = Arc::make_mut(&mut history);
        for &id in &roots {
            self.set_local(id, move_model(self.entities[&id].local))?;
            if let Some((_, m)) = history_mut.get_mut(&id) {
                *m = move_model(*m);
            }
            self.rebase_root_components(id, shift)?;
        }
        self.substep_history = history;
        for (_, row) in self.partition.live.iter_mut() {
            row.original.local = move_model(row.original.local);
        }
        // glTF cubic triplets contain in tangent, value, out tangent; translate only the value.
        let clips: Vec<_> = self
            .entities
            .iter()
            .filter_map(|(&id, e)| {
                e.animation
                    .as_ref()
                    .is_some_and(|tracks| {
                        tracks.iter().any(|t| {
                            roots.contains(&t.target)
                                && matches!(t.values, crate::scene::TrackValues::Translation(_))
                        })
                    })
                    .then_some(id)
            })
            .collect();
        for id in clips {
            self.entities
                .shift_animation_tracks(id, shift, |target| roots.contains(&target));
        }
        crate::animation::playback::rebase(self, shift)?;
        for resource in self.simulation_resources.values_mut() {
            if let Some(world) = resource.downcast_ref::<crate::physics::CollisionWorld>() {
                *resource = Arc::new(world.rebased(shift));
            } else if let Some(crowd) = resource.downcast_ref::<crate::physics::CrowdSnapshot>() {
                *resource = Arc::new(crowd.rebased(shift));
            }
        }
        self.region_origin = origin;
        Ok(())
    }

    /// Commit the frame change atomically. In-flight region payloads remain cell-local.
    /// Returns the translation to subtract from independently owned cameras and spatial data.
    pub fn rebase_regions(&mut self, origin: [i64; 2]) -> Result<Vec3> {
        ensure!(
            self.regions.is_some(),
            "world has no region coordinate frame"
        );
        let shift = cell_offset(origin, self.region_origin);
        if shift == Vec3::ZERO {
            return Ok(shift);
        }
        if self.partition.rebase_hooks.is_empty() {
            self.apply_rebase_in_place(origin, shift)?;
        } else {
            let mut next = self.clone();
            next.apply_rebase_in_place(origin, shift)?;
            *self = next;
        }
        Ok(shift)
    }
}

/// Slide root translation samples into the new coordinate frame, preserving cubic tangents.
pub(in crate::scene) fn shift_track_keys(
    entity: &mut Entity,
    shift: Vec3,
    target: impl Fn(Id) -> bool,
) {
    if shift == Vec3::ZERO {
        return;
    }
    let Some(clip) = &mut entity.animation else {
        return;
    };
    if !clip
        .iter()
        .any(|t| target(t.target) && matches!(t.values, crate::scene::TrackValues::Translation(_)))
    {
        return;
    }
    for track in Arc::make_mut(clip).iter_mut().filter(|t| target(t.target)) {
        if let crate::scene::TrackValues::Translation(values) = &mut track.values {
            let cubic = matches!(
                track.interpolation,
                crate::scene::Interpolation::CubicSpline
            );
            for (i, v) in values.iter_mut().enumerate() {
                if !cubic || i % 3 == 1 {
                    *v = (Vec3::from(*v) - shift).to_array();
                }
            }
        }
    }
}
