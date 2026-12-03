//! Track which immutable visual pages can be affected by actor or saved-placement transitions.
use super::*;

pub(super) fn key_bounds(keys: impl Iterator<Item = Id>) -> Option<[Id; 2]> {
    keys.fold(None, |bounds, key| {
        Some(bounds.map_or([key, key], |[lo, hi]| [lo.min(key), hi.max(key)]))
    })
}

#[derive(Default)]
pub(super) struct ProxyMembership {
    live: crate::scene::IdMap<bool>,
    saved_revision: u64,
}
impl ProxyMembership {
    pub(super) fn changes(&self, world: &World, index: &WorldIndex) -> (Self, bool, Vec<Id>) {
        let mut next = crate::scene::IdMap::default();
        next.reserve(world.region_live.len());
        let mut changed = Vec::new();
        for (&id, live) in &world.region_live {
            let hides_coarse = index.is_actor(live.prototype)
                || world
                    .entities
                    .get(&id)
                    .is_some_and(|e| e.instance.is_some());
            if self.live.get(&id) != Some(&hides_coarse) {
                changed.push(id);
            }
            next.insert(id, hides_coarse);
        }
        changed.extend(
            self.live
                .keys()
                .filter(|id| !next.contains_key(id))
                .copied(),
        );
        let saved_changed = world
            .region_changes
            .changed_since(self.saved_revision, &mut changed);
        changed.sort_unstable();
        (
            Self {
                live: next,
                saved_revision: world.region_changes.revision,
            },
            saved_changed,
            changed,
        )
    }
}
impl ProxyPage {
    pub(super) fn needs_membership_check(&self, saved_changed: bool, changed: &[Id]) -> bool {
        self.keys.is_some_and(|[lo, hi]| {
            saved_changed
                || changed
                    .get(changed.partition_point(|&id| id < lo))
                    .is_some_and(|&id| id <= hi)
        })
    }
}
