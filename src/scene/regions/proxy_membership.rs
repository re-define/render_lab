//! Track which immutable visual pages can be affected by actor or saved-placement transitions.
use super::*;

pub(super) fn key_bounds(keys: impl Iterator<Item = Id>) -> Option<[Id; 2]> {
    keys.fold(None, |bounds, key| {
        Some(bounds.map_or([key, key], |[lo, hi]| [lo.min(key), hi.max(key)]))
    })
}

#[derive(Default)]
pub(super) struct ProxyMembership {
    live_revision: u64,
    saved_revision: u64,
}
impl ProxyMembership {
    pub(super) fn changes(&self, world: &World) -> (Self, bool, Vec<Id>) {
        let live = &world.entities.proxy_edits;
        let saved = &world.region_changes.edits;
        let mut changed = Vec::new();
        let full = live.changed_since(self.live_revision, &mut changed)
            || saved.changed_since(self.saved_revision, &mut changed);
        if !full {
            changed.sort_unstable();
            changed.dedup();
        }
        (
            Self {
                live_revision: live.revision,
                saved_revision: saved.revision,
            },
            full,
            changed,
        )
    }
}
impl ProxyPage {
    pub(super) fn needs_membership_check(&self, full: bool, changed: &[Id]) -> bool {
        self.keys.is_some_and(|[lo, hi]| {
            full || changed
                .get(changed.partition_point(|&id| id < lo))
                .is_some_and(|&id| id <= hi)
        })
    }
}
