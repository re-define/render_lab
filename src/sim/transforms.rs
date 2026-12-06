use super::{SimulationData, SystemAccess};
use crate::scene::{Id, IdHasher, World};
use anyhow::Result;
use serde::de::DeserializeOwned;
use std::{
    borrow::Cow, collections::HashSet, hash::BuildHasherDefault, ops::Deref, sync::OnceLock,
};

type IdSet = HashSet<Id, BuildHasherDefault<IdHasher>>;

/// Entity IDs for a system's LocalTransformsById declaration, in each direction.
/// Order and duplicate IDs are insignificant.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransformTargets {
    pub reads: Vec<Id>,
    pub writes: Vec<Id>,
}

impl TransformTargets {
    pub(super) fn normalize(&mut self) {
        for ids in [&mut self.reads, &mut self.writes] {
            ids.sort_unstable();
            ids.dedup();
        }
    }
    pub(super) fn ids(&self, writing: bool) -> &[Id] {
        if writing { &self.writes } else { &self.reads }
    }
}

/// Normalized `TransformTargets` with lazy O(1) hash lookup for large bound entity sets.
#[derive(Debug, Default)]
pub(super) struct BoundTargets {
    pub(super) targets: TransformTargets,
    read_set: OnceLock<IdSet>,
    write_set: OnceLock<IdSet>,
}

impl PartialEq for BoundTargets {
    fn eq(&self, other: &Self) -> bool {
        self.targets == other.targets
    }
}
impl Eq for BoundTargets {}

impl Deref for BoundTargets {
    type Target = TransformTargets;
    fn deref(&self) -> &Self::Target {
        &self.targets
    }
}

impl BoundTargets {
    pub(super) fn new(mut targets: TransformTargets) -> Self {
        targets.normalize();
        Self {
            targets,
            read_set: OnceLock::new(),
            write_set: OnceLock::new(),
        }
    }

    #[inline]
    pub(super) fn contains(&self, id: Id, writing: bool) -> bool {
        let ids = self.targets.ids(writing);
        if ids.len() <= 32 {
            return ids.binary_search(&id).is_ok();
        }
        let slot = if writing {
            &self.write_set
        } else {
            &self.read_set
        };
        let set = slot.get_or_init(|| {
            let mut s = IdSet::with_capacity_and_hasher(ids.len(), Default::default());
            s.extend(ids.iter().copied());
            s
        });
        set.contains(&id)
    }
}

/// Resolve pose bindings from declared components without reading or changing poses.
pub struct TransformBindings<'w> {
    pub(super) world: &'w World,
    pub(super) access: SystemAccess<'w>,
}
impl<'w> TransformBindings<'w> {
    /// Internal escape hatch requiring declared `Hierarchy`, `LocalTransformsById`, or `World`
    /// read access. Prefer the typed scoped helpers (`component_owners`, `component`, `entity_parent`).
    pub(crate) fn world_with_hierarchy(&self) -> Result<&'w World> {
        anyhow::ensure!(
            self.access.reads.contains(&SimulationData::World)
                || self.access.reads.contains(&SimulationData::Hierarchy)
                || self
                    .access
                    .reads
                    .contains(&SimulationData::LocalTransformsById),
            "{}: undeclared world hierarchy access in transform_targets",
            self.access.name
        );
        Ok(self.world)
    }
    pub fn entity_exists(&self, id: Id) -> bool {
        self.world.entities.contains_key(&id)
    }
    pub fn entity_parent(&self, id: Id) -> Result<Option<Id>> {
        self.access.require(SimulationData::Hierarchy, false)?;
        Ok(self.world.entities.get(&id).and_then(|e| e.parent))
    }
    pub fn has_component(&self, id: Id, key: &'static str) -> Result<bool> {
        self.access.require(SimulationData::Component(key), false)?;
        Ok(self.world.entities.has_component(id, key))
    }
    pub fn component_owners(&self, key: &'static str) -> Result<&'w [Id]> {
        self.access.require(SimulationData::Component(key), false)?;
        Ok(self.world.entities.component_owners(key))
    }
    pub fn component<T: Clone + DeserializeOwned + 'static>(
        &self,
        id: Id,
        key: &'static str,
    ) -> Result<Option<Cow<'w, T>>> {
        self.access.require(SimulationData::Component(key), false)?;
        self.world.typed_component(id, key)
    }
}

/// None is the whole column (also used by the conservative plan before binding).
/// An empty slice has no conflicts. Return one witness ID for the schedule report.
pub(super) fn overlap(a: Option<&[Id]>, b: Option<&[Id]>) -> Option<Option<Id>> {
    match (a, b) {
        (None, None) => Some(None),
        (Some(ids), None) | (None, Some(ids)) => ids.first().copied().map(Some),
        (Some(a), Some(b)) => {
            let (mut i, mut j) = (0, 0);
            while i < a.len() && j < b.len() {
                match a[i].cmp(&b[j]) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => return Some(Some(a[i])),
                }
            }
            None
        }
    }
}
