//! Spatially indexed save overrides and tombstones, keyed by persistent placement identity.
use super::*;
#[derive(Clone, Serialize, Deserialize)]
pub struct Override {
    #[serde(default)]
    pub(super) origin: [i64; 2],
    pub(super) prototype: u32,
    pub(super) authored: Mat4,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) contact_original: Option<Entity>,
    pub(super) entity: Entity,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(super) members: BTreeMap<u8, Entity>,
}
#[derive(Clone, Default, Serialize)]
#[serde(transparent)]
pub struct Changes {
    #[serde(skip)]
    pub(super) edits: crate::scene::changes::IdChanges,
    pub(super) records: BTreeMap<Id, Option<Override>>,
    #[serde(skip)]
    cells: BTreeMap<[i64; 2], BTreeSet<Id>>,
    #[serde(skip)]
    wide: BTreeSet<Id>,
    #[serde(skip)]
    pub(super) displaced: BTreeMap<[i64; 2], usize>,
    #[serde(skip)]
    pub(super) shapes: BTreeMap<Id, Option<crate::physics::BoxCollider>>,
}
impl<'de> Deserialize<'de> for Changes {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let mut changes = Self::default();
        for (id, delta) in BTreeMap::<Id, Option<Override>>::deserialize(d)? {
            changes.insert(id, delta);
        }
        Ok(changes)
    }
}
impl Changes {
    pub(in crate::scene) fn contains_component(&self, key: &str) -> bool {
        self.records.values().flatten().any(|delta| {
            delta.entity.components.contains_key(key)
                || delta
                    .members
                    .values()
                    .any(|member| member.components.contains_key(key))
        })
    }
    pub(in crate::scene) fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
    fn cells_of(v: &Override, shape: Option<crate::physics::BoxCollider>) -> Option<Vec<[i64; 2]>> {
        spatial_cells(footprint(shape, v.entity.local)).map(|cells| {
            cells
                .into_iter()
                .map(|cell| absolute(v.origin, cell))
                .collect()
        })
    }
    fn changed_cells(v: &Override) -> BTreeSet<[i64; 2]> {
        if v.authored == v.entity.local || actor_template(&v.entity) {
            return BTreeSet::new();
        }
        [v.authored, v.entity.local]
            .map(|m| absolute(v.origin, tile(m.w_axis.truncate())))
            .into()
    }
    pub(super) fn remove(&mut self, id: &Id) {
        let Some(delta) = self.records.remove(id) else {
            return;
        };
        self.edits.touch(*id);
        if let Some(v) = delta {
            self.wide.remove(id);
            for cell in Self::changed_cells(&v) {
                if let Some(count) = self.displaced.get_mut(&cell) {
                    *count -= 1;
                    if *count == 0 {
                        self.displaced.remove(&cell);
                    }
                }
            }
            let shape = self.shapes.remove(id).flatten();
            if let Some(cells) = Self::cells_of(&v, shape) {
                for cell in cells {
                    if let Some(ids) = self.cells.get_mut(&cell) {
                        ids.remove(id);
                        if ids.is_empty() {
                            self.cells.remove(&cell);
                        }
                    }
                }
            }
        }
    }
    pub(super) fn insert(&mut self, id: Id, delta: Option<Override>) {
        self.remove(&id);
        if let Some(v) = &delta {
            for cell in Self::changed_cells(v) {
                *self.displaced.entry(cell).or_default() += 1;
            }
            let shape = contact_shape(&v.entity).ok().flatten();
            self.shapes.insert(id, shape);
            if let Some(cells) = Self::cells_of(v, shape) {
                for c in cells {
                    self.cells.entry(c).or_default().insert(id);
                }
            } else {
                self.wide.insert(id);
            }
        }
        self.records.insert(id, delta);
        self.edits.touch(id);
    }
    pub(super) fn near(&self, sources: &[Vec3], radius: f32, origin: [i64; 2]) -> BTreeSet<Id> {
        let mut ids = BTreeSet::new();
        if !sources.is_empty() {
            ids.extend(&self.wide);
        }
        for &p in sources {
            visit(p, radius, origin, |c| {
                if let Some(items) = self.cells.get(&c) {
                    ids.extend(items);
                }
            });
        }
        ids
    }
}
