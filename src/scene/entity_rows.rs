//! Ordered entity IDs partition the authoring rows into bounded copy-on-write pages.
//! A snapshot shares payloads; a local edit copies just the touched page.
use super::{Entity, Id};
use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor},
};
use std::{collections::BTreeMap, fmt, ops::Index, sync::Arc};

// Power-of-two ID windows bound a populated page to 16 KiB of row payload.
const ROW_BYTES: usize = size_of::<Id>() + size_of::<Entity>();
const ROWS: usize = 1 << (16384 / ROW_BYTES).ilog2();
const _: () = assert!(ROWS > 0);

#[derive(Clone, Default)]
struct Page {
    ids: Vec<Id>,
    rows: Vec<Entity>,
}
impl Page {
    fn slot(&self, id: &Id) -> Option<usize> {
        if self.ids.len() == ROWS {
            return Some((*id % ROWS as u64) as usize);
        }
        self.ids.binary_search(id).ok()
    }
    fn iter(&self) -> std::iter::Zip<std::slice::Iter<'_, Id>, std::slice::Iter<'_, Entity>> {
        self.ids.iter().zip(&self.rows)
    }
}

#[derive(Clone, Default)]
pub struct EntityRows {
    // Ordinary monotonically allocated IDs use a direct page directory. A sparse
    // authored/streamed ID never forces the directory to grow across a gap.
    dense: Vec<Arc<Page>>,
    sparse: BTreeMap<Id, Arc<Page>>,
    len: usize,
}

pub struct RowIter<'a> {
    dense: std::slice::Iter<'a, Arc<Page>>,
    sparse: std::collections::btree_map::Values<'a, Id, Arc<Page>>,
    current: Option<std::iter::Zip<std::slice::Iter<'a, Id>, std::slice::Iter<'a, Entity>>>,
    left: usize,
}
impl<'a> Iterator for RowIter<'a> {
    type Item = (&'a Id, &'a Entity);
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(row) = self.current.as_mut().and_then(Iterator::next) {
                self.left -= 1;
                return Some(row);
            }
            self.current = Some(self.dense.next().or_else(|| self.sparse.next())?.iter());
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}
impl ExactSizeIterator for RowIter<'_> {}
impl EntityRows {
    fn directory(&self) -> impl DoubleEndedIterator<Item = &Arc<Page>> {
        self.dense.iter().chain(self.sparse.values())
    }
    fn trim_directory(&mut self) {
        while self.dense.last().is_some_and(|page| page.ids.is_empty()) {
            self.dense.pop();
        }
    }
    fn page(&self, key: Id) -> Option<&Arc<Page>> {
        if key < self.dense.len() as u64 {
            self.dense.get(key as usize)
        } else {
            self.sparse.get(&key)
        }
    }
    fn page_mut(&mut self, key: Id) -> Option<&mut Arc<Page>> {
        if key < self.dense.len() as u64 {
            self.dense.get_mut(key as usize)
        } else {
            self.sparse.get_mut(&key)
        }
    }
    pub fn iter(&self) -> RowIter<'_> {
        RowIter {
            dense: self.dense.iter(),
            sparse: self.sparse.values(),
            current: None,
            left: self.len,
        }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn keys(&self) -> impl DoubleEndedIterator<Item = &Id> {
        self.directory().flat_map(|p| p.ids.iter())
    }
    pub fn range(
        &self,
        before: std::ops::RangeTo<Id>,
    ) -> impl DoubleEndedIterator<Item = (&Id, &Entity)> {
        let limit = before.end / ROWS as u64;
        let count = (limit + 1).min(self.dense.len() as u64) as usize;
        self.dense[..count]
            .iter()
            .chain(self.sparse.range(..=limit).map(|(_, p)| p))
            .flat_map(move |p| {
                let hi = p.ids.partition_point(|&id| id < before.end);
                p.ids[..hi].iter().zip(&p.rows[..hi])
            })
    }
    pub fn values(&self) -> impl DoubleEndedIterator<Item = &Entity> {
        self.directory().flat_map(|p| p.rows.iter())
    }
    pub fn last_key_value(&self) -> Option<(&Id, &Entity)> {
        self.directory().rev().find_map(|p| p.iter().next_back())
    }
    pub fn contains_key(&self, id: &Id) -> bool {
        self.get(id).is_some()
    }
    pub fn get(&self, id: &Id) -> Option<&Entity> {
        let page = self.page(*id / ROWS as u64)?;
        Some(&page.rows[page.slot(id)?])
    }
    pub(crate) fn get_mut(&mut self, id: &Id) -> Option<&mut Entity> {
        let page = self.page_mut(*id / ROWS as u64)?;
        let slot = page.slot(id)?;
        Some(&mut Arc::make_mut(page).rows[slot])
    }
    pub(crate) fn insert(&mut self, id: Id, row: Entity) -> Option<Entity> {
        let key = id / ROWS as u64;
        let page = if key <= self.dense.len() as u64 {
            if key == self.dense.len() as u64 {
                self.dense
                    .push(self.sparse.remove(&key).unwrap_or_default());
            }
            &mut self.dense[key as usize]
        } else {
            self.sparse.entry(key).or_default()
        };
        let page = Arc::make_mut(page);
        match page.ids.binary_search(&id) {
            Ok(i) => Some(std::mem::replace(&mut page.rows[i], row)),
            Err(i) => {
                page.ids.insert(i, id);
                page.rows.insert(i, row);
                self.len += 1;
                None
            }
        }
    }
    pub(crate) fn remove(&mut self, id: &Id) -> Option<Entity> {
        let key = *id / ROWS as u64;
        let page = self.page_mut(key)?;
        let slot = page.slot(id)?;
        let page = Arc::make_mut(page);
        page.ids.remove(slot);
        let row = page.rows.remove(slot);
        if page.rows.is_empty() {
            if key < self.dense.len() as u64 {
                self.trim_directory();
            } else {
                self.sparse.remove(&key);
            }
        }
        self.len -= 1;
        Some(row)
    }
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = (&Id, &mut Entity)> {
        self.dense
            .iter_mut()
            .chain(self.sparse.values_mut())
            .flat_map(|p| {
                let p = Arc::make_mut(p);
                p.ids.iter().zip(&mut p.rows)
            })
    }
    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&Id, &mut Entity) -> bool) {
        let mut filter = |p: &mut Arc<Page>| {
            let page = Arc::make_mut(p);
            let mut i = 0;
            let mut out = 0;
            page.rows.retain_mut(|row| {
                let id = page.ids[i];
                i += 1;
                if keep(&id, row) {
                    page.ids[out] = id;
                    out += 1;
                    true
                } else {
                    false
                }
            });
            self.len -= i - out;
            page.ids.truncate(out);
            out > 0
        };
        for page in &mut self.dense {
            filter(page);
        }
        self.sparse.retain(|_, page| filter(page));
        self.trim_directory();
    }
}
impl Index<&Id> for EntityRows {
    type Output = Entity;
    fn index(&self, id: &Id) -> &Entity {
        self.get(id).expect("missing entity")
    }
}
impl<'de> Deserialize<'de> for EntityRows {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Rows;
        impl<'de> Visitor<'de> for Rows {
            type Value = EntityRows;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an entity map")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<EntityRows, A::Error> {
                let mut rows = EntityRows::default();
                while let Some((id, row)) = map.next_entry()? {
                    rows.insert(id, row);
                }
                Ok(rows)
            }
        }
        d.deserialize_map(Rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_local_write_detaches_only_the_changed_id_window() {
        let mut rows = EntityRows::default();
        for id in [0, 1, ROWS as u64, Id::MAX] {
            rows.insert(id, Entity::default());
        }
        let snapshot = rows.clone();
        rows.get_mut(&1).unwrap().name = "edited".into();
        assert!(!Arc::ptr_eq(
            rows.page(0).unwrap(),
            snapshot.page(0).unwrap()
        ));
        assert!(Arc::ptr_eq(
            rows.page(1).unwrap(),
            snapshot.page(1).unwrap()
        ));
        assert_ne!(rows[&1].name, snapshot[&1].name);
        rows.remove(&(ROWS as u64));
        assert!(rows.page(1).is_none());
        assert!(snapshot.contains_key(&(ROWS as u64)));
        assert_eq!(rows.keys().copied().collect::<Vec<_>>(), [0, 1, Id::MAX]);
        assert_eq!(*rows.range(..Id::MAX).next_back().unwrap().0, 1);
    }
}
