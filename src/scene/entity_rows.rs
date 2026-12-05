//! Ordered entity IDs partition entity and residency records into bounded copy-on-write pages.
//! A snapshot shares payloads; a local edit copies just the touched page.
use super::{Entity, Id};
use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor},
};
use std::{collections::BTreeMap, fmt, ops::Index, sync::Arc};

#[derive(Clone)]
struct Page<T> {
    ids: Vec<Id>,
    rows: Vec<T>,
}
impl<T> Default for Page<T> {
    fn default() -> Self {
        Self {
            ids: Vec::new(),
            rows: Vec::new(),
        }
    }
}
impl<T> Page<T> {
    const ROWS: usize = {
        let capacity = 16384 / (size_of::<Id>() + size_of::<T>());
        if capacity == 0 {
            1
        } else {
            1 << capacity.ilog2()
        }
    };

    fn slot(&self, id: &Id) -> Option<usize> {
        if self.ids.len() == Self::ROWS {
            return Some((*id % Self::ROWS as u64) as usize);
        }
        self.ids.binary_search(id).ok()
    }
    fn iter(&self) -> std::iter::Zip<std::slice::Iter<'_, Id>, std::slice::Iter<'_, T>> {
        self.ids.iter().zip(&self.rows)
    }
    fn retain(&mut self, mut keep: impl FnMut(&Id, &mut T) -> bool) -> usize {
        let mut read = 0;
        let mut write = 0;
        self.rows.retain_mut(|row| {
            let id = self.ids[read];
            read += 1;
            if keep(&id, row) {
                self.ids[write] = id;
                write += 1;
                true
            } else {
                false
            }
        });
        self.ids.truncate(write);
        read - write
    }
}

pub type EntityRows = IdRows<Entity>;

#[derive(Clone)]
pub struct IdRows<T> {
    // Ordinary monotonically allocated IDs use a direct page directory. A sparse
    // authored/streamed ID never forces the directory to grow across a gap.
    dense: Vec<Arc<Page<T>>>,
    sparse: BTreeMap<Id, Arc<Page<T>>>,
    len: usize,
}

impl<T> Default for IdRows<T> {
    fn default() -> Self {
        Self {
            dense: Vec::new(),
            sparse: BTreeMap::new(),
            len: 0,
        }
    }
}
impl<'a, T: Clone> IntoIterator for &'a IdRows<T> {
    type Item = (&'a Id, &'a T);
    type IntoIter = RowIter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

pub struct RowIter<'a, T = Entity> {
    dense: std::slice::Iter<'a, Arc<Page<T>>>,
    sparse: std::collections::btree_map::Values<'a, Id, Arc<Page<T>>>,
    current: Option<std::iter::Zip<std::slice::Iter<'a, Id>, std::slice::Iter<'a, T>>>,
    left: usize,
}
impl<'a, T> Iterator for RowIter<'a, T> {
    type Item = (&'a Id, &'a T);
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
impl<T> ExactSizeIterator for RowIter<'_, T> {}
impl<T: Clone> IdRows<T> {
    pub(super) fn window(id: Id) -> Id {
        id / Page::<T>::ROWS as u64
    }
    /// Borrow consecutive stored rows when the requested IDs match one page slice.
    pub(super) fn selected_slice(&self, ids: &[Id]) -> Option<&[T]> {
        let first = ids.first()?;
        let page = self.page(Self::window(*first))?;
        let start = page.slot(first)?;
        let range = start..start + ids.len();
        (page.ids.get(range.clone())? == ids).then(|| &page.rows[range])
    }
    fn directory(&self) -> impl DoubleEndedIterator<Item = &Arc<Page<T>>> {
        self.dense.iter().chain(self.sparse.values())
    }
    fn trim_directory(&mut self) {
        while self.dense.last().is_some_and(|page| page.ids.is_empty()) {
            self.dense.pop();
        }
    }
    fn page(&self, key: Id) -> Option<&Arc<Page<T>>> {
        if key < self.dense.len() as u64 {
            self.dense.get(key as usize)
        } else {
            self.sparse.get(&key)
        }
    }
    fn page_mut(&mut self, key: Id) -> Option<&mut Arc<Page<T>>> {
        if key < self.dense.len() as u64 {
            self.dense.get_mut(key as usize)
        } else {
            self.sparse.get_mut(&key)
        }
    }
    pub fn iter(&self) -> RowIter<'_, T> {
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
    ) -> impl DoubleEndedIterator<Item = (&Id, &T)> {
        let limit = before.end / Page::<T>::ROWS as u64;
        let count = limit.saturating_add(1).min(self.dense.len() as u64) as usize;
        self.dense[..count]
            .iter()
            .chain(self.sparse.range(..=limit).map(|(_, p)| p))
            .flat_map(move |p| {
                let hi = p.ids.partition_point(|&id| id < before.end);
                p.ids[..hi].iter().zip(&p.rows[..hi])
            })
    }
    pub fn values(&self) -> impl DoubleEndedIterator<Item = &T> {
        self.directory().flat_map(|p| p.rows.iter())
    }
    pub fn last_key_value(&self) -> Option<(&Id, &T)> {
        self.directory().rev().find_map(|p| p.iter().next_back())
    }
    pub fn contains_key(&self, id: &Id) -> bool {
        self.get(id).is_some()
    }
    pub fn get(&self, id: &Id) -> Option<&T> {
        let page = self.page(*id / Page::<T>::ROWS as u64)?;
        Some(&page.rows[page.slot(id)?])
    }
    pub(crate) fn get_mut(&mut self, id: &Id) -> Option<&mut T> {
        let page = self.page_mut(*id / Page::<T>::ROWS as u64)?;
        let slot = page.slot(id)?;
        Some(&mut Arc::make_mut(page).rows[slot])
    }
    pub(crate) fn insert(&mut self, id: Id, row: T) -> Option<T> {
        let key = id / Page::<T>::ROWS as u64;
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
    pub(crate) fn remove(&mut self, id: &Id) -> Option<T> {
        let key = *id / Page::<T>::ROWS as u64;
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
    /// Drop sorted, distinct rows. A complete shared page stays intact for older snapshots.
    pub(super) fn discard_sorted(&mut self, ids: &[Id]) {
        debug_assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        for group in ids.chunk_by(|a, b| Self::window(*a) == Self::window(*b)) {
            let key = Self::window(group[0]);
            let dense = key < self.dense.len() as u64;
            let Some(page) = self.page_mut(key) else {
                continue;
            };
            if page.ids == group {
                if dense {
                    *page = Arc::default();
                } else {
                    self.sparse.remove(&key);
                }
                self.len -= group.len();
            } else {
                let mut pending = group.iter().peekable();
                let removed = Arc::make_mut(page).retain(|id, _| {
                    while pending.next_if(|other| *other < id).is_some() {}
                    pending.next_if_eq(&id).is_none()
                });
                if !dense && page.ids.is_empty() {
                    self.sparse.remove(&key);
                }
                self.len -= removed;
            }
        }
        self.trim_directory();
    }
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = (&Id, &mut T)> {
        self.dense
            .iter_mut()
            .chain(self.sparse.values_mut())
            .flat_map(|p| {
                let p = Arc::make_mut(p);
                p.ids.iter().zip(&mut p.rows)
            })
    }
    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&Id, &mut T) -> bool) {
        let mut filter = |p: &mut Arc<Page<T>>| {
            let page = Arc::make_mut(p);
            self.len -= page.retain(&mut keep);
            !page.ids.is_empty()
        };
        for page in &mut self.dense {
            filter(page);
        }
        self.sparse.retain(|_, page| filter(page));
        self.trim_directory();
    }
}
impl<T: Clone> Index<&Id> for IdRows<T> {
    type Output = T;
    fn index(&self, id: &Id) -> &T {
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
    fn discarding_full_and_partial_pages_preserves_old_snapshots() {
        let boundary = Page::<Entity>::ROWS as Id;
        let mut rows = EntityRows::default();
        for id in [0, 2, boundary, boundary + 1, Id::MAX - 1, Id::MAX] {
            rows.insert(id, Entity::default());
        }
        let snapshot = rows.clone();
        rows.discard_sorted(&[0, 1, boundary, boundary + 1, Id::MAX - 1, Id::MAX]);
        assert_eq!(rows.keys().copied().collect::<Vec<_>>(), [2]);
        assert_eq!(rows.len(), 1);
        assert!(rows.page(1).is_none() && rows.sparse.is_empty());
        assert_eq!(snapshot.len(), 6);
        assert!(snapshot.contains_key(&boundary) && snapshot.contains_key(&Id::MAX));
    }

    #[test]
    fn snapshot_local_write_detaches_only_the_changed_id_window() {
        let mut rows = EntityRows::default();
        for id in [0, 1, Page::<Entity>::ROWS as u64, Id::MAX] {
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
        rows.remove(&(Page::<Entity>::ROWS as u64));
        assert!(rows.page(1).is_none());
        assert!(snapshot.contains_key(&(Page::<Entity>::ROWS as u64)));
        assert_eq!(rows.keys().copied().collect::<Vec<_>>(), [0, 1, Id::MAX]);
        assert_eq!(*rows.range(..Id::MAX).next_back().unwrap().0, 1);
    }
}
