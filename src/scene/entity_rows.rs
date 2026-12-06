//! Region- and signature-grouped 16 KiB copy-on-write entity chunks with slot/generation metadata.
//! Durable IDs (including sparse or random placement keys) are decoupled from runtime storage slots:
//! entities sharing a region and component signature pack into the same 16 KiB chunks, while
//! in-flight snapshots share untouched chunks and slot pages via `Arc`.
use super::{Entity, Id, IdHasher};
use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, Visitor},
};
use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    hash::BuildHasherDefault,
    ops::Index,
    sync::Arc,
};

const SLOT_PAGE_SHIFT: u32 = 9;
const SLOT_PAGE_LEN: usize = 1 << SLOT_PAGE_SHIFT; // 512 slots per CoW page
const INDEX_SHARDS: usize = 16;

pub(crate) type FastBuildHasher = BuildHasherDefault<IdHasher>;
type FastIdMap = HashMap<Id, u32, FastBuildHasher>;

#[inline]
fn shard_of(id: Id) -> usize {
    ((id.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 60) as usize
}

/// Runtime weak handle decoupled from durable placement IDs.
/// Survives region or component-signature relocation; expires immediately on unload.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct EntitySlot {
    pub slot: u32,
    pub generation: u32,
}

/// Physical 16 KiB chunk partition key: owning region cell (`None` for global rows) + component signature.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct StorageGroup {
    pub region: Option<[i64; 2]>,
    pub signature: u64,
}

/// Per-slot runtime location metadata stored in copy-on-write pages (24 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotMeta {
    pub generation: u32,
    pub alive: bool,
    pub row: u16,
    pub id: Id,
    pub group_id: u32,
    pub chunk: u32,
}

#[derive(Clone)]
pub(crate) struct Chunk<T> {
    pub(crate) ids: Vec<Id>,
    slots: Vec<u32>,
    pub(crate) rows: Vec<T>,
    pub(crate) dirty: u64,
}

impl<T> Default for Chunk<T> {
    fn default() -> Self {
        Self {
            ids: Vec::new(),
            slots: Vec::new(),
            rows: Vec::new(),
            dirty: 0,
        }
    }
}

impl<T> Chunk<T> {
    pub(crate) const CAPACITY: usize = {
        let row_bytes = size_of::<Id>() + size_of::<u32>() + size_of::<T>();
        let cap = 16384 / row_bytes;
        if cap == 0 {
            1
        } else if cap > 64 {
            64
        } else {
            cap
        }
    };

    fn with_capacity() -> Self {
        Self {
            ids: Vec::with_capacity(Self::CAPACITY.min(32)),
            slots: Vec::with_capacity(Self::CAPACITY.min(32)),
            rows: Vec::with_capacity(Self::CAPACITY.min(32)),
            dirty: 0,
        }
    }

    fn iter(&self) -> std::iter::Zip<std::slice::Iter<'_, Id>, std::slice::Iter<'_, T>> {
        self.ids.iter().zip(&self.rows)
    }

    fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + self.ids.capacity() * size_of::<Id>()
            + self.slots.capacity() * size_of::<u32>()
            + self.rows.capacity() * size_of::<T>()
    }
}

pub type EntityRows = IdRows<Entity>;

#[derive(Clone)]
pub struct IdRows<T> {
    group_chunks: Vec<Vec<Arc<Chunk<T>>>>,
    group_keys: Vec<StorageGroup>,
    group_map: BTreeMap<StorageGroup, u32>,
    free_groups: Vec<u32>,
    slots: Vec<Arc<Vec<SlotMeta>>>,
    free_slots: Arc<Vec<u32>>,
    index: Box<[Arc<FastIdMap>; INDEX_SHARDS]>,
    len: usize,
    max_id: Id,
    max_global_id: Id,
}

impl<T> Default for IdRows<T> {
    fn default() -> Self {
        Self {
            group_chunks: Vec::new(),
            group_keys: Vec::new(),
            group_map: BTreeMap::new(),
            free_groups: Vec::new(),
            slots: Vec::new(),
            free_slots: Arc::default(),
            index: Box::new(std::array::from_fn(|_| Arc::default())),
            len: 0,
            max_id: 0,
            max_global_id: 0,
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
    groups: std::slice::Iter<'a, Vec<Arc<Chunk<T>>>>,
    chunks: std::slice::Iter<'a, Arc<Chunk<T>>>,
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
            if let Some(chunk) = self.chunks.next() {
                self.current = Some(chunk.iter());
                continue;
            }
            self.chunks = self.groups.next()?.iter();
        }
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl<T> ExactSizeIterator for RowIter<'_, T> {}

impl<T: Clone> IdRows<T> {
    #[inline]
    fn slot_get(&self, slot: u32) -> Option<&SlotMeta> {
        let page = (slot as usize) >> SLOT_PAGE_SHIFT;
        let offset = (slot as usize) & (SLOT_PAGE_LEN - 1);
        self.slots.get(page)?.get(offset)
    }

    #[inline]
    fn slot_get_mut(&mut self, slot: u32) -> &mut SlotMeta {
        let page = (slot as usize) >> SLOT_PAGE_SHIFT;
        let offset = (slot as usize) & (SLOT_PAGE_LEN - 1);
        &mut Arc::make_mut(&mut self.slots[page])[offset]
    }

    fn ensure_group(&mut self, group: StorageGroup) -> u32 {
        if let Some(&gid) = self.group_map.get(&group) {
            return gid;
        }
        if let Some(gid) = self.free_groups.pop() {
            self.group_keys[gid as usize] = group;
            self.group_map.insert(group, gid);
            return gid;
        }
        let gid = u32::try_from(self.group_chunks.len()).expect("group id overflow");
        self.group_chunks.push(Vec::new());
        self.group_keys.push(group);
        self.group_map.insert(group, gid);
        gid
    }

    fn reclaim_empty_group(&mut self, gid: u32) {
        let idx = gid as usize;
        if self.group_chunks.get(idx).is_some_and(Vec::is_empty) {
            let key = self.group_keys[idx];
            if self.group_map.get(&key) == Some(&gid) {
                self.group_map.remove(&key);
                self.group_chunks[idx] = Vec::new();
                self.free_groups.push(gid);
            }
        }
    }

    fn maybe_shrink_index(&mut self) {
        for shard in self.index.iter_mut() {
            let cap = shard.capacity();
            if cap > 256 && shard.len() * 4 < cap {
                Arc::make_mut(shard).shrink_to_fit();
            }
        }
    }

    fn alloc_slot(&mut self, id: Id, group_id: u32, chunk: u32, row: u16) -> (u32, u32) {
        if let Some(slot) = Arc::make_mut(&mut self.free_slots).pop() {
            let meta = self.slot_get_mut(slot);
            meta.alive = true;
            meta.id = id;
            meta.group_id = group_id;
            meta.chunk = chunk;
            meta.row = row;
            return (slot, meta.generation);
        }
        let total = self.slots.iter().map(|p| p.len()).sum::<usize>();
        let slot = u32::try_from(total).expect("entity slot capacity exceeded");
        let page_idx = (slot as usize) >> SLOT_PAGE_SHIFT;
        if page_idx == self.slots.len() {
            self.slots
                .push(Arc::new(Vec::with_capacity(SLOT_PAGE_LEN.min(64))));
        }
        let meta = SlotMeta {
            generation: 1,
            alive: true,
            row,
            id,
            group_id,
            chunk,
        };
        Arc::make_mut(&mut self.slots[page_idx]).push(meta);
        (slot, 1)
    }

    fn release_slot(&mut self, slot: u32) {
        let meta = self.slot_get_mut(slot);
        debug_assert!(meta.alive);
        meta.alive = false;
        let next_gen = meta.generation.wrapping_add(1);
        meta.generation = if next_gen == 0 { 1 } else { next_gen };
        Arc::make_mut(&mut self.free_slots).push(slot);
    }

    #[inline]
    fn find_slot(&self, id: &Id) -> Option<u32> {
        self.index[shard_of(*id)].get(id).copied()
    }

    pub fn slot_handle(&self, id: Id) -> Option<EntitySlot> {
        let slot = self.find_slot(&id)?;
        let meta = self.slot_get(slot)?;
        debug_assert!(meta.alive && meta.id == id);
        Some(EntitySlot {
            slot,
            generation: meta.generation,
        })
    }

    pub fn resolve_slot(&self, handle: EntitySlot) -> Option<Id> {
        let meta = self.slot_get(handle.slot)?;
        (meta.alive && meta.generation == handle.generation).then_some(meta.id)
    }

    pub fn slot_meta(&self, id: Id) -> Option<SlotMeta> {
        let slot = self.find_slot(&id)?;
        self.slot_get(slot).copied()
    }

    pub fn group_of(&self, id: Id) -> Option<StorageGroup> {
        self.slot_meta(id)
            .and_then(|m| self.group_keys.get(m.group_id as usize).copied())
    }

    pub fn chunk_count(&self) -> usize {
        self.group_chunks.iter().map(Vec::len).sum()
    }

    pub fn group_count(&self) -> usize {
        self.group_chunks.iter().filter(|v| !v.is_empty()).count()
    }

    pub fn estimated_bytes(&self) -> usize {
        let chunks: usize = self
            .group_chunks
            .iter()
            .flat_map(|v| v.iter())
            .map(|c| c.estimated_bytes())
            .sum();
        let slots: usize = self
            .slots
            .iter()
            .map(|p| p.capacity() * size_of::<SlotMeta>())
            .sum();
        let index: usize = self
            .index
            .iter()
            .map(|m| m.capacity() * (size_of::<Id>() + size_of::<u32>() + 1))
            .sum();
        chunks + slots + index
    }

    pub(crate) fn chunk_slice(&self, group_id: u32, chunk_idx: usize) -> Option<(&[Id], &[T])> {
        let chunk = self.group_chunks.get(group_id as usize)?.get(chunk_idx)?;
        Some((&chunk.ids, &chunk.rows))
    }

    pub(crate) fn chunk_ids(&self, group_id: u32, chunk_idx: usize) -> Option<&[Id]> {
        let chunk = self.group_chunks.get(group_id as usize)?.get(chunk_idx)?;
        Some(&chunk.ids)
    }

    pub fn iter(&self) -> RowIter<'_, T> {
        RowIter {
            groups: self.group_chunks.iter(),
            chunks: [].iter(),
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

    pub fn keys(&self) -> impl Iterator<Item = &Id> {
        self.group_chunks
            .iter()
            .flat_map(|chunks| chunks.iter())
            .flat_map(|c| c.ids.iter())
    }

    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.group_chunks
            .iter()
            .flat_map(|chunks| chunks.iter())
            .flat_map(|c| c.rows.iter())
    }

    pub fn max_id(&self) -> Option<Id> {
        (self.len > 0).then_some(self.max_id)
    }

    pub fn max_global_id(&self) -> Option<Id> {
        (self.max_global_id > 0).then_some(self.max_global_id)
    }

    pub fn last_key_value(&self) -> Option<(&Id, &T)> {
        if self.len == 0 {
            return None;
        }
        let max = self.keys().copied().max()?;
        let slot = self.find_slot(&max)?;
        let meta = self.slot_get(slot)?;
        let chunk = &self.group_chunks[meta.group_id as usize][meta.chunk as usize];
        Some((
            &chunk.ids[meta.row as usize],
            &chunk.rows[meta.row as usize],
        ))
    }

    pub fn range(&self, before: std::ops::RangeTo<Id>) -> Vec<(&Id, &T)> {
        let mut out: Vec<_> = self.iter().filter(|&(&id, _)| id < before.end).collect();
        out.sort_unstable_by_key(|&(&id, _)| id);
        out
    }

    pub fn contains_key(&self, id: &Id) -> bool {
        self.find_slot(id).is_some()
    }

    #[inline]
    pub fn get(&self, id: &Id) -> Option<&T> {
        let slot = self.find_slot(id)?;
        let meta = self.slot_get(slot)?;
        Some(
            &self.group_chunks[meta.group_id as usize][meta.chunk as usize].rows[meta.row as usize],
        )
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, id: &Id) -> Option<&mut T> {
        let slot = self.find_slot(id)?;
        let meta = *self.slot_get(slot)?;
        let chunk =
            Arc::make_mut(&mut self.group_chunks[meta.group_id as usize][meta.chunk as usize]);
        chunk.dirty |= 1u64 << (meta.row as u32 & 63);
        Some(&mut chunk.rows[meta.row as usize])
    }

    #[inline]
    pub(crate) fn update_if<R>(
        &mut self,
        id: &Id,
        predicate: impl FnOnce(&T) -> bool,
        mutate: impl FnOnce(&mut T) -> R,
    ) -> Option<R> {
        let slot = self.find_slot(id)?;
        let meta = *self.slot_get(slot)?;
        let chunk_arc = &mut self.group_chunks[meta.group_id as usize][meta.chunk as usize];
        if !predicate(&chunk_arc.rows[meta.row as usize]) {
            return None;
        }
        let chunk = Arc::make_mut(chunk_arc);
        chunk.dirty |= 1u64 << (meta.row as u32 & 63);
        Some(mutate(&mut chunk.rows[meta.row as usize]))
    }

    #[inline]
    pub(crate) fn is_dirty(&self, id: Id) -> bool {
        let Some(slot) = self.find_slot(&id) else {
            return false;
        };
        let Some(meta) = self.slot_get(slot) else {
            return false;
        };
        let bit = 1u64 << (meta.row as u32 & 63);
        (self.group_chunks[meta.group_id as usize][meta.chunk as usize].dirty & bit) != 0
    }

    #[inline]
    pub(crate) fn mark_dirty(&mut self, id: Id) {
        if let Some(slot) = self.find_slot(&id)
            && let Some(&meta) = self.slot_get(slot)
        {
            let bit = 1u64 << (meta.row as u32 & 63);
            let slot_arc = &mut self.group_chunks[meta.group_id as usize][meta.chunk as usize];
            if (slot_arc.dirty & bit) == 0 {
                Arc::make_mut(slot_arc).dirty |= bit;
            }
        }
    }

    pub(crate) fn dirty_ids(&self) -> Vec<Id> {
        let mut out = Vec::new();
        for chunks in &self.group_chunks {
            for chunk in chunks {
                let mut mask = chunk.dirty;
                while mask != 0 {
                    let row = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    if let Some(&id) = chunk.ids.get(row) {
                        out.push(id);
                    }
                }
            }
        }
        out
    }

    pub(crate) fn dirty_chunk_count(&self) -> usize {
        self.group_chunks
            .iter()
            .flat_map(|chunks| chunks.iter())
            .filter(|c| c.dirty != 0)
            .count()
    }

    pub(crate) fn clear_dirty(&mut self) {
        for chunks in &mut self.group_chunks {
            for chunk in chunks {
                if chunk.dirty != 0 {
                    Arc::make_mut(chunk).dirty = 0;
                }
            }
        }
    }

    fn append_to_group(&mut self, group_id: u32, id: Id, slot: u32, row: T) -> (u32, u16) {
        let chunks = &mut self.group_chunks[group_id as usize];
        if chunks
            .last()
            .is_none_or(|c| c.rows.len() >= Chunk::<T>::CAPACITY)
        {
            chunks.push(Arc::new(Chunk::with_capacity()));
        }
        let chunk_idx = (chunks.len() - 1) as u32;
        let chunk = Arc::make_mut(chunks.last_mut().unwrap());
        let row_idx = chunk.rows.len() as u16;
        chunk.ids.push(id);
        chunk.slots.push(slot);
        chunk.rows.push(row);
        chunk.dirty |= 1u64 << (row_idx as u32 & 63);
        (chunk_idx, row_idx)
    }

    /// Swap-remove one row from `(group_id, chunk_idx, row_idx)` and repair the moved neighbor's
    /// `SlotMeta` and per-row `dirty` bitmask.
    fn detach_from_chunk(&mut self, group_id: u32, chunk_idx: u32, row_idx: u16) -> T {
        let chunks = &mut self.group_chunks[group_id as usize];
        let chunk = Arc::make_mut(&mut chunks[chunk_idx as usize]);
        let last_idx = chunk.rows.len() - 1;
        let last_dirty = ((chunk.dirty >> (last_idx as u32 & 63)) & 1) != 0;
        let removed_row = chunk.rows.swap_remove(row_idx as usize);
        chunk.ids.swap_remove(row_idx as usize);
        chunk.slots.swap_remove(row_idx as usize);
        if (row_idx as usize) < last_idx {
            if last_dirty {
                chunk.dirty |= 1u64 << (row_idx as u32 & 63);
            } else {
                chunk.dirty &= !(1u64 << (row_idx as u32 & 63));
            }
        }
        chunk.dirty &= !(1u64 << (last_idx as u32 & 63));
        let moved_slot = chunk.slots.get(row_idx as usize).copied();
        let became_empty = chunk.rows.is_empty();
        let moved_chunk_slots: Option<(u32, Vec<u32>)> = if became_empty {
            chunks.swap_remove(chunk_idx as usize);
            (!chunks.is_empty() && (chunk_idx as usize) < chunks.len())
                .then(|| (chunk_idx, chunks[chunk_idx as usize].slots.clone()))
        } else {
            None
        };
        if let Some(slot) = moved_slot {
            let meta = self.slot_get_mut(slot);
            meta.row = row_idx;
        }
        if let Some((new_chunk_idx, slots)) = moved_chunk_slots {
            for s in slots {
                self.slot_get_mut(s).chunk = new_chunk_idx;
            }
        }
        if became_empty {
            self.reclaim_empty_group(group_id);
        }
        removed_row
    }

    pub(crate) fn insert_in(
        &mut self,
        id: Id,
        row: T,
        group: StorageGroup,
    ) -> (Option<T>, EntitySlot) {
        if id > self.max_id {
            self.max_id = id;
        }
        if id < super::regions::FIRST && id > self.max_global_id {
            self.max_global_id = id;
        }
        let group_id = self.ensure_group(group);
        if let Some(slot) = self.find_slot(&id) {
            let meta = *self.slot_get(slot).expect("live slot");
            let handle = EntitySlot {
                slot,
                generation: meta.generation,
            };
            if meta.group_id == group_id {
                let chunk =
                    Arc::make_mut(&mut self.group_chunks[group_id as usize][meta.chunk as usize]);
                chunk.dirty |= 1u64 << (meta.row as u32 & 63);
                let prev = std::mem::replace(&mut chunk.rows[meta.row as usize], row);
                return (Some(prev), handle);
            }
            let prev = self.detach_from_chunk(meta.group_id, meta.chunk, meta.row);
            let (new_chunk, new_row) = self.append_to_group(group_id, id, slot, row);
            let m = self.slot_get_mut(slot);
            m.group_id = group_id;
            m.chunk = new_chunk;
            m.row = new_row;
            return (Some(prev), handle);
        }
        let (slot, generation) = self.alloc_slot(id, group_id, 0, 0);
        let (chunk_idx, row_idx) = self.append_to_group(group_id, id, slot, row);
        let m = self.slot_get_mut(slot);
        m.chunk = chunk_idx;
        m.row = row_idx;
        Arc::make_mut(&mut self.index[shard_of(id)]).insert(id, slot);
        self.len += 1;
        (None, EntitySlot { slot, generation })
    }

    /// Move an existing row to a different `(region, signature)` group while keeping both its
    /// durable `Id` and runtime `EntitySlot` stable.
    pub(crate) fn relocate(&mut self, id: Id, new_group: StorageGroup) -> bool {
        let Some(slot) = self.find_slot(&id) else {
            return false;
        };
        let meta = *self.slot_get(slot).expect("live slot");
        let new_group_id = self.ensure_group(new_group);
        if meta.group_id == new_group_id {
            return false;
        }
        let row = self.detach_from_chunk(meta.group_id, meta.chunk, meta.row);
        let (new_chunk, new_row) = self.append_to_group(new_group_id, id, slot, row);
        let m = self.slot_get_mut(slot);
        m.group_id = new_group_id;
        m.chunk = new_chunk;
        m.row = new_row;
        true
    }

    fn recompute_max_global_id(&mut self) {
        self.max_global_id = self
            .keys()
            .copied()
            .filter(|&k| k < super::regions::FIRST)
            .max()
            .unwrap_or(0);
    }

    pub(crate) fn remove(&mut self, id: &Id) -> Option<T> {
        let shard = shard_of(*id);
        if !self.index[shard].contains_key(id) {
            return None;
        }
        let slot = Arc::make_mut(&mut self.index[shard]).remove(id)?;
        let meta = *self.slot_get(slot).expect("live slot");
        let row = self.detach_from_chunk(meta.group_id, meta.chunk, meta.row);
        self.release_slot(slot);
        self.len -= 1;
        if *id == self.max_global_id {
            self.recompute_max_global_id();
        }
        Some(row)
    }

    fn release_slots_batch(&mut self, slots: &[u32]) {
        if slots.is_empty() {
            return;
        }
        let free = Arc::make_mut(&mut self.free_slots);
        free.reserve(slots.len());
        let mut last_page = usize::MAX;
        for &slot in slots {
            let page_idx = (slot as usize) >> SLOT_PAGE_SHIFT;
            let offset = (slot as usize) & (SLOT_PAGE_LEN - 1);
            if page_idx != last_page {
                let _ = Arc::make_mut(&mut self.slots[page_idx]);
                last_page = page_idx;
            }
            let meta = &mut Arc::make_mut(&mut self.slots[page_idx])[offset];
            debug_assert!(meta.alive);
            meta.alive = false;
            let next_gen = meta.generation.wrapping_add(1);
            meta.generation = if next_gen == 0 { 1 } else { next_gen };
            free.push(slot);
        }
    }

    /// Drop multiple whole 16 KiB chunks in one batch. Unlinks `Arc<Chunk<T>>` directly and
    /// avoids CoW-cloning index shards when all live rows are retired together.
    pub(crate) fn discard_whole_chunks(
        &mut self,
        chunks_to_drop: &[(u32, usize)],
    ) -> Vec<Arc<Chunk<T>>> {
        if chunks_to_drop.is_empty() {
            return Vec::new();
        }
        let mut removed = Vec::with_capacity(chunks_to_drop.len());
        let mut total_rows = 0usize;
        // Input is already visited in descending `(group_id, chunk_idx)` order so `swap_remove` is safe.
        for &(group_id, chunk_idx) in chunks_to_drop {
            let Some(chunks) = self.group_chunks.get_mut(group_id as usize) else {
                continue;
            };
            if chunk_idx >= chunks.len() {
                continue;
            }
            let chunk = chunks.swap_remove(chunk_idx);
            let relocated = (chunk_idx < chunks.len())
                .then(|| (chunk_idx as u32, chunks[chunk_idx].slots.clone()));
            if let Some((new_idx, slots)) = relocated {
                for s in slots {
                    self.slot_get_mut(s).chunk = new_idx;
                }
            }
            total_rows += chunk.ids.len();
            removed.push(chunk);
            if self.group_chunks[group_id as usize].is_empty() {
                self.reclaim_empty_group(group_id);
            }
        }
        self.len -= total_rows;
        if self.len == 0 {
            for shard in self.index.iter_mut() {
                if !shard.is_empty() {
                    *shard = Arc::default();
                }
            }
        } else {
            for chunk in &removed {
                for &id in &chunk.ids {
                    Arc::make_mut(&mut self.index[shard_of(id)]).remove(&id);
                }
            }
            self.maybe_shrink_index();
        }
        for chunk in &removed {
            self.release_slots_batch(&chunk.slots);
        }
        if self.len == 0 {
            self.max_global_id = 0;
        } else if self.max_global_id != 0 && !self.contains_key(&self.max_global_id) {
            self.recompute_max_global_id();
        }
        removed
    }

    /// Discard an arbitrary batch of IDs (contiguous, sparse, or random) grouped by their actual
    /// runtime `(group_id, chunk)`. Whole-chunk hits unlink their `Arc<Chunk<T>>` directly
    /// without touching or copying rows; partial hits compact once. Returns touched chunk count.
    pub(crate) fn discard_batch(&mut self, ids: &[Id]) -> usize {
        if ids.is_empty() || self.len == 0 {
            return 0;
        }
        let mut entries: Vec<(u32, u32, u16, u32, Id)> = Vec::with_capacity(ids.len());
        for &id in ids {
            let Some(slot) = self.find_slot(&id) else {
                continue;
            };
            let meta = *self.slot_get(slot).expect("live slot");
            entries.push((meta.group_id, meta.chunk, meta.row, slot, id));
        }
        if entries.is_empty() {
            return 0;
        }
        entries.sort_unstable_by_key(|&(group_id, chunk, row, _, _)| (group_id, chunk, row));
        entries.dedup_by_key(|e| (e.0, e.1, e.2));

        // Fast path: discarding all live rows clears groups & index shards without CoW cloning maps.
        if entries.len() == self.len {
            let touched = self.chunk_count();
            self.group_chunks.clear();
            self.group_keys.clear();
            self.group_map.clear();
            self.free_groups.clear();
            for shard in self.index.iter_mut() {
                if !shard.is_empty() {
                    *shard = Arc::default();
                }
            }
            let slots: Vec<u32> = entries.iter().map(|e| e.3).collect();
            self.release_slots_batch(&slots);
            self.len = 0;
            self.max_global_id = 0;
            return touched;
        }

        let mut touched = 0;
        // Visit higher chunk indices first inside each group so `swap_remove` never shifts lower indices.
        for group_slice in entries
            .chunk_by(|a, b| a.0 == b.0 && a.1 == b.1)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
        {
            touched += 1;
            let group_id = group_slice[0].0;
            let chunk_idx = group_slice[0].1;
            let Some(chunk_len) = self
                .group_chunks
                .get(group_id as usize)
                .and_then(|v| v.get(chunk_idx as usize))
                .map(|c| c.ids.len())
            else {
                continue;
            };
            if group_slice.len() == chunk_len {
                self.discard_whole_chunks(&[(group_id, chunk_idx as usize)]);
                continue;
            }
            let mut drop_mask = 0u64;
            let mut released_slots = Vec::with_capacity(group_slice.len());
            for &(_, _, row, slot, id) in group_slice {
                drop_mask |= 1u64 << (row as u32);
                Arc::make_mut(&mut self.index[shard_of(id)]).remove(&id);
                released_slots.push(slot);
            }
            self.release_slots_batch(&released_slots);
            let chunks = &mut self.group_chunks[group_id as usize];
            let chunk = Arc::make_mut(&mut chunks[chunk_idx as usize]);
            let mut write = 0usize;
            let mut moved: Vec<(u32, u16)> = Vec::new();
            let old_len = chunk.ids.len();
            let mut read = 0usize;
            chunk.rows.retain(|_| {
                let keep = (drop_mask & (1u64 << (read as u32))) == 0;
                if keep {
                    if write != read {
                        chunk.ids[write] = chunk.ids[read];
                        chunk.slots[write] = chunk.slots[read];
                        moved.push((chunk.slots[write], write as u16));
                    }
                    write += 1;
                }
                read += 1;
                keep
            });
            chunk.ids.truncate(write);
            chunk.slots.truncate(write);
            chunk.dirty = 0;
            self.len -= old_len - write;
            for (slot, new_row) in moved {
                self.slot_get_mut(slot).row = new_row;
            }
        }
        self.maybe_shrink_index();
        if self.max_global_id != 0 && !self.contains_key(&self.max_global_id) {
            self.recompute_max_global_id();
        }
        touched
    }

    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = (&Id, &mut T)> {
        self.group_chunks
            .iter_mut()
            .flat_map(|chunks| chunks.iter_mut())
            .flat_map(|c| {
                let c = Arc::make_mut(c);
                c.dirty = if c.rows.len() == 64 {
                    u64::MAX
                } else {
                    (1u64 << c.rows.len()) - 1
                };
                c.ids.iter().zip(&mut c.rows)
            })
    }

    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&Id, &mut T) -> bool) {
        let mut to_remove = Vec::new();
        for chunks in &mut self.group_chunks {
            for chunk in chunks.iter_mut() {
                let c = Arc::make_mut(chunk);
                for (id, row) in c.ids.iter().zip(&mut c.rows) {
                    if !keep(id, row) {
                        to_remove.push(*id);
                    }
                }
            }
        }
        if !to_remove.is_empty() {
            self.discard_batch(&to_remove);
        }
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
                while let Some((id, row)) = map.next_entry::<Id, Entity>()? {
                    let group = StorageGroup {
                        region: None,
                        signature: super::changes::raw_entity_signature(&row),
                    };
                    rows.insert_in(id, row, group);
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
        let region = StorageGroup {
            region: Some([2, -3]),
            signature: 0x1234,
        };
        let mut rows = EntityRows::default();
        // Sparse / random durable IDs in the same region share dense 16 KiB chunks.
        let ids: Vec<Id> = (0..(Chunk::<Entity>::CAPACITY + 3))
            .map(|i| 1_000_000 + (i as u64).wrapping_mul(97))
            .collect();
        for &id in &ids {
            rows.insert_in(id, Entity::default(), region);
        }
        assert_eq!(rows.chunk_count(), 2);
        let snapshot = rows.clone();
        let keep_id = *ids.last().unwrap();
        let discard: Vec<Id> = ids[..ids.len() - 1].to_vec();
        let touched = rows.discard_batch(&discard);
        assert_eq!(touched, 2);
        assert_eq!(rows.len(), 1);
        assert!(rows.contains_key(&keep_id));
        assert_eq!(rows.chunk_count(), 1);
        assert_eq!(snapshot.len(), ids.len());
        for &id in &ids {
            assert!(snapshot.contains_key(&id));
        }
    }

    #[test]
    fn relocation_keeps_id_and_slot_stable_and_unload_invalidates_weak_handle() {
        let mut rows = EntityRows::default();
        let g1 = StorageGroup {
            region: Some([0, 0]),
            signature: 1,
        };
        let g2 = StorageGroup {
            region: Some([1, 0]),
            signature: 1,
        };
        let g3 = StorageGroup {
            region: Some([1, 0]),
            signature: 2,
        };
        let (_, handle_a) = rows.insert_in(9001, Entity::default(), g1);
        let (_, handle_b) = rows.insert_in(999999, Entity::default(), g1);
        assert_eq!(rows.resolve_slot(handle_a), Some(9001));
        assert!(rows.relocate(9001, g2));
        assert_eq!(rows.group_of(9001), Some(g2));
        assert_eq!(rows.resolve_slot(handle_a), Some(9001));
        assert_eq!(rows.resolve_slot(handle_b), Some(999999));
        assert!(rows.relocate(9001, g3));
        assert_eq!(rows.group_of(9001), Some(g3));
        assert_eq!(rows.resolve_slot(handle_a), Some(9001));

        // Unloading invalidates old weak handle even when the same durable ID and slot are reused.
        rows.discard_batch(&[9001]);
        assert_eq!(rows.resolve_slot(handle_a), None);
        let (_, handle_a2) = rows.insert_in(9001, Entity::default(), g1);
        assert_eq!(handle_a2.slot, handle_a.slot);
        assert_ne!(handle_a2.generation, handle_a.generation);
        assert_eq!(rows.resolve_slot(handle_a), None);
        assert_eq!(rows.resolve_slot(handle_a2), Some(9001));
    }

    #[test]
    fn snapshot_local_write_detaches_only_the_changed_chunk() {
        let mut rows = EntityRows::default();
        let g0 = StorageGroup {
            region: Some([0, 0]),
            signature: 1,
        };
        let g1 = StorageGroup {
            region: Some([1, 0]),
            signature: 1,
        };
        rows.insert_in(10, Entity::default(), g0);
        rows.insert_in(20, Entity::default(), g1);
        let snapshot = rows.clone();
        rows.get_mut(&10).unwrap().name = "edited".into();
        let g0_id = rows.group_map[&g0] as usize;
        let g1_id = rows.group_map[&g1] as usize;
        assert!(!Arc::ptr_eq(
            &rows.group_chunks[g0_id][0],
            &snapshot.group_chunks[g0_id][0]
        ));
        assert!(Arc::ptr_eq(
            &rows.group_chunks[g1_id][0],
            &snapshot.group_chunks[g1_id][0]
        ));
        assert_ne!(rows[&10].name, snapshot[&10].name);
    }

    #[test]
    fn empty_storage_groups_are_reclaimed_and_reused_across_region_churn() {
        let mut rows = EntityRows::default();
        for sector in 0..200i64 {
            let group = StorageGroup {
                region: Some([sector, 0]),
                signature: 7,
            };
            let id = super::super::regions::FIRST + sector as u64;
            rows.insert_in(id, Entity::default(), group);
            rows.remove(&id);
        }
        assert!(rows.group_map.is_empty());
        assert!(
            rows.group_chunks.len() <= 2,
            "expected empty group slots to be recycled, got {}",
            rows.group_chunks.len()
        );
    }

    #[test]
    fn swap_remove_preserves_moved_row_dirty_bit_and_clears_tail_bit() {
        let group = StorageGroup {
            region: None,
            signature: 42,
        };
        let mut rows = EntityRows::default();
        rows.insert_in(1, Entity::default(), group);
        rows.insert_in(2, Entity::default(), group);
        rows.insert_in(3, Entity::default(), group);
        rows.clear_dirty();
        assert!(rows.dirty_ids().is_empty());

        // Case 1: Tail row (3) is dirty, removed row (1) is clean -> moved row (3) stays dirty at slot 0.
        rows.mark_dirty(3);
        assert_eq!(rows.dirty_ids(), vec![3]);
        rows.remove(&1);
        assert_eq!(
            rows.dirty_ids(),
            vec![3],
            "swap-removing a clean row must carry the tail row's dirty bit to its new index"
        );
        assert!(rows.is_dirty(3));
        assert!(!rows.is_dirty(2));

        // Case 2: Removed row (3) is dirty, tail row (2) is clean -> slot 0 becomes clean.
        rows.remove(&3);
        assert!(
            rows.dirty_ids().is_empty(),
            "swap-removing a dirty row must not leak its dirty bit onto a clean tail row"
        );
        assert!(!rows.is_dirty(2));
    }

    #[test]
    fn deserialized_entity_rows_preserve_archetype_signature_groups() {
        let mut world = crate::scene::World::default();
        let plain = world.spawn(Entity {
            name: "Plain".into(),
            ..Default::default()
        });
        let lit = world.spawn(Entity {
            name: "Light".into(),
            light: Some(Box::new(crate::scene::Light::directional([1., 1., 1.], 2.))),
            ..Default::default()
        });
        let json = serde_json::to_string(&world).unwrap();
        let loaded: crate::scene::World = serde_json::from_str(&json).unwrap();
        let g_plain = loaded.entities.rows_storage_group(plain).unwrap();
        let g_lit = loaded.entities.rows_storage_group(lit).unwrap();
        assert_ne!(
            g_plain.signature, g_lit.signature,
            "deserialized entities with different archetypes must occupy distinct signature groups"
        );
        assert_eq!(
            g_plain.signature,
            super::super::changes::raw_entity_signature(&loaded.entities[&plain])
        );
        assert_eq!(
            g_lit.signature,
            super::super::changes::raw_entity_signature(&loaded.entities[&lit])
        );
    }
}
