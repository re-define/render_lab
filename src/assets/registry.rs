//! Content-keyed immutable assets shared by resident sectors. A recycled slot changes
//! generation before it can represent new content. Snapshots keep their own payload Arc.
use std::{collections::BTreeMap, sync::Arc};

#[derive(Debug)]
pub(crate) struct AssetHandle<T> {
    slot: u32,
    generation: u32,
    asset_type: std::marker::PhantomData<fn() -> T>,
}
impl<T> Copy for AssetHandle<T> {}
impl<T> Clone for AssetHandle<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> PartialEq for AssetHandle<T> {
    fn eq(&self, rhs: &Self) -> bool {
        self.bits() == rhs.bits()
    }
}
impl<T> Eq for AssetHandle<T> {}
impl<T> AssetHandle<T> {
    pub fn bits(self) -> u64 {
        u64::from(self.generation) << 32 | u64::from(self.slot)
    }
}
struct Live<K, T> {
    key: K,
    value: Arc<T>,
    leases: usize,
}
struct Slot<K, T> {
    generation: u32,
    live: Option<Live<K, T>>,
}

pub(crate) struct AssetRegistry<K, T> {
    slots: Vec<Slot<K, T>>,
    by_key: BTreeMap<K, AssetHandle<T>>,
    free: Vec<u32>,
}
impl<K, T> Default for AssetRegistry<K, T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            by_key: BTreeMap::new(),
            free: Vec::new(),
        }
    }
}
impl<K: Ord + Clone, T> AssetRegistry<K, T> {
    pub fn acquire(&mut self, key: &K, value: &Arc<T>) -> (AssetHandle<T>, bool) {
        if let Some(&h) = self.by_key.get(key) {
            self.slots[h.slot as usize].live.as_mut().unwrap().leases += 1;
            return (h, false);
        }
        let i = self.free.pop().unwrap_or_else(|| {
            let i = u32::try_from(self.slots.len()).expect("asset slot capacity exceeded");
            self.slots.push(Slot {
                generation: 0,
                live: None,
            });
            i
        });
        let slot = &mut self.slots[i as usize];
        let h = AssetHandle {
            slot: i,
            generation: slot.generation,
            asset_type: std::marker::PhantomData,
        };
        slot.live = Some(Live {
            key: key.clone(),
            value: value.clone(),
            leases: 1,
        });
        self.by_key.insert(key.clone(), h);
        (h, true)
    }
    pub fn get(&self, h: AssetHandle<T>) -> Option<&T> {
        let slot = self.slots.get(h.slot as usize)?;
        if slot.generation != h.generation {
            return None;
        }
        Some(&slot.live.as_ref()?.value)
    }
    /// True when the last valid lease retired and the exported handle can be removed.
    pub fn release(&mut self, h: AssetHandle<T>) -> bool {
        let Some(slot) = self.slots.get_mut(h.slot as usize) else {
            return false;
        };
        if slot.generation != h.generation {
            return false;
        }
        let Some(item) = slot.live.as_mut() else {
            return false;
        };
        item.leases -= 1;
        if item.leases != 0 {
            return false;
        }
        self.by_key.remove(&item.key);
        slot.live = None;
        // The upper four bits are reserved by the world's runtime resource namespaces.
        if slot.generation < 0x0fff_ffff {
            slot.generation += 1;
            self.free.push(h.slot);
        }
        true
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn old_handle_cannot_release_reused_slot() {
        let mut r = AssetRegistry::default();
        let a = Arc::new(42);
        let (h, new) = r.acquire(&1, &a);
        assert!(new);
        let (h2, new) = r.acquire(&1, &a);
        assert_eq!(h, h2);
        assert!(!new);
        assert!(!r.release(h));
        assert_eq!(r.get(h), Some(&42));
        assert!(r.release(h2));
        let (next, _) = r.acquire(&2, &a);
        assert_ne!(h, next);
        assert!(r.get(h).is_none());
        assert!(!r.release(h));
        assert_eq!(r.get(next), Some(&42));
    }
}
