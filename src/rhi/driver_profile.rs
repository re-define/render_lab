//! Attribute allocator and destructor calls on the preparation thread to one logical buffer.
use std::{cell::Cell, time::Instant};

#[derive(Clone, Copy, Default)]
pub(super) struct Calls {
    pub create_buffer_ms: f64,
    pub buffers_created: usize,
    pub buffers_destroyed: usize,
    pub allocate_memory_ms: f64,
    pub bind_memory_ms: f64,
    pub destroy_buffer_ms: f64,
    pub free_memory_ms: f64,
}

thread_local! { static ACTIVE: Cell<Option<Calls>> = const { Cell::new(None) }; }

pub(super) fn capture<T>(work: impl FnOnce() -> T) -> (T, Calls) {
    ACTIVE.with(|slot| {
        let previous = slot.replace(Some(Calls::default()));
        struct Restore<'a>(&'a Cell<Option<Calls>>, Option<Calls>);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let _restore = Restore(slot, previous);
        (work(), slot.get().unwrap())
    })
}

#[inline]
pub(super) fn measure<T>(
    field: impl FnOnce(&mut Calls) -> &mut f64,
    work: impl FnOnce() -> T,
) -> T {
    ACTIVE.with(|slot| {
        let Some(mut calls) = slot.get() else {
            return work();
        };
        let start = Instant::now();
        let result = work();
        *field(&mut calls) += start.elapsed().as_secs_f64() * 1000.;
        slot.set(Some(calls));
        result
    })
}
