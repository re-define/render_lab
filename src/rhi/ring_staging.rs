//! Mapped upload ranges are pinned by frame slots until every consuming queue retires.
use super::stream_pool::BufferRange;
use super::*;
use std::ptr::NonNull;

const CAPACITY: u64 = 32 << 20;

pub(super) struct Mapping {
    buffer: Arc<Buffer>,
    ptr: NonNull<u8>,
}
// The RHI owner alone writes non-overlapping reserved ranges through &mut RingStaging.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}
impl Mapping {
    pub fn open(buffer: Arc<Buffer>) -> Result<Self> {
        let ptr = buffer.map_staging()?;
        Ok(Self { buffer, ptr })
    }
    /// Caller reserves a disjoint coherent interval and owns its CPU write before submission.
    pub fn write(&mut self, offset: u64, data: &[u8]) {
        assert!(offset <= self.buffer.size && data.len() as u64 <= self.buffer.size - offset);
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.ptr.as_ptr().add(offset as usize),
                data.len(),
            );
        }
    }
}
impl Drop for Mapping {
    fn drop(&mut self) {
        self.buffer.unmap_staging();
    }
}

#[derive(Default)]
pub(super) struct RingStaging {
    mapping: Option<Mapping>,
    head: u64,
    live: VecDeque<(u64, Weak<BufferRange>)>,
}
fn reserve(head: u64, tail: u64, capacity: u64, bytes: u64, alignment: u64) -> Option<(u64, u64)> {
    let mut start = head.checked_next_multiple_of(alignment)?;
    if (start % capacity).checked_add(bytes)? > capacity {
        start = start.checked_next_multiple_of(capacity)?;
    }
    let end = start.checked_add(bytes)?;
    (end.checked_sub(tail)? <= capacity).then_some((start, end))
}

impl RingStaging {
    pub fn upload(&mut self, gpu: &Arc<Gpu>, data: &[u8]) -> Result<Arc<BufferRange>> {
        let bytes = data.len() as u64;
        ensure!(bytes > 0, "empty stream upload");
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER;
        while self
            .live
            .front()
            .is_some_and(|(_, range)| range.strong_count() == 0)
        {
            self.live.pop_front();
        }
        if self.live.is_empty() {
            self.head = 0;
        }
        let tail = self.live.front().map_or(0, |(start, _)| *start);
        let alignment = gpu.limits.min_storage_buffer_offset_alignment.max(4);
        if let Some((start, end)) = reserve(self.head, tail, CAPACITY, bytes, alignment) {
            if self.mapping.is_none() {
                match Buffer::new(
                    gpu,
                    CAPACITY,
                    usage,
                    false,
                    Class::Infrastructure.named("Stream upload ring"),
                ) {
                    Ok(buffer) => {
                        self.mapping = Some(Mapping::open(Arc::new(buffer))?);
                    }
                    Err(e) if slot::memory_pressure(&e) => (),
                    Err(e) => return Err(e),
                }
            }
            if let Some(map) = &mut self.mapping {
                let offset = start % CAPACITY;
                // reserve excludes every live range, including across wrap and out-of-order drops.
                map.write(offset, data);
                let range = BufferRange::staging(map.buffer.clone(), offset, bytes);
                self.live.push_back((start, Arc::downgrade(&range)));
                self.head = end;
                return Ok(range);
            }
        }
        let mut b = Buffer::new(
            gpu,
            bytes,
            usage,
            false,
            Class::Transient.named("Stream upload overflow"),
        )?;
        b.mapped(|out| {
            out.copy_from_slice(data);
            Ok(())
        })?;
        Ok(BufferRange::staging(Arc::new(b), 0, bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::reserve;
    #[test]
    fn wrap_and_alignment_never_overlap_an_in_flight_slice() {
        assert_eq!(reserve(12, 4, 16, 5, 4), None);
        assert_eq!(reserve(12, 8, 16, 5, 4), Some((16, 21)));
        assert_eq!(reserve(21, 16, 16, 8, 4), Some((24, 32)));
        assert_eq!(reserve(32, 16, 16, 1, 4), None);
        assert_eq!(reserve(u64::MAX, u64::MAX, 16, 4, 4), None);
    }
}
