//! Vulkan external-memory & timeline-semaphore import bridge for DirectStorage staging batches.
use crate::streaming::directstorage::{Batch, Page};
use anyhow::{Context, Result, ensure};
use std::{ffi::c_void, ptr::NonNull, sync::Arc};
use vulkanalia::vk::{self, Handle};

unsafe extern "C" {
    fn lab_storage_import(
        page: *mut c_void,
        device: u64,
        out: *mut *mut c_void,
        buffer: *mut u64,
        sem: *mut u64,
    ) -> i32;
    fn lab_storage_unimport(import: *mut c_void);
}

struct SharedImport {
    handle: NonNull<c_void>,
    buffer: vk::Buffer,
    semaphore: vk::Semaphore,
}

// Concurrent command recorders only borrow the handles. Destruction follows slot retirement.
unsafe impl Send for SharedImport {}
unsafe impl Sync for SharedImport {}

impl Drop for SharedImport {
    fn drop(&mut self) {
        unsafe { lab_storage_unimport(self.handle.as_ptr()) }
    }
}

pub(super) struct Imported {
    _resource: Arc<SharedImport>,
    _batch: Arc<Batch>,
    pub buffer: vk::Buffer,
    pub semaphore: vk::Semaphore,
    pub point: u64,
    pub offset: u64,
    pub capacity: u64,
}

pub(super) fn import_page(page: &Page, device: vk::Device) -> Result<Imported> {
    let resource =
        page.batch
            .get_or_import_raw(device.as_raw() as u64, |batch_handle, dev_raw| {
                let (mut handle, mut buf, mut sem) = (std::ptr::null_mut(), 0, 0);
                let rc = unsafe {
                    lab_storage_import(batch_handle, dev_raw, &mut handle, &mut buf, &mut sem)
                };
                ensure!(
                    rc == 0,
                    "Vulkan import of DirectStorage buffer or fence failed ({rc})"
                );
                Ok(SharedImport {
                    handle: NonNull::new(handle).context("empty storage import")?,
                    buffer: vk::Buffer::from_raw(buf),
                    semaphore: vk::Semaphore::from_raw(sem),
                })
            })?;
    Ok(Imported {
        buffer: resource.buffer,
        semaphore: resource.semaphore,
        point: page.batch.point(),
        offset: page.offset,
        capacity: page.batch.capacity(),
        _batch: page.batch.clone(),
        _resource: resource,
    })
}
