//! OS-level DirectStorage FFI ownership (pure file-to-staging I/O; zero Vulkan imports).
//! GPU API imports live in `crate::rhi::directstorage`.
use anyhow::{Context, Result, ensure};
use std::{
    any::Any,
    ffi::c_void,
    os::windows::ffi::OsStrExt,
    path::Path,
    ptr::NonNull,
    sync::{Arc, Mutex, Weak},
};

unsafe extern "C" {
    fn lab_storage_budget(adapter: u64, limit: u64) -> u64;
    fn lab_storage_open(dll: *const u16, file: *const u16, luid: u64, out: *mut *mut c_void)
    -> i32;
    fn lab_storage_submit(
        reader: *mut c_void,
        offsets: *const u64,
        sizes: *const u32,
        count: u32,
        out: *mut *mut c_void,
        point: *mut u64,
        capacity: *mut u64,
    ) -> i32;
    fn lab_storage_poll(batch: *mut c_void) -> i32;
    fn lab_storage_trim(reader: *mut c_void);
    fn lab_storage_close(reader: *mut c_void);
    fn lab_storage_drop(page: *mut c_void);
}

pub(crate) fn staging_budget(adapter: [u8; 8], limit: u64) -> u64 {
    unsafe { lab_storage_budget(u64::from_ne_bytes(adapter), limit) }
}

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain(Some(0)).collect()
}

pub(super) struct Reader(NonNull<c_void>);

impl Reader {
    pub fn open(path: &Path, luid: [u8; 8]) -> Result<Self> {
        let dll = std::env::current_exe()?.with_file_name("dstorage.dll");
        let mut p = std::ptr::null_mut();
        let rc = unsafe {
            lab_storage_open(
                wide(&dll.canonicalize()?).as_ptr(),
                wide(&path.canonicalize()?).as_ptr(),
                u64::from_ne_bytes(luid),
                &mut p,
            )
        };
        ensure!(rc >= 0, "DirectStorage initialization HRESULT {rc:#x}");
        Ok(Self(NonNull::new(p).context("empty storage reader")?))
    }

    pub fn submit(&mut self, ranges: &[super::Level]) -> Result<Arc<Batch>> {
        let offsets: Vec<_> = ranges.iter().map(|r| r.offset).collect();
        let sizes: Vec<u32> = ranges
            .iter()
            .map(|r| r.bytes.try_into())
            .collect::<Result<_, _>>()?;
        let (mut p, mut point, mut capacity) = (std::ptr::null_mut(), 0, 0);
        let rc = unsafe {
            lab_storage_submit(
                self.0.as_ptr(),
                offsets.as_ptr(),
                sizes.as_ptr(),
                offsets.len().try_into()?,
                &mut p,
                &mut point,
                &mut capacity,
            )
        };
        ensure!(rc >= 0, "DirectStorage batch submission HRESULT {rc:#x}");
        Ok(Arc::new(Batch {
            handle: NonNull::new(p).context("empty storage batch")?,
            point,
            capacity,
            imported: Mutex::default(),
        }))
    }

    pub fn trim(&mut self) {
        unsafe { lab_storage_trim(self.0.as_ptr()) }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        unsafe { lab_storage_close(self.0.as_ptr()) }
    }
}

pub(crate) struct Batch {
    handle: NonNull<c_void>,
    point: u64,
    capacity: u64,
    imported: Mutex<Option<(u64, Weak<dyn Any + Send + Sync>)>>,
}

// DirectStorage keeps the batch alive through its completion. The RHI imports immutable shared handles.
unsafe impl Send for Batch {}
unsafe impl Sync for Batch {}

impl Batch {
    pub fn complete(&self) -> Result<bool> {
        let rc = unsafe { lab_storage_poll(self.handle.as_ptr()) };
        ensure!(rc >= 0, "DirectStorage batch completion HRESULT {rc:#x}");
        Ok(rc == 0)
    }

    pub(crate) fn raw_handle(&self) -> *mut c_void {
        self.handle.as_ptr()
    }

    pub(crate) fn point(&self) -> u64 {
        self.point
    }

    pub(crate) fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Cache a backend-specific imported external resource (e.g. Vulkan buffer + timeline semaphore)
    /// keyed by opaque backend device handle, keeping `streaming` completely API-agnostic.
    pub(crate) fn get_or_import_raw<T: Send + Sync + 'static>(
        &self,
        device_key: u64,
        init: impl FnOnce(*mut c_void, u64) -> Result<T>,
    ) -> Result<Arc<T>> {
        let mut cache = self.imported.lock().unwrap();
        if let Some((cached_dev, weak)) = &*cache
            && *cached_dev == device_key
            && let Some(any_arc) = weak.upgrade()
            && let Ok(typed) = any_arc.downcast::<T>()
        {
            return Ok(typed);
        }
        let created = Arc::new(init(self.handle.as_ptr(), device_key)?);
        let erased: Arc<dyn Any + Send + Sync> = created.clone();
        *cache = Some((device_key, Arc::downgrade(&erased)));
        Ok(created)
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        unsafe { lab_storage_drop(self.handle.as_ptr()) }
    }
}

pub(crate) struct Page {
    pub batch: Arc<Batch>,
    pub offset: u64,
    pub bytes: usize,
}
