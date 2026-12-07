//! Persistent, corruption-checked Vulkan pipeline cache with concurrent merge-on-save.
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};
use vulkanalia::prelude::v1_4::*;

const MAGIC: &[u8; 8] = b"RLPC\x01\x00\x00\x00";
const MAX_CACHE_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy)]
pub(super) struct CacheDeviceKey {
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub uuid: [u8; 16],
}

pub(super) struct PipelineCache {
    raw: vk::PipelineCache,
    path: Option<PathBuf>,
    key: CacheDeviceKey,
    compiled: AtomicUsize,
    flushed: AtomicUsize,
    persist_lock: Mutex<()>,
}

impl PipelineCache {
    pub(super) fn open(
        dev: &vulkanalia::Device,
        props: &vk::PhysicalDeviceProperties,
    ) -> Result<Self> {
        let key = CacheDeviceKey {
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            driver_version: props.driver_version,
            uuid: *props.pipeline_cache_uuid,
        };
        let path = cache_file_path(&key);
        let initial = path
            .as_deref()
            .and_then(|p| read_validated_blob(p, &key).ok());
        let raw = unsafe {
            if let Some(bytes) = initial.as_deref() {
                let info = vk::PipelineCacheCreateInfo::builder().initial_data(bytes);
                dev.create_pipeline_cache(&info, None).or_else(|_| {
                    dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                })?
            } else {
                dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)?
            }
        };
        Ok(Self {
            raw,
            path,
            key,
            compiled: AtomicUsize::new(0),
            flushed: AtomicUsize::new(0),
            persist_lock: Mutex::new(()),
        })
    }

    pub(super) fn raw(&self) -> vk::PipelineCache {
        self.raw
    }

    pub(super) fn record_compilation(&self) {
        self.compiled.fetch_add(1, Ordering::Relaxed);
    }

    /// Incrementally persist newly compiled pipelines to disk right after warmup batches
    /// so compiled shader binaries survive abnormal exit or crashes.
    pub(super) fn flush_if_dirty(&self, dev: &vulkanalia::Device) {
        if self.raw == vk::PipelineCache::null() {
            return;
        }
        let current = self.compiled.load(Ordering::Relaxed);
        if current <= self.flushed.load(Ordering::Relaxed) {
            return;
        }
        let Some(path) = self.path.as_deref() else {
            return;
        };
        let Ok(_guard) = self.persist_lock.try_lock() else {
            return;
        };
        if self.persist(dev, path).is_ok() {
            self.flushed.store(current, Ordering::Relaxed);
        }
    }

    pub(super) fn flush_and_destroy(&mut self, dev: &vulkanalia::Device) {
        if self.raw == vk::PipelineCache::null() {
            return;
        }
        let current = self.compiled.load(Ordering::Relaxed);
        if current > self.flushed.load(Ordering::Relaxed)
            && let Some(path) = self.path.as_deref()
        {
            let _guard = self.persist_lock.lock().unwrap_or_else(|e| e.into_inner());
            let _ = self.persist(dev, path);
            self.flushed.store(current, Ordering::Relaxed);
        }
        unsafe {
            dev.destroy_pipeline_cache(self.raw, None);
        }
        self.raw = vk::PipelineCache::null();
    }

    fn persist(&self, dev: &vulkanalia::Device, path: &Path) -> Result<()> {
        unsafe {
            if let Ok(existing) = read_validated_blob(path, &self.key) {
                let info = vk::PipelineCacheCreateInfo::builder().initial_data(&existing);
                if let Ok(disk_cache) = dev.create_pipeline_cache(&info, None) {
                    let _ = dev.merge_pipeline_caches(self.raw, &[disk_cache]);
                    dev.destroy_pipeline_cache(disk_cache, None);
                }
            }
            let raw = dev.get_pipeline_cache_data(self.raw)?;
            if raw.len() < 32 || raw.len() > MAX_CACHE_BYTES {
                return Ok(());
            }
            let Some(parent) = path.parent() else {
                return Ok(());
            };
            fs::create_dir_all(parent)?;
            let encoded = encode_envelope(&raw);
            let mut temp = tempfile::NamedTempFile::new_in(parent)?;
            temp.write_all(&encoded)?;
            let _ = temp.persist(path);
        }
        Ok(())
    }
}

fn cache_file_path(key: &CacheDeviceKey) -> Option<PathBuf> {
    let dir = match std::env::var_os("RENDER_LAB_PIPELINE_CACHE") {
        Some(val) if val == "0" || val == "off" => return None,
        Some(custom) => PathBuf::from(custom),
        None => std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join("RenderLab")
            .join("pipeline-cache-v1"),
    };
    let mut uuid_hex = String::with_capacity(32);
    for b in key.uuid {
        use std::fmt::Write as _;
        let _ = write!(&mut uuid_hex, "{b:02x}");
    }
    Some(dir.join(format!(
        "{:08x}-{:08x}-{:08x}-{uuid_hex}.vkcache",
        key.vendor_id, key.device_id, key.driver_version
    )))
}

fn encode_envelope(raw: &[u8]) -> Vec<u8> {
    let digest = Sha256::digest(raw);
    let mut out = Vec::with_capacity(40 + raw.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&digest);
    out.extend_from_slice(raw);
    out
}

fn read_validated_blob(path: &Path, key: &CacheDeviceKey) -> Result<Vec<u8>> {
    let bytes = fs::read(path)?;
    validate_envelope(&bytes, key)
}

fn validate_envelope(bytes: &[u8], key: &CacheDeviceKey) -> Result<Vec<u8>> {
    ensure!(
        (72..=40 + MAX_CACHE_BYTES).contains(&bytes.len()),
        "invalid pipeline cache envelope size"
    );
    ensure!(&bytes[..8] == MAGIC, "invalid pipeline cache magic");
    let raw = &bytes[40..];
    let digest = Sha256::digest(raw);
    ensure!(
        digest.as_slice() == &bytes[8..40],
        "pipeline cache checksum mismatch"
    );
    let header_len = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    let header_ver = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    let vendor_id = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    let device_id = u32::from_le_bytes(raw[12..16].try_into().unwrap());
    ensure!(
        header_len >= 32
            && header_len <= raw.len()
            && header_ver == vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32
            && vendor_id == key.vendor_id
            && device_id == key.device_id
            && raw[16..32] == key.uuid,
        "pipeline cache header does not match active Vulkan device"
    );
    Ok(raw.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelope_roundtrips_and_rejects_corruption_or_device_mismatch() {
        let key = CacheDeviceKey {
            vendor_id: 0x10de,
            device_id: 0x2f04,
            driver_version: 0x0059_0000,
            uuid: [7u8; 16],
        };
        let mut fake_vk = vec![0u8; 64];
        fake_vk[0..4].copy_from_slice(&32u32.to_le_bytes());
        fake_vk[4..8]
            .copy_from_slice(&(vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32).to_le_bytes());
        fake_vk[8..12].copy_from_slice(&key.vendor_id.to_le_bytes());
        fake_vk[12..16].copy_from_slice(&key.device_id.to_le_bytes());
        fake_vk[16..32].copy_from_slice(&key.uuid);

        let encoded = encode_envelope(&fake_vk);
        assert_eq!(validate_envelope(&encoded, &key).unwrap(), fake_vk);

        let mut corrupted = encoded.clone();
        *corrupted.last_mut().unwrap() ^= 0x55;
        assert!(validate_envelope(&corrupted, &key).is_err());

        let other_device = CacheDeviceKey {
            device_id: 0x1234,
            ..key
        };
        assert!(validate_envelope(&encoded, &other_device).is_err());
    }
}
