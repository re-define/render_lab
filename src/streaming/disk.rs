use super::{Key, ReadJob, Staged};
use anyhow::{Context, Result};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
};
#[repr(align(64))]
struct Block([u8; super::PAGE_BYTES]);

/// Admission already owns one Permit per page. A host payload holds that same
/// permit through its last frame reference, including failed or cancelled reads.
#[derive(Default)]
pub(super) struct PageSlabPool {
    free: std::sync::Mutex<Vec<Box<Block>>>,
}
pub(crate) struct PooledPage {
    block: Option<Box<Block>>,
    len: usize,
    permit: Arc<super::Permit>,
}
impl std::ops::Deref for PooledPage {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.block.as_ref().unwrap().0[..self.len]
    }
}
const MAX_CACHED_HOST_SLABS: usize = 128;

impl Drop for PooledPage {
    fn drop(&mut self) {
        if let Some(block) = self.block.take() {
            let mut free = self
                .permit
                .slabs
                .free
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if free.len() < MAX_CACHED_HOST_SLABS {
                free.push(block);
            }
        }
    }
}
impl PooledPage {
    fn read(
        file: &mut File,
        permit: Arc<super::Permit>,
        len: usize,
        expected_crc32: Option<u32>,
    ) -> Result<Arc<Self>> {
        anyhow::ensure!(
            len <= super::PAGE_BYTES,
            "stream range exceeds a physical page"
        );
        let block = permit
            .slabs
            .free
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_else(|| Box::new(Block([0; super::PAGE_BYTES])));
        let mut page = Self {
            block: Some(block),
            len,
            permit,
        };
        let slice = &mut page.block.as_mut().unwrap().0[..len];
        file.read_exact(slice)?;
        if let Some(expected) = expected_crc32 {
            let actual = super::package::crc32(slice);
            anyhow::ensure!(
                actual == expected,
                "corrupt streaming page payload (crc32 mismatch: expected {expected:#010x}, got {actual:#010x})"
            );
        }
        Ok(Arc::new(page))
    }
}
#[derive(Clone)]
pub(crate) enum Upload {
    Host(Arc<PooledPage>),
    #[cfg(lab_directstorage)]
    Direct(Arc<super::directstorage::Page>),
}
impl Upload {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Host(data) => data.len(),
            #[cfg(lab_directstorage)]
            Self::Direct(page) => page.bytes,
        }
    }
}
#[derive(Default)]
struct Reader {
    file: Option<File>,
    #[cfg(lab_directstorage)]
    direct: Option<super::directstorage::Reader>,
    #[cfg(lab_directstorage)]
    attempted: bool,
}
type Output = mpsc::Sender<(Key, Result<Staged, String>)>;

impl Reader {
    fn read_file(&mut self, path: &Path, jobs: Vec<ReadJob>, send: &Output) {
        let mut cursor = None;
        for (key, range, _, permit) in jobs {
            let result = (|| -> Result<Staged> {
                if self.file.is_none() {
                    self.file = Some(File::open(path).context("open streaming package")?);
                }
                let file = self.file.as_mut().unwrap();
                if cursor != Some(range.offset) {
                    file.seek(SeekFrom::Start(range.offset))?;
                }
                let upload = Upload::Host(PooledPage::read(
                    file,
                    permit.clone(),
                    range.bytes,
                    range.crc32,
                )?);
                Ok(Staged { upload, permit })
            })();
            cursor = if result.is_ok() {
                range.offset.checked_add(range.bytes as u64)
            } else {
                None
            };
            let _ = send.send((key, result.map_err(|e| format!("{e:#}"))));
        }
    }
}
#[cfg(lab_directstorage)]
struct Pending {
    batch: Arc<super::directstorage::Batch>,
    jobs: Vec<ReadJob>,
    file: Arc<Source>,
    reply: Output,
    cancel: Arc<AtomicBool>,
}

/// A package opening has its own globally unique identity, even across multiple Streamers.
pub(super) struct Source {
    pub id: u64,
    pub first: usize,
    pub path: PathBuf,
}

impl Source {
    pub(super) fn new(first: usize, path: PathBuf) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            first,
            path,
        }
    }
}

pub(super) type Batch = Vec<(Arc<Source>, ReadJob)>;

pub(super) struct DiskBatch {
    pub jobs: Batch,
    pub reply: Output,
    pub cancel: Arc<AtomicBool>,
}

/// Single shared background page-I/O worker and bounded host slab pool shared across
/// all `Streamer` instances (Cluster-LOD geometry pages and virtual texture pages).
pub(super) struct DiskIoService {
    jobs: mpsc::SyncSender<DiskBatch>,
    slabs: Arc<PageSlabPool>,
}

impl DiskIoService {
    pub(super) fn shared() -> &'static Self {
        static SERVICE: std::sync::OnceLock<DiskIoService> = std::sync::OnceLock::new();
        SERVICE.get_or_init(|| {
            let (jobs, work) = mpsc::sync_channel::<DiskBatch>(1024);
            std::thread::Builder::new()
                .name("lab-page-io".into())
                .spawn(move || run(work))
                .expect("spawn shared page I/O worker");
            DiskIoService {
                jobs,
                slabs: Arc::new(PageSlabPool::default()),
            }
        })
    }

    pub(super) fn sender(&self) -> mpsc::SyncSender<DiskBatch> {
        self.jobs.clone()
    }

    pub(super) fn slabs(&self) -> Arc<PageSlabPool> {
        self.slabs.clone()
    }
}

/// A primary frame posts one bounded group. Native batches stay in flight while more arrive.
fn run(work: mpsc::Receiver<DiskBatch>) {
    let mut readers = BTreeMap::<u64, (std::sync::Weak<Source>, Reader)>::new();
    #[cfg(lab_directstorage)]
    let mut pending = Vec::<Pending>::new();
    #[cfg(lab_directstorage)]
    let mut trim = false;
    loop {
        #[cfg(lab_directstorage)]
        {
            let mut i = 0;
            while i < pending.len() {
                match pending[i].batch.complete() {
                    Ok(false) => {
                        i += 1;
                        continue;
                    }
                    Ok(true) => {
                        let p = pending.swap_remove(i);
                        if !p.cancel.load(Ordering::Acquire) {
                            for (idx, (key, r, _, permit)) in p.jobs.into_iter().enumerate() {
                                let page = super::directstorage::Page {
                                    batch: p.batch.clone(),
                                    offset: (idx * super::PAGE_BYTES) as u64,
                                    bytes: r.bytes,
                                };
                                let _ = p.reply.send((
                                    key,
                                    Ok(Staged {
                                        upload: Upload::Direct(Arc::new(page)),
                                        permit,
                                    }),
                                ));
                            }
                        }
                    }
                    Err(e) => {
                        let p = pending.swap_remove(i);
                        eprintln!("DirectStorage batch failed, using file staging: {e:#}");
                        if !p.cancel.load(Ordering::Acquire) {
                            readers
                                .entry(p.file.id)
                                .or_insert_with(|| (Arc::downgrade(&p.file), Reader::default()))
                                .1
                                .read_file(&p.file.path, p.jobs, &p.reply);
                        }
                    }
                }
            }
        }
        #[cfg(lab_directstorage)]
        let frame = if !pending.is_empty() || trim {
            let active = !pending.is_empty();
            match work.recv_timeout(std::time::Duration::from_millis(if active {
                1
            } else {
                100
            })) {
                Ok(j) => Some(j),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if !active {
                        for (_, reader) in readers.values_mut() {
                            if let Some(r) = &mut reader.direct {
                                r.trim();
                            }
                        }
                        trim = false;
                    }
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    if active {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                        continue;
                    }
                    None
                }
            }
        } else {
            work.recv().ok()
        };
        #[cfg(not(lab_directstorage))]
        let frame = work.recv().ok();
        let Some(disk_batch) = frame else { break };
        if disk_batch.cancel.load(Ordering::Acquire) {
            continue;
        }
        readers.retain(|_, (owner, _)| owner.strong_count() > 0);
        let mut groups = BTreeMap::new();
        for (file, job) in disk_batch.jobs {
            groups
                .entry((file.id, job.2))
                .or_insert_with(|| (file, Vec::new()))
                .1
                .push(job);
        }
        for ((_, _adapter), (file, mut group)) in groups {
            if disk_batch.cancel.load(Ordering::Acquire) {
                break;
            }
            group.sort_by_key(|job| job.1.offset);
            let mut iter = group.into_iter();
            loop {
                if disk_batch.cancel.load(Ordering::Acquire) {
                    break;
                }
                let jobs: Vec<_> = iter.by_ref().take(64).collect();
                if jobs.is_empty() {
                    break;
                }
                let reader = &mut readers
                    .entry(file.id)
                    .or_insert_with(|| (Arc::downgrade(&file), Reader::default()))
                    .1;
                #[cfg(lab_directstorage)]
                if let Some(adapter) = _adapter {
                    if !reader.attempted {
                        reader.attempted = true;
                        match super::directstorage::Reader::open(&file.path, adapter) {
                            Ok(r) => reader.direct = Some(r),
                            Err(e) => eprintln!("DirectStorage unavailable: {e:#}"),
                        }
                    }
                    if let Some(direct) = &mut reader.direct {
                        let ranges: Vec<_> = jobs.iter().map(|j| j.1).collect();
                        match direct.submit(&ranges) {
                            Ok(batch) => {
                                pending.push(Pending {
                                    batch,
                                    jobs,
                                    file: file.clone(),
                                    reply: disk_batch.reply.clone(),
                                    cancel: disk_batch.cancel.clone(),
                                });
                                trim = true;
                                continue;
                            }
                            Err(e) => {
                                eprintln!("DirectStorage submit failed, using file staging: {e:#}");
                            }
                        }
                    }
                }
                reader.read_file(&file.path, jobs, &disk_batch.reply);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_page_slab_pool_caps_cached_idle_slabs() {
        let pool = Arc::new(PageSlabPool::default());
        let permit = Arc::new(crate::streaming::Permit {
            _owner: Arc::new(()),
            slabs: pool.clone(),
        });
        let mut live = Vec::with_capacity(MAX_CACHED_HOST_SLABS + 32);
        for _ in 0..(MAX_CACHED_HOST_SLABS + 32) {
            live.push(PooledPage {
                block: Some(Box::new(Block([0; crate::streaming::PAGE_BYTES]))),
                len: 0,
                permit: permit.clone(),
            });
        }
        drop(live);
        assert_eq!(pool.free.lock().unwrap().len(), MAX_CACHED_HOST_SLABS);
    }
}
