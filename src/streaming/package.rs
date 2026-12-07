use super::PAGE_BYTES;
use anyhow::{Result, ensure};
use std::{
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

/// Monotonic identity for a pinned stream root buffer, avoiding raw `Arc::as_ptr()` keys
/// and allowing zero-copy root re-ownership when rotating streaming pools.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RootId(pub u64);

impl RootId {
    pub fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

fn fresh_root_owner() -> Arc<()> {
    Arc::new(())
}

/// Compile-time 256-entry IEEE 802.3 CRC32 lookup table.
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Standard IEEE 802.3 CRC32 checksum for `.pages` read integrity verification.
pub(crate) fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc = (crc >> 8) ^ CRC32_TABLE[((crc ^ u32::from(b)) & 0xff) as usize];
    }
    !crc
}

/// Level 0 is pinned. Other levels are immutable aligned file ranges, coarse to fine.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Part {
    pub root: Arc<[u8]>,
    #[serde(skip, default = "RootId::next")]
    pub root_id: RootId,
    #[serde(skip, default = "fresh_root_owner")]
    pub root_owner: Arc<()>,
    pub levels: Vec<Level>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    inline: Vec<Option<usize>>,
}

impl PartialEq for Part {
    fn eq(&self, other: &Self) -> bool {
        self.root == other.root && self.levels == other.levels && self.inline == other.inline
    }
}
impl Eq for Part {}

#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Level {
    pub offset: u64,
    pub bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crc32: Option<u32>,
    /// Per-64 KiB physical page CRC32 checksums for multi-page levels (`bytes > PAGE_BYTES`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub page_crc32: Vec<u32>,
}

impl Level {
    /// Expected CRC32 checksum for physical page `page_idx` within this level, if recorded.
    pub fn crc32_for_page(&self, page_idx: usize) -> Option<u32> {
        if !self.page_crc32.is_empty() {
            self.page_crc32.get(page_idx).copied()
        } else if page_idx == 0 && self.bytes <= PAGE_BYTES {
            self.crc32
        } else {
            None
        }
    }
}
impl Part {
    pub(super) fn root_offset(&self, level: usize) -> Option<usize> {
        match level {
            0 => Some(0),
            n => self.inline.get(n - 1).copied().flatten(),
        }
    }
}
const INDEX_BYTES: u64 = 64 * 1024 * 1024;
#[derive(Clone)]
pub struct Package {
    pub path: PathBuf,
    pub parts: Vec<Part>,
}
impl Package {
    /// Give a new page pool distinct root identities & retirement owners with zero byte copies.
    pub(crate) fn fresh_root_owners(&self) -> Self {
        Self {
            path: self.path.clone(),
            parts: self
                .parts
                .iter()
                .cloned()
                .map(|mut part| {
                    part.root_id = RootId::next();
                    part.root_owner = Arc::new(());
                    part
                })
                .collect(),
        }
    }
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path.with_extension("index"))?;
        ensure!(
            file.metadata()?.len() <= INDEX_BYTES,
            "oversized streaming index"
        );
        let parts: Vec<Part> =
            serde_json::from_reader(std::io::BufReader::new(file.take(INDEX_BYTES)))?;
        let length = path.metadata()?.len();
        ensure!(
            (1..=super::feedback::MAX_UNITS).contains(&parts.len()),
            "invalid stream index"
        );
        for p in &parts {
            ensure!(
                !p.root.is_empty()
                    && p.root.len() <= PAGE_BYTES
                    && p.root.len().is_multiple_of(4)
                    && p.levels.len() <= u8::MAX as usize,
                "invalid stream root"
            );
            ensure!(
                p.inline.is_empty() || p.inline.len() == p.levels.len(),
                "invalid inline level table"
            );
            for (i, l) in p.levels.iter().enumerate() {
                if let Some(word) = p.root_offset(i + 1) {
                    ensure!(
                        l.bytes > 0
                            && l.bytes.is_multiple_of(4)
                            && word
                                .checked_mul(4)
                                .and_then(|start| start.checked_add(l.bytes))
                                .is_some_and(|end| end <= p.root.len()),
                        "invalid inline payload"
                    );
                    continue;
                }
                ensure!(
                    l.offset.is_multiple_of(PAGE_BYTES as u64)
                        && l.bytes > 0
                        && l.bytes.is_multiple_of(4)
                        && l.offset
                            .checked_add(l.bytes as u64)
                            .is_some_and(|end| end <= length),
                    "invalid stream range"
                );
            }
        }
        Ok(Self {
            path: path.to_owned(),
            parts,
        })
    }
    /// Cook into a sibling temporary file before publishing the immutable package.
    pub fn cook(path: &Path, parts: Vec<Vec<Vec<u8>>>) -> Result<Self> {
        let dir = path.parent().unwrap_or(Path::new("."));
        std::fs::create_dir_all(dir)?;
        let mut out = tempfile::NamedTempFile::new_in(dir)?;
        let mut offset = 0;
        let mut manifest = Vec::new();
        ensure!(
            (1..=super::feedback::MAX_UNITS).contains(&parts.len()),
            "invalid number of streaming units"
        );
        for levels in parts {
            ensure!(
                (1..=256).contains(&levels.len()),
                "expected a root and up to 255 detail levels"
            );
            let mut iter = levels.into_iter();
            let mut root = iter
                .next()
                .ok_or_else(|| anyhow::anyhow!("missing streaming root"))?;
            ensure!(
                !root.is_empty() && root.len() <= PAGE_BYTES && root.len().is_multiple_of(4),
                "invalid root page"
            );
            let mut ranges = Vec::new();
            let mut inline = Vec::new();
            for bytes in iter {
                ensure!(
                    !bytes.is_empty() && bytes.len().is_multiple_of(4),
                    "invalid stream level"
                );
                if bytes.len() <= 256 && root.len() + bytes.len() <= PAGE_BYTES {
                    inline.push(Some(root.len() / 4));
                    ranges.push(Level {
                        offset: 0,
                        bytes: bytes.len(),
                        crc32: None,
                        page_crc32: Vec::new(),
                    });
                    root.extend(bytes);
                    continue;
                }
                inline.push(None);
                let (checksum, page_crc32) = if bytes.len() <= PAGE_BYTES {
                    (Some(crc32(&bytes)), Vec::new())
                } else {
                    (None, bytes.chunks(PAGE_BYTES).map(crc32).collect())
                };
                ranges.push(Level {
                    offset,
                    bytes: bytes.len(),
                    crc32: checksum,
                    page_crc32,
                });
                out.write_all(&bytes)?;
                offset += (bytes.len().div_ceil(PAGE_BYTES) * PAGE_BYTES) as u64;
                out.as_file_mut().set_len(offset)?;
                out.seek(SeekFrom::Start(offset))?;
            }
            manifest.push(Part {
                root: root.into(),
                root_id: RootId::next(),
                root_owner: Arc::new(()),
                levels: ranges,
                inline,
            });
        }
        let mut index = tempfile::NamedTempFile::new_in(dir)?;
        serde_json::to_writer(&mut index, &manifest)?;
        ensure!(
            index.as_file().metadata()?.len() <= INDEX_BYTES,
            "oversized streaming index"
        );
        publish_immutable(out, path)?;
        publish_immutable(index, &path.with_extension("index"))?;
        Ok(Self {
            path: path.to_owned(),
            parts: manifest,
        })
    }
}
fn publish_immutable(file: tempfile::NamedTempFile, path: &Path) -> Result<()> {
    if let Err(mut e) = file.persist_noclobber(path) {
        if e.error.kind() != std::io::ErrorKind::AlreadyExists {
            return Err(e.into());
        }
        let hash = |f: &mut std::fs::File| -> Result<_> {
            use sha2::{Digest, Sha256};
            f.rewind()?;
            let mut digest = Sha256::new();
            std::io::copy(f, &mut digest)?;
            Ok(digest.finalize())
        };
        ensure!(
            hash(e.file.as_file_mut())? == hash(&mut std::fs::File::open(path)?)?,
            "a different stream package already owns this filename"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_root_owners_is_zero_copy_and_levels_record_crc32() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("crc.pages");
        let root = vec![1u8; 64];
        let fine = (0..1024u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let pkg = Package::cook(&path, vec![vec![root, fine.clone()]])?;
        assert_eq!(pkg.parts[0].levels[0].crc32, Some(crc32(&fine)));

        let rotated = pkg.fresh_root_owners();
        assert!(
            Arc::ptr_eq(&pkg.parts[0].root, &rotated.parts[0].root),
            "fresh_root_owners must share root bytes without copying"
        );
        assert_ne!(pkg.parts[0].root_id, rotated.parts[0].root_id);
        assert!(!Arc::ptr_eq(
            &pkg.parts[0].root_owner,
            &rotated.parts[0].root_owner
        ));
        Ok(())
    }
}
