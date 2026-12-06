//! Virtual texture tile-pyramid metadata stored in scene entities (format-aware, L0 pure data).
use super::Texture;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const TILE: u32 = 256;
pub const TAIL: u32 = 64;

/// Pixel/block encoding of virtual texture tiles stored in a `.pages` pyramid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TileFormat {
    #[default]
    Rgba8,
    Bc7,
    Bc5,
}

impl TileFormat {
    /// Byte size of one rectangular tile of extent `(width, height)` in this format.
    pub fn tile_bytes(self, width: u32, height: u32) -> usize {
        match self {
            Self::Rgba8 => (width as usize) * (height as usize) * 4,
            // BC7 & BC5 encode 4x4 texel blocks as 16 bytes each.
            Self::Bc7 | Self::Bc5 => {
                (width.div_ceil(4) as usize) * (height.div_ceil(4) as usize) * 16
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TexturePages {
    pub package: PathBuf,
    pub extent: [u32; 2],
    #[serde(default)]
    pub format: TileFormat,
    pub(crate) tail_mips: std::sync::Arc<[u8]>,
}

impl TexturePages {
    pub fn levels(&self) -> impl Iterator<Item = [u32; 2]> {
        std::iter::successors(Some(self.extent), |e| Some(e.map(|v| (v / 2).max(1))))
            .take_while(|e| e[0].max(e[1]) > TAIL)
    }

    pub fn tile_count(&self) -> usize {
        self.levels()
            .map(|[w, h]| (w.div_ceil(TILE) * h.div_ceil(TILE)) as usize)
            .sum()
    }

    pub fn tail_extent(&self) -> [u32; 2] {
        self.levels()
            .last()
            .map_or(self.extent, |e| e.map(|v| (v / 2).max(1)))
    }

    pub(crate) fn mip_chain_bytes(base: [u32; 2], skip_base: bool) -> usize {
        std::iter::successors(Some(base), |&[w, h]| {
            (w != 1 || h != 1).then(|| [(w / 2).max(1), (h / 2).max(1)])
        })
        .skip(usize::from(skip_base))
        .map(|[w, h]| (w * h * 4) as usize)
        .sum()
    }

    pub(crate) fn validate_tail(&self, tail: &Texture) -> Result<()> {
        ensure!(
            self.extent.iter().all(|v| *v > 0 && *v <= 16384),
            "invalid virtual extent"
        );
        ensure!(
            self.levels().next().is_some(),
            "virtual texture has no detail levels"
        );
        let [w, h] = self.tail_extent();
        ensure!(
            [w, h] == [tail.width, tail.height],
            "invalid resident tail extent"
        );
        ensure!(
            Self::mip_chain_bytes([w, h], true) == self.tail_mips.len(),
            "invalid resident mip chain"
        );
        tail.validate()
    }
}
