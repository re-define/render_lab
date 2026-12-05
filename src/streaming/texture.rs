//! Offline RGBA8 tile pyramid. The ECS texture holds the always-resident coarse image.
use crate::scene::Texture;
use anyhow::{Context, Result, ensure};
use image::{RgbaImage, imageops};
use serde::{Deserialize, Serialize};
use std::{
    io::Write,
    path::{Path, PathBuf},
};

pub const TILE: u32 = 256;
pub const TAIL: u32 = 64;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TexturePages {
    pub package: PathBuf,
    pub extent: [u32; 2],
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
    fn mip_chain_bytes(base: [u32; 2], skip_base: bool) -> usize {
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
    pub(crate) fn validate_package(&self, package: &super::Package) -> Result<()> {
        ensure!(
            package.parts.len() == self.tile_count(),
            "texture page count mismatch in {}",
            self.package.display()
        );
        let mut parts = package.parts.iter();
        for [w, h] in self.levels() {
            for y in (0..h).step_by(TILE as usize) {
                for x in (0..w).step_by(TILE as usize) {
                    let part = parts.next().unwrap();
                    let size = (TILE.min(w - x) * TILE.min(h - y) * 4) as usize;
                    ensure!(
                        part.levels.len() == 1 && part.levels[0].bytes == size,
                        "invalid tile payload in {}",
                        self.package.display()
                    );
                }
            }
        }
        Ok(())
    }
    pub fn cook(path: &Path, mut image: RgbaImage) -> Result<()> {
        let extent = [image.width(), image.height()];
        ensure!(
            extent.iter().all(|v| *v > 0 && *v <= 16384),
            "unsupported texture extent"
        );
        let spec = Self {
            extent,
            package: path.into(),
            tail_mips: Default::default(),
        };
        let mut units = Vec::new();
        for [w, h] in spec.levels() {
            for ty in 0..h.div_ceil(TILE) {
                for tx in 0..w.div_ceil(TILE) {
                    let (x, y) = (tx * TILE, ty * TILE);
                    let data = imageops::crop_imm(&image, x, y, TILE.min(w - x), TILE.min(h - y))
                        .to_image()
                        .into_raw();
                    units.push(vec![vec![0; 4], data]);
                }
            }
            image = imageops::resize(
                &image,
                (w / 2).max(1),
                (h / 2).max(1),
                imageops::FilterType::Triangle,
            );
        }
        if !units.is_empty() {
            super::Package::cook(path, units)?;
        }
        let mut tail =
            tempfile::NamedTempFile::new_in(path.parent().context("missing texture directory")?)?;
        for v in [extent[0], extent[1], image.width(), image.height()] {
            tail.write_all(&v.to_le_bytes())?;
        }
        loop {
            tail.write_all(image.as_raw())?;
            let (w, h) = image.dimensions();
            if w == 1 && h == 1 {
                break;
            }
            image = imageops::resize(
                &image,
                (w / 2).max(1),
                (h / 2).max(1),
                imageops::FilterType::Triangle,
            );
        }
        tail.persist(path.with_extension("tail"))?;
        Ok(())
    }
    pub fn open(path: &Path) -> Result<(Texture, Option<Self>)> {
        let bytes = std::fs::read(path.with_extension("tail"))
            .with_context(|| format!("cook the texture pyramid for {}", path.display()))?;
        ensure!(
            bytes.len() >= 16 && bytes.len() <= 16 + (TAIL * TAIL * 8) as usize,
            "invalid texture tail"
        );
        let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        let (w, h) = (word(2), word(3));
        ensure!(
            (1..=TAIL).contains(&w) && (1..=TAIL).contains(&h),
            "invalid texture tail extent"
        );
        let length = Self::mip_chain_bytes([w, h], false);
        ensure!(bytes.len() == 16 + length, "truncated texture mip tail");
        let end = 16 + (w * h * 4) as usize;
        let tex = Texture {
            width: w,
            height: h,
            rgba: bytes[16..end].to_vec(),
        };
        tex.validate()?;
        let spec = Self {
            extent: [word(0), word(1)],
            package: path.into(),
            tail_mips: bytes[end..].into(),
        };
        ensure!(
            spec.extent.iter().all(|v| *v > 0 && *v <= 16384),
            "invalid virtual texture size"
        );
        ensure!(
            spec.tail_extent() == [tex.width, tex.height],
            "texture tail extent mismatch"
        );
        Ok((tex, (spec.tile_count() > 0).then_some(spec)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn odd_extents_keep_edge_tiles_and_open_only_the_tail() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("odd.pages");
        let image = RgbaImage::from_fn(513, 131, |x, y| image::Rgba([x as u8, y as u8, 0, 255]));
        TexturePages::cook(&path, image)?;
        let package = super::super::Package::open(&path)?;
        let (tail, spec) = TexturePages::open(&path)?;
        let spec = spec.unwrap();
        assert_eq!(spec.tile_count(), package.parts.len());
        assert_eq!(package.parts[2].levels[0].bytes, 131 * 4);
        assert_eq!([tail.width, tail.height], [64, 16]);
        std::fs::remove_file(&path)?;
        assert_eq!(TexturePages::open(&path)?.0.rgba, tail.rgba);
        Ok(())
    }
}
