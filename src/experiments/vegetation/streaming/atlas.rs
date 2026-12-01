//! A bounded physical tile pool shared by virtual materials. Each in-flight image has its own copy history.
use super::texture::{INTERIOR, PIN_SIZE, TEXTURES, TILES};
use crate::{
    rdg::{AtlasMapping, ImageDesc, ImageFormat, Op, Resource, Storage, TileCopy},
    render::FrameGraph,
    streaming::PAGE_BYTES,
};
use std::cmp::Reverse;

const COLUMNS: usize = 4;
const ROWS: usize = 3;
const LARGE: usize = COLUMNS * ROWS;
const PITCH: usize = INTERIOR + 2;

#[derive(Default)]
pub(super) struct TilePool {
    owner: std::sync::Arc<()>,
    large: [Option<usize>; LARGE],
}

impl TilePool {
    fn assign(&mut self, units: &[[u32; 4]], priority: impl Fn(usize) -> u32) {
        let mut candidates = Vec::new();
        for tex in TEXTURES {
            for mip in 0..tex.levels() {
                if (tex.size >> mip) < INTERIOR {
                    break;
                }
                let start = tex.offset(mip);
                for (i, unit) in units[start..tex.offset(mip + 1)].iter().enumerate() {
                    let id = start + i;
                    if unit[0] != 0 {
                        candidates.push((
                            Reverse(priority(id)),
                            !self.large.contains(&Some(id)),
                            id,
                        ));
                    }
                }
            }
        }
        candidates.sort_unstable();
        candidates.truncate(LARGE);
        for slot in &mut self.large {
            if slot.is_some_and(|id| !candidates.iter().any(|c| c.2 == id)) {
                *slot = None;
            }
        }
        for (_, _, id) in candidates {
            if !self.large.contains(&Some(id)) {
                *self.large.iter_mut().find(|s| s.is_none()).unwrap() = Some(id);
            }
        }
    }
    pub(super) fn install(
        &mut self,
        g: &mut FrameGraph,
        table: Resource,
        generation: u64,
        units: &mut [[u32; 4]],
        priority: impl Fn(usize) -> u32,
    ) -> Resource {
        self.assign(units, priority);
        let mut spans = Vec::new();
        let mut tiles = vec![None; LARGE];
        let pages = &g.addresses[&table];
        let mut tail_x = 0;
        let mut tail_y = ROWS * PITCH;
        let mut row = 0;
        for tex in TEXTURES {
            for mip in 0..tex.levels() {
                let size = tex.size >> mip;
                let n = size.min(INTERIOR) + 2;
                let start = tex.offset(mip);
                for (i, u) in units[start..tex.offset(mip + 1)].iter_mut().enumerate() {
                    let id = start + i;
                    let (x, y, slot) = if size >= INTERIOR {
                        let Some(s) = self.large.iter().position(|&v| v == Some(id)) else {
                            // The resident disk page may have lost physical texture-cache admission.
                            u[0] = 0;
                            continue;
                        };
                        ((s % COLUMNS) * PITCH, (s / COLUMNS) * PITCH, s)
                    } else {
                        if tail_x + n > COLUMNS * PITCH {
                            tail_x = 0;
                            tail_y += row;
                            row = 0;
                        }
                        let x = tail_x;
                        tail_x += n;
                        row = row.max(n);
                        let slot = tiles.len();
                        tiles.push(None);
                        (x, tail_y, slot)
                    };
                    if size > PIN_SIZE && u[0] == 0 {
                        continue;
                    }
                    tiles[slot] = Some(id as u32);
                    u[3] = x as u32 | ((y as u32) << 16);
                    tile_spans(&mut spans, pages, u, slot, x as u32, y as u32, n as u32);
                }
            }
        }
        debug_assert_eq!(units.len(), TILES);
        let image = g.resource(
            "Shared virtual texture pool",
            Storage::Image(ImageDesc::new(
                [(COLUMNS * PITCH) as u32, (tail_y + row) as u32],
                ImageFormat::Rgba8,
            )),
        );
        g.pass(
            "Upload changed physical tiles",
            Op::UploadAtlas {
                image,
                spans,
                mapping: AtlasMapping {
                    owner: std::sync::Arc::downgrade(&self.owner),
                    generation,
                    tiles,
                },
                preserve: false,
            },
        );
        image
    }
}
fn tile_spans(
    out: &mut Vec<TileCopy>,
    pages: &[crate::rdg::AddressEntry],
    u: &[u32; 4],
    slot: usize,
    x: u32,
    y: u32,
    n: u32,
) {
    let page = (PAGE_BYTES / 4) as u32;
    let mut pos = 0;
    while pos < n * n {
        let word = u[2] + pos;
        let room = (page - word % page).min(n * n - pos);
        let col = pos % n;
        let (w, h) = if col == 0 && room >= n {
            (n, room / n)
        } else {
            (room.min(n - col), 1)
        };
        out.push(TileCopy {
            slot,
            source: pages[(u[1] + word / page) as usize].resource,
            byte_offset: u64::from(word % page) * 4,
            origin: [x + col, y + pos / n],
            extent: [w, h],
        });
        pos += w * h;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stable_physical_slots_are_shared_and_bounded() {
        let mut cache = TilePool::default();
        let mut units = vec![[0; 4]; TILES];
        for u in &mut units[..LARGE] {
            u[0] = 1;
        }
        cache.assign(&units, |_| 1);
        let old = cache.large;
        let ground = TEXTURES[1].first;
        units[ground][0] = 1;
        cache.assign(&units, |i| if i == ground { 9 } else { 1 });
        assert!(cache.large.contains(&Some(ground)));
        assert_eq!(
            cache
                .large
                .iter()
                .zip(old)
                .filter(|(a, b)| **a == *b)
                .count(),
            LARGE - 1
        );
        units[ground][0] = 0;
        cache.assign(&units, |_| 1);
        assert_eq!(cache.large, old);
    }
}
