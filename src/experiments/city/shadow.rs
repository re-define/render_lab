//! Static caster heights and prefiltered sun visibility for the two level street receivers.
use crate::scene::{Mesh, Texture};
use glam::{Vec2, Vec3, Vec3Swizzles};
const SIZE: usize = 1792;
const TEXELS_PER_METRE: f32 = 2.;
const SUN_SLOPE: Vec2 = Vec2::new(-0.68, 0.41);
const SUB_SIZE: usize = 2 * SIZE;

pub(super) struct SunDepth {
    heights: Vec<f32>,
    // Four area samples on each street texel. Each byte is visibility at one receiver height.
    street_samples: Vec<u16>,
}

fn street_sample(h: f32) -> u16 {
    let visibility = |receiver: f32| {
        let t = ((receiver + 0.24 - h + 0.18) / 0.36).clamp(0., 1.);
        (255. * t * t * (3. - 2. * t)).round() as u16
    };
    visibility(-0.02) | (visibility(0.20) << 8)
}

fn raster_triangle(
    projected: [Vec2; 3],
    heights: [f32; 3],
    size: usize,
    mut hit: impl FnMut(usize, f32),
) {
    let [a, b, c] = projected;
    let u = b - a;
    let v = c - a;
    let area = u.perp_dot(v);
    if area.abs() < 1e-5 {
        return;
    }
    let lo = a.min(b).min(c).ceil().max(Vec2::ZERO).as_ivec2();
    let hi = a
        .max(b)
        .max(c)
        .floor()
        .min(Vec2::splat(size as f32 - 1.))
        .as_ivec2();
    for y in lo.y..=hi.y {
        for x in lo.x..=hi.x {
            let q = Vec2::new(x as f32, y as f32) - a;
            let s = q.perp_dot(v) / area;
            let t = u.perp_dot(q) / area;
            if s >= 0. && t >= 0. && s + t <= 1. {
                hit(
                    y as usize * size + x as usize,
                    heights[0] + s * (heights[1] - heights[0]) + t * (heights[2] - heights[0]),
                );
            }
        }
    }
}

fn average(samples: [u16; 4]) -> u16 {
    let lo = samples.iter().map(|s| s & 255).sum::<u16>();
    let hi = samples.iter().map(|s| s >> 8).sum::<u16>();
    ((lo + 2) / 4) | (((hi + 2) / 4) << 8)
}

impl SunDepth {
    pub fn new() -> Self {
        Self {
            heights: vec![-100.; SIZE * SIZE],
            street_samples: vec![u16::MAX; SUB_SIZE * SUB_SIZE],
        }
    }
    pub fn raster(&mut self, mesh: &Mesh) {
        self.raster_positions(&mesh.positions, &mesh.indices);
    }
    pub(super) fn raster_positions(&mut self, positions: &[[f32; 3]], indices: &[u32]) {
        for tri in indices.chunks_exact(3) {
            let points = [0, 1, 2].map(|i| Vec3::from_array(positions[tri[i] as usize]));
            let projected = points.map(|p| {
                (p.xz() - SUN_SLOPE * p.y) * TEXELS_PER_METRE + Vec2::splat(SIZE as f32 * 0.5 - 0.5)
            });
            let y = points.map(|p| p.y);
            raster_triangle(projected, y, SIZE, |i, h| {
                self.heights[i] = self.heights[i].max(h)
            });
            raster_triangle(projected.map(|p| 2. * p + 0.5), y, SUB_SIZE, |i, h| {
                // Both visibility channels decrease monotonically with caster height.
                self.street_samples[i] = self.street_samples[i].min(street_sample(h));
            });
        }
    }
    pub fn finish(mut self) -> Texture {
        let mut level = Vec::with_capacity(SIZE * SIZE);
        for row in self.street_samples.chunks_exact(2 * SUB_SIZE) {
            for x in (0..SUB_SIZE).step_by(2) {
                level.push(average([
                    row[x],
                    row[x + 1],
                    row[SUB_SIZE + x],
                    row[SUB_SIZE + x + 1],
                ]));
            }
        }
        drop(self.street_samples);
        self.heights[..3].copy_from_slice(&[SUN_SLOPE.x, SUN_SLOPE.y, TEXELS_PER_METRE]);
        let mut width = SIZE;
        let mut lod = 0;
        loop {
            self.heights[4 + lod] = f32::from_bits(self.heights.len() as u32);
            self.heights.extend(level.chunks(2).map(|p| {
                f32::from_bits(u32::from(p[0]) | (u32::from(*p.get(1).unwrap_or(&0)) << 16))
            }));
            if width == 1 {
                break;
            }
            let next = width.div_ceil(2);
            let mut filtered = Vec::with_capacity(next * next);
            for y in 0..next {
                for x in 0..next {
                    filtered.push(average([0, 1, 2, 3].map(|i| {
                        level[(2 * y + i / 2).min(width - 1) * width
                            + (2 * x + i % 2).min(width - 1)]
                    })));
                }
            }
            level = filtered;
            width = next;
            lod += 1;
        }
        self.heights[3] = f32::from_bits(lod as u32);
        let height = self.heights.len().div_ceil(SIZE);
        self.heights.resize(height * SIZE, 0.);
        Texture {
            width: SIZE as u32,
            height: height as u32,
            rgba: bytemuck::cast_slice(&self.heights).to_vec(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_thin_caster_between_depth_centres_covers_one_street_subsample() {
        let tri = [
            Vec2::new(0.57, 0.58),
            Vec2::new(0.94, 0.62),
            Vec2::new(0.76, 0.94),
        ];
        let mut center_hits = 0;
        raster_triangle(tri, [4.; 3], 3, |_, _| center_hits += 1);
        assert_eq!(center_hits, 0);
        let mut samples = [u16::MAX; 4];
        raster_triangle(tri.map(|p| 2. * p + 0.5), [4.; 3], 6, |i, h| {
            let (x, y) = (i % 6, i / 6);
            assert_eq!((x / 2, y / 2), (1, 1));
            samples[(y % 2) * 2 + x % 2] = street_sample(h);
        });
        assert_eq!(average(samples), 0xbfbf);
    }
    #[test]
    fn street_levels_average_visibility_for_each_receiver_and_round_up_odd_levels() {
        let mut bake = SunDepth::new();
        // At mip 1: one high blocker, two open samples and a shallow obstacle.
        let x = 400;
        let y = 400;
        bake.street_samples[2 * y * SUB_SIZE + 2 * x] = street_sample(3.);
        bake.street_samples[2 * (y + 1) * SUB_SIZE + 2 * x] = street_sample(0.32);
        let tex = bake.finish();
        let words: &[u32] = bytemuck::cast_slice(&tex.rgba);
        let sample = |level: usize, index: usize, channel: u32| {
            (words[words[4 + level] as usize + index / 2] >> ((index % 2) * 16 + channel as usize))
                & 255
        };
        let index = y / 2 * (SIZE / 2) + x / 2;
        for channel in [0, 8] {
            let mut sum = 0;
            for j in 0..2 {
                for i in 0..2 {
                    sum += sample(0, (y + j) * SIZE + x + i, channel);
                }
            }
            assert_eq!(sample(1, index, channel), (sum + 2) / 4);
        }
        assert!(sample(1, index, 8) > sample(1, index, 0));
        // A single covered quarter must leave the three open quarters visible even at mip 0.
        assert_eq!(sample(0, y * SIZE + x, 0), 191);
        let last = words[3] as usize;
        assert_eq!(SIZE.div_ceil(1 << last), 1);
        assert!(words[4..=4 + last].windows(2).all(|p| p[0] < p[1]));
        assert_eq!(tex.rgba.len(), tex.width as usize * tex.height as usize * 4);
    }
    #[test]
    fn roof_depth_lands_along_the_sun_ray_and_keeps_the_nearest_caster() {
        let mut mesh = crate::assets::primitives::cube();
        for p in &mut mesh.positions {
            *p = (*p).map(|v| v * 4.);
            p[1] += 20.;
        }
        let mut depth = SunDepth::new();
        depth.raster(&mesh);
        let pos = Vec2::splat(SIZE as f32 * 0.5) - SUN_SLOPE * 22. * TEXELS_PER_METRE;
        let slot = pos.y as usize * SIZE + pos.x as usize;
        assert!((depth.heights[slot] - 22.).abs() < 1e-4);
        for p in &mut mesh.positions {
            p[0] -= SUN_SLOPE.x * 8.;
            p[1] -= 8.;
            p[2] -= SUN_SLOPE.y * 8.;
        }
        depth.raster(&mesh);
        assert!((depth.heights[slot] - 22.).abs() < 1e-4);
        assert!(depth.heights[(SIZE / 2) * SIZE + SIZE / 2] < 0.);
    }
}
