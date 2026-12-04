use crate::scene::{Mesh, Texture};
use glam::{Mat4, Vec2, Vec3};

pub(super) struct Terrain {
    low: Vec2,
    high: Vec2,
    segments: [u32; 2],
    size: u32,
}

impl Terrain {
    pub fn meadow() -> Self {
        Self {
            low: Vec2::new(-74., -132.),
            high: Vec2::new(74., 37.),
            segments: [118, 136],
            size: 512,
        }
    }

    pub fn build(&self, crowns: &[(Mat4, usize)]) -> (Mesh, Texture) {
        let [columns, rows] = self.segments;
        let mut mesh = super::generate::empty();
        for row in 0..=rows {
            for col in 0..=columns {
                let uv = Vec2::new(col as f32 / columns as f32, row as f32 / rows as f32);
                let z = self.low.y + uv.y * (self.high.y - self.low.y);
                let x = self.low.x + uv.x * (self.high.x - self.low.x);
                let h = ground(x, z);
                let n = Vec3::new(h - ground(x + 0.1, z), 0.1, h - ground(x, z + 0.1)).normalize();
                mesh.positions.push([x, h, z]);
                mesh.normals.push(n.into());
                mesh.uv.push(uv.min(Vec2::splat(0.99999)).into());
                if row < rows && col < columns {
                    let i = row * (columns + 1) + col;
                    let next = i + columns + 1;
                    mesh.indices.extend([i, next, i + 1, i + 1, next, next + 1]);
                }
            }
        }
        (mesh, self.occlusion(crowns))
    }

    fn occlusion(&self, crowns: &[(Mat4, usize)]) -> Texture {
        let size = self.size as usize;
        let mut light = vec![1f32; size * size];
        let extent = self.high - self.low;
        let raster = Vec2::splat(self.size as f32) / extent;
        for &(model, variant) in crowns {
            let root = model.w_axis.truncate();
            let scale = model.x_axis.truncate().length();
            let center = Vec2::new(root.x, root.z);
            let radius = scale * if variant < 2 { 2.7 } else { 3.0 };
            let center_px = (center - self.low) * raster;
            let radius_px = 2.1 * radius * raster;
            let start = (center_px - radius_px).floor().max(Vec2::ZERO);
            let end = (center_px + radius_px)
                .ceil()
                .min(Vec2::splat((size - 1) as f32));
            if start.x > end.x || start.y > end.y {
                continue;
            }
            for y in start.y as usize..=end.y as usize {
                for x in start.x as usize..=end.x as usize {
                    let p = (Vec2::new(x as f32, y as f32) + 0.5 - center_px) / raster;
                    let distance = p.length_squared() / radius.powi(2);
                    let canopy = 0.43 * (-distance * 1.27).exp();
                    let root = 0.29 * (-distance * 12.).exp();
                    light[y * size + x] = (light[y * size + x] * (1. - canopy - root)).max(0.30);
                }
            }
        }
        let rgba = light
            .into_iter()
            .flat_map(|v| {
                let k = (v.powf(1. / 2.2) * 255.).round() as u8;
                [k, k, k, 255]
            })
            .collect();
        Texture {
            width: self.size,
            height: self.size,
            rgba,
        }
    }
}

pub(super) fn trail(z: f32) -> f32 {
    1.9 * (z * 0.055).sin() + 0.75 * (z * 0.029).sin()
}

pub(super) fn ground(x: f32, z: f32) -> f32 {
    let broad = 1.18 * (0.037 * x + 0.021 * z).sin() * (0.026 * z).cos()
        + 0.68 * (0.059 * z - 0.035 * x).cos();
    let ridge = 1.7 * (-((z + 59.) / 39.).powi(2)).exp() * (0.035 * x + 0.25).sin();
    broad + ridge + 0.24 * (0.11 * x + 0.13 * z).sin()
}
