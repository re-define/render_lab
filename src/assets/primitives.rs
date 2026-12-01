use crate::scene::{Entity, Id, Mesh, Texture, World};
use glam::Vec3;
use std::sync::Arc;

/// Spawn a 2-row (`width × 2` RGBA8) physical `SurfacePalette` texture encoding sRGB albedo
/// on row 0 and `[0, roughness, metallic, 255]` on row 1, indexed by `UV.x`.
pub(crate) fn spawn_surface_palette(
    world: &mut World,
    name: &str,
    width: usize,
    entries: &[(usize, [f32; 3], f32, f32)],
) -> Id {
    let mut rgba = vec![0u8; 8 * width];
    let (base, params) = rgba.split_at_mut(4 * width);
    let unorm = |v: f32| (255.0 * v.clamp(0.0, 1.0)).round() as u8;
    for &(slot, rgb, rough, metal) in entries {
        let i = 4 * slot;
        let [r8, g8, b8] = rgb.map(|c: f32| {
            unorm(if c <= 0.003_130_8 {
                12.92 * c
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            })
        });
        base[i..i + 4].copy_from_slice(&[r8, g8, b8, 255]);
        params[i..i + 4].copy_from_slice(&[0, unorm(rough), unorm(metal), 255]);
    }
    world.spawn(Entity {
        name: name.into(),
        texture: Some(Arc::new(Texture {
            width: width as u32,
            height: 2,
            rgba,
        })),
        ..Default::default()
    })
}

pub(crate) fn cube() -> Mesh {
    let mut mesh = Mesh {
        positions: vec![],
        indices: vec![],
        normals: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
    };
    for (n, a, b) in [
        (Vec3::X, Vec3::Y, Vec3::Z),
        (-Vec3::X, Vec3::Y, -Vec3::Z),
        (Vec3::Y, Vec3::Z, Vec3::X),
        (-Vec3::Y, Vec3::Z, -Vec3::X),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (-Vec3::Z, Vec3::X, -Vec3::Y),
    ] {
        let start = mesh.positions.len() as u32;
        for point in [n - a - b, n + a - b, n + a + b, n - a + b] {
            mesh.positions.push((point * 0.5).to_array());
            mesh.normals.push(n.to_array());
        }
        mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| start + i));
    }
    mesh
}

pub(crate) fn sphere(sides: u32, rings: u32) -> Mesh {
    let mut mesh = Mesh {
        positions: vec![],
        indices: vec![],
        normals: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
    };
    for row in 0..=rings {
        let (radius, y) = (std::f32::consts::PI * row as f32 / rings as f32).sin_cos();
        for col in 0..sides {
            let (z, x) = (std::f32::consts::TAU * col as f32 / sides as f32).sin_cos();
            let n = Vec3::new(x * radius, y, z * radius);
            mesh.positions.push((n * 0.5).to_array());
            mesh.normals.push(n.to_array());
            if row < rings {
                let a = row * sides + col;
                let b = row * sides + (col + 1) % sides;
                if row > 0 {
                    mesh.indices.extend([a, b, a + sides]);
                }
                if row + 1 < rings {
                    mesh.indices.extend([b, b + sides, a + sides]);
                }
            }
        }
    }
    mesh
}
