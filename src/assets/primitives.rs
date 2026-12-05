use crate::{
    render::clusters::archive::{self, CookedAsset},
    scene::{Entity, Id, Material, Mesh, Texture, World},
};
use anyhow::Result;
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;

pub const DRAGON_ARCHIVE_URI: &str = "shared/stanford_dragon.clod";
pub const BASALT_ARCHIVE_URI: &str = "shared/basalt_ridge.clod";

pub(crate) fn model(center: Vec3, size: Vec3) -> Mat4 {
    Mat4::from_scale_rotation_translation(size, Quat::IDENTITY, center)
}

pub(crate) fn spawn_mesh(w: &mut World, name: &str, source: Mesh) -> Id {
    w.spawn(Entity {
        name: name.into(),
        mesh: Some(Arc::new(source)),
        ..Default::default()
    })
}

pub(crate) fn spawn_material(
    w: &mut World,
    name: &str,
    color: [f32; 3],
    metal: f32,
    rough: f32,
) -> Id {
    w.spawn(Entity {
        name: name.into(),
        material: Some(Box::new(Material {
            base_color: [color[0], color[1], color[2], 1.],
            metallic: metal,
            roughness: rough,
            ..Default::default()
        })),
        ..Default::default()
    })
}

pub(crate) fn spawn_solid_material(
    w: &mut World,
    name: &str,
    shading: crate::scene::Shading,
    rgb: [f32; 3],
    metallic: f32,
    roughness: f32,
) -> Id {
    w.spawn(Entity {
        name: name.into(),
        material: Some(Box::new(Material {
            shading,
            base_color: [rgb[0], rgb[1], rgb[2], 1.],
            metallic,
            roughness,
            gi_hit: crate::scene::GiHitMaterial {
                reflectance: Some(rgb),
                texture: crate::scene::GiTexture::Constant,
                ..Default::default()
            },
            ..Default::default()
        })),
        ..Default::default()
    })
}

pub(crate) fn surface_texture(
    w: &mut World,
    id: Id,
    name: &str,
    pixels: impl Fn(f32, f32) -> [u8; 3],
) {
    const N: u32 = 512;
    let mut rgba = Vec::with_capacity((N * N * 4) as usize);
    for y in 0..N {
        for x in 0..N {
            rgba.extend(pixels(
                (x as f32 + 0.5) / N as f32,
                (y as f32 + 0.5) / N as f32,
            ));
            rgba.push(255);
        }
    }
    let texture = w.spawn(Entity {
        name: name.into(),
        texture: Some(Arc::new(Texture {
            width: N,
            height: N,
            rgba,
        })),
        ..Default::default()
    });
    w.entities
        .get_mut(&id)
        .unwrap()
        .material
        .as_mut()
        .unwrap()
        .texture = Some(texture);
}

pub(crate) fn stone_pattern(u: f32, v: f32) -> [u8; 3] {
    let row = (v * 52.).floor() as u32;
    let x = u * 36. + if row.is_multiple_of(2) { 0. } else { 0.5 };
    let y = v * 52.;
    let seed = (x.floor() as u32 % 36).wrapping_mul(1973) ^ row.wrapping_mul(9277);
    let grain = (u * 1_431. + v * 3_277.).sin() * (v * 4_715. - u * 591.).cos();
    let weather = (u * std::f32::consts::TAU * 3. + (v * std::f32::consts::TAU * 2.).sin()).cos();
    let edge = x
        .fract()
        .min(1. - x.fract())
        .min(0.5 * y.fract().min(1. - y.fract()));
    let mortar = (edge / 0.055).clamp(0., 1.);
    let shade = 151. + (seed.wrapping_mul(2654435761) >> 27) as f32 + grain * 4. + weather * 5.;
    let shoulder = u.min(1. - u);
    let track = (u - 0.095).abs().min((u - 0.142).abs());
    if track < 0.0026 {
        return [83, 84, 80];
    }
    if (0.073..0.162).contains(&u) && (v * 19.).fract() < 0.11 {
        return [105, 95, 82];
    }
    if (shoulder - 0.19).abs() < 0.004 {
        return [193, 183, 153];
    }
    let shade = shade - if shoulder < 0.19 { 15. } else { 0. };
    [
        (shade + 10.) * mortar + 116. * (1. - mortar),
        (shade + 6.) * mortar + 118. * (1. - mortar),
        shade * mortar + 116. * (1. - mortar),
    ]
    .map(|v| v as u8)
}

/// Revolved profile with flat caps, centered at the origin and one metre high and wide.
pub(crate) fn taper(top_radius: f32) -> Mesh {
    let mut m = Mesh {
        positions: vec![],
        indices: vec![],
        normals: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
    };
    let n = 24u32;
    for i in 0..=n {
        let a = std::f32::consts::TAU * i as f32 / n as f32;
        let (s, c) = a.sin_cos();
        for (radius, y) in [(0.5, -0.5), (top_radius, 0.5)] {
            m.positions.push([radius * c, y, radius * s]);
            m.normals
                .push(Vec3::new(c, 0.5 - top_radius, s).normalize().into());
        }
        if i < n {
            let k = i * 2;
            m.indices.extend([k, k + 1, k + 2, k + 2, k + 1, k + 3]);
        }
    }
    for (y, r, up) in [(-0.5, 0.5, false), (0.5, top_radius, true)] {
        let center = m.positions.len() as u32;
        m.positions.push([0., y, 0.]);
        m.normals.push([0., if up { 1. } else { -1. }, 0.]);
        for i in 0..=n {
            let a = std::f32::consts::TAU * i as f32 / n as f32;
            m.positions.push([r * a.cos(), y, r * a.sin()]);
            m.normals.push(m.normals[center as usize]);
            if i < n {
                let k = center + 1 + i;
                m.indices.extend(if up {
                    [center, k + 1, k]
                } else {
                    [center, k, k + 1]
                });
            }
        }
    }
    m
}

fn ridge_height(x: f32, z: f32) -> f32 {
    let a = x * std::f32::consts::TAU;
    let hill = (std::f32::consts::PI * z).sin().max(0.);
    hill * (0.48
        + 0.16 * (a + 3. * z).sin()
        + 0.09 * (3. * a - 6. * z).cos()
        + 0.055 * (11. * a + 26. * z).sin()
        + 0.025 * (23. * a - 49. * z).cos())
}

fn rocky_tile(n: u32) -> Mesh {
    let height = ridge_height;
    let mut geom = Mesh::default();
    for j in 0..=n {
        for i in 0..=n {
            let (x, z) = (i as f32 / n as f32, j as f32 / n as f32);
            let h = 0.0005;
            geom.positions.push([x - 0.5, height(x, z), z - 0.5]);
            geom.normals.push(
                Vec3::new(
                    height(x - h, z) - height(x + h, z),
                    2. * h,
                    height(x, z - h) - height(x, z + h),
                )
                .normalize()
                .into(),
            );
            geom.uv.push([x, z]);
            if i < n && j < n {
                let a = j * (n + 1) + i;
                geom.indices
                    .extend([a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2]);
            }
        }
    }
    geom
}

pub(crate) fn load_or_cook_basalt_ridge() -> Result<CookedAsset> {
    let dir = super::cache_dir().join("shared");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("basalt-v2.clod");
    if !path.try_exists()? {
        archive::cook_and_save(&path, rocky_tile(64), None, false)?;
    }
    archive::load(&path)
}

pub(crate) fn load_or_cook_dragon() -> Result<CookedAsset> {
    let dir = super::cache_dir().join("shared");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("stanford-dragon-v1.clod");
    if !path.try_exists()? {
        archive::cook_and_save(&path, super::library::dragon_mesh()?, None, false)?;
    }
    archive::load(&path)
}

pub(crate) fn spawn_dragon_clod(w: &mut World, name: &str) -> Result<(Id, f32, Vec3)> {
    let asset = load_or_cook_dragon()?;
    let (d_min, d_max) = asset.mesh.positions.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), &p| (lo.min(Vec3::from(p)), hi.max(Vec3::from(p))),
    );
    let scale = 4.2 / (d_max.y - d_min.y).max(0.01);
    let pivot = Vec3::new(
        (d_min.x + d_max.x) * 0.5,
        d_min.y,
        (d_min.z + d_max.z) * 0.5,
    );
    let id = asset.spawn_archived(w, name, DRAGON_ARCHIVE_URI);
    Ok((id, scale, pivot))
}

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
