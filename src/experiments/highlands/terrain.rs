//! One analytic height function drives the persistent district meshes, their height-field
//! colliders, every streamed placement and the camera route, so all of them agree exactly.
use super::Settings;
use super::scenery::{part, sector};
use crate::scene::regions::{VisualAsset, VisualSector};
use crate::{
    assets::primitives::spawn_mesh,
    physics::HeightField,
    render::clusters::archive,
    scene::{Id, World, regions::CELL},
};
use anyhow::Result;
use glam::{Mat4, Vec2, Vec3};
use std::path::Path;

/// Road centre line in local metres; the paved band spans `ROAD_Z ± 8 m`.
pub(crate) const ROAD_Z: f32 = 16.;
/// Still water surface shared by every lake.
pub(crate) const WATER_Y: f32 = -1.45;
/// Render and collision grid spacing.
pub(crate) const GRID: f32 = 8.;
/// Persistent terrain reaches this far across the road so ridgelines hide the world edge.
const TERRAIN_HALF_DEPTH: f32 = 2048.;

const DISTRICT: f32 = 1024.;

pub(crate) const LAKES: [(f32, f32, f32); 4] = [
    (1400., 200., 100.),
    (3450., 236., 132.),
    (5600., 190., 110.),
    (7200., 222., 122.),
];

/// Temple terraces on the southern foothills every 640 m.
pub(crate) fn temple_site(k: i32) -> Vec2 {
    Vec2::new(320. + 640. * k as f32, -100.)
}
pub(crate) const TEMPLE_HEIGHT: f32 = 0.6;
pub(crate) const TEMPLE_HALF: f32 = 22.;
/// Kinetic plazas on the northern meadow every 1150 m.
pub(crate) fn plaza_site(k: i32) -> Vec2 {
    Vec2::new(600. + 1150. * k as f32, 62.)
}
pub(crate) const PLAZA_HALF: f32 = 16.;

fn hash(ix: i32, iz: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x8da6_b343)
        ^ (iz as u32).wrapping_mul(0xd816_3841)
        ^ seed.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h >> 8) as f32 / 16_777_216.
}

fn value_noise(x: f32, z: f32, seed: u32) -> f32 {
    let (fx, fz) = (x.floor(), z.floor());
    let (ix, iz) = (fx as i32, fz as i32);
    let fade = |t: f32| t * t * t * (t * (t * 6. - 15.) + 10.);
    let (u, v) = (fade(x - fx), fade(z - fz));
    let a = hash(ix, iz, seed);
    let b = hash(ix + 1, iz, seed);
    let c = hash(ix, iz + 1, seed);
    let d = hash(ix + 1, iz + 1, seed);
    let low = a + (b - a) * u;
    let high = c + (d - c) * u;
    low + (high - low) * v
}

/// Fractal value noise in `[0, 1]`.
pub(crate) fn fbm(x: f32, z: f32, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm, mut f) = (0., 0.5, 0., 1.);
    for o in 0..octaves {
        sum += amp * value_noise(x * f, z * f, seed + o * 101);
        norm += amp;
        amp *= 0.5;
        f *= 2.03;
    }
    sum / norm
}

pub(crate) fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn natural(x: f32, z: f32) -> f32 {
    let d = (z - ROAD_Z).abs();
    let hill_mask = smoothstep(40., 220., d);
    let meadow = 3.6 * (fbm(x / 170., z / 170., 3, 11) - 0.5);
    let ridges = fbm(x / 420., z / 420., 5, 23);
    let hills = (d - 40.).max(0.) * 0.16 * (0.45 + 1.1 * ridges);
    let rim = smoothstep(560., 1300., d) * 260. * (0.55 + 0.45 * fbm(x / 760., z / 760., 3, 37));
    let detail = 2.4 * (fbm(x / 36., z / 36., 2, 53) - 0.5) * hill_mask;
    let valley = smoothstep(13., 45., d);
    valley * (meadow * (1. - hill_mask) + hills * hill_mask + detail) + rim - 0.15
}

/// Ground elevation at local `(x, z)` metres, including lakes and flattened terraces.
pub(crate) fn height(x: f32, z: f32) -> f32 {
    let mut h = natural(x, z);
    for &(lx, lz, r) in &LAKES {
        let dist = Vec2::new(x - lx, z - lz).length();
        if dist < r {
            h += (-4.2 - h) * (1. - smoothstep(0.55 * r, r, dist));
        }
    }
    let p = Vec2::new(x, z);
    let near = |site: fn(i32) -> Vec2, spacing: f32, first: f32| {
        let k = ((x - first) / spacing).round() as i32;
        site(k.max(0))
    };
    let temple = near(temple_site, 640., 320.);
    let reach = (p - temple).abs();
    let edge = reach.x.max(reach.y);
    if edge < TEMPLE_HALF + 34. {
        let t = 1. - smoothstep(TEMPLE_HALF + 2., TEMPLE_HALF + 34., edge);
        h += (TEMPLE_HEIGHT - 0.25 - h) * t;
    }
    let plaza = near(plaza_site, 1150., 600.);
    let reach = (p - plaza).abs();
    let edge = reach.x.max(reach.y);
    if edge < PLAZA_HALF + 22. {
        let t = 1. - smoothstep(PLAZA_HALF + 2., PLAZA_HALF + 22., edge);
        h += (-0.2 - h) * t;
    }
    h
}

pub(crate) fn normal(x: f32, z: f32) -> Vec3 {
    let e = 0.75;
    Vec3::new(
        height(x - e, z) - height(x + e, z),
        2. * e,
        height(x, z - e) - height(x, z + e),
    )
    .normalize()
}

pub(crate) fn in_lake(x: f32, z: f32, margin: f32) -> bool {
    LAKES
        .iter()
        .any(|&(lx, lz, r)| Vec2::new(x - lx, z - lz).length() < r + margin)
}

/// Ground shape and silhouette cost scale with these values; bump to re-cook district assets.
pub(super) const TERRAIN_VERSION: u32 = 4;

struct DistrictMeshes {
    meadow: crate::scene::Mesh,
    rock: crate::scene::Mesh,
}

/// Triangulate one district on the collider diagonal. Steep or high faces take rock.
fn district_meshes(x0: f32, z0: f32, width: f32, depth: f32) -> DistrictMeshes {
    let empty = || crate::scene::Mesh {
        positions: vec![],
        indices: vec![],
        normals: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
    };
    let mut out = DistrictMeshes {
        meadow: empty(),
        rock: empty(),
    };
    let cols = (width / GRID) as i32;
    let rows = (depth / GRID) as i32;
    let vertex = |i: i32, j: i32| {
        let (x, z) = (x0 + i as f32 * GRID, z0 + j as f32 * GRID);
        Vec3::new(x, height(x, z), z)
    };
    // Shared vertices let the cluster simplifier collapse across neighbouring triangles.
    let stride = (cols + 1) as usize;
    let mut slots = [
        vec![u32::MAX; stride * (rows + 1) as usize],
        vec![u32::MAX; stride * (rows + 1) as usize],
    ];
    let index = |m: &mut crate::scene::Mesh, slots: &mut Vec<u32>, i: i32, j: i32| {
        let slot = &mut slots[j as usize * stride + i as usize];
        if *slot == u32::MAX {
            let p = vertex(i, j);
            *slot = m.positions.len() as u32;
            m.positions.push((p - Vec3::new(x0, 0., z0)).into());
            m.normals.push(normal(p.x, p.z).into());
            m.uv.push([p.x / 24., p.z / 24.]);
        }
        *slot
    };
    for j in 0..rows {
        for i in 0..cols {
            let (a, b, c, d) = (
                vertex(i, j),
                vertex(i + 1, j),
                vertex(i, j + 1),
                vertex(i + 1, j + 1),
            );
            for (tri, ids) in [
                ([a, c, d], [(i, j), (i, j + 1), (i + 1, j + 1)]),
                ([a, d, b], [(i, j), (i + 1, j + 1), (i + 1, j)]),
            ] {
                let face = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize();
                let mid = (tri[0] + tri[1] + tri[2]) / 3.;
                let alpine = 92. + 26. * fbm(mid.x / 90., mid.z / 90., 2, 71);
                let rocky = (mid.y > 58. && face.y < 0.78) || mid.y > alpine;
                let (m, s) = if rocky {
                    (&mut out.rock, &mut slots[1])
                } else {
                    (&mut out.meadow, &mut slots[0])
                };
                for (vi, vj) in ids {
                    let k = index(m, s, vi, vj);
                    m.indices.push(k);
                }
            }
        }
    }
    // Skirts hide cracks between independently simplified neighbouring districts.
    let push = |m: &mut crate::scene::Mesh, tri: [Vec3; 3], n: Vec3| {
        let first = m.positions.len() as u32;
        for p in tri {
            m.positions.push((p - Vec3::new(x0, 0., z0)).into());
            m.normals.push(n.into());
            m.uv.push([p.x / 24., p.z / 24.]);
        }
        m.indices.extend([first, first + 1, first + 2]);
    };
    for (i, outward) in [(0, -Vec3::X), (cols, Vec3::X)] {
        for j in 0..rows {
            let (top0, top1) = (vertex(i, j), vertex(i, j + 1));
            let (low0, low1) = (top0 - Vec3::Y * 6., top1 - Vec3::Y * 6.);
            let quad = if outward.x < 0. {
                [[top0, low0, low1], [top0, low1, top1]]
            } else {
                [[top0, top1, low1], [top0, low1, low0]]
            };
            for tri in quad {
                push(&mut out.meadow, tri, outward);
            }
        }
    }
    for (j, outward) in [(0, -Vec3::Z), (rows, Vec3::Z)] {
        for i in 0..cols {
            let (a, b) = (vertex(i, j), vertex(i + 1, j));
            let (c, d) = (a - Vec3::Y * 6., b - Vec3::Y * 6.);
            let tris = if j == 0 {
                [[a, c, d], [a, d, b]]
            } else {
                [[a, b, d], [a, d, c]]
            };
            for tri in tris {
                push(&mut out.meadow, tri, outward);
            }
        }
    }
    out
}

pub(super) fn cook_visuals(
    cfg: &Settings,
    dir: &Path,
    meadow: Id,
    rock: Id,
    water: Id,
    sea: Id,
) -> Result<Vec<VisualSector>> {
    use rayon::prelude::*;
    let scratch = tempfile::tempdir_in(dir)?;
    let size = f32::from(cfg.terrain_sector_cells) * CELL;
    let mut jobs = Vec::new();
    let span = cfg.length_cells as f32 * CELL;
    let mut x = -DISTRICT;
    while x < span + DISTRICT {
        let mut z = ROAD_Z - TERRAIN_HALF_DEPTH;
        while z < ROAD_Z + TERRAIN_HALF_DEPTH {
            jobs.push((
                x,
                z,
                size.min(span + DISTRICT - x),
                size.min(ROAD_Z + TERRAIN_HALF_DEPTH - z),
            ));
            z += size;
        }
        x += size;
    }
    let mut sectors: Vec<_> = jobs
        .par_iter()
        .map(|&(x, z, width, depth)| -> Result<_> {
            let m = district_meshes(x, z, width, depth);
            let mut parts = Vec::new();
            for (label, mesh, material) in [("meadow", m.meadow, meadow), ("rock", m.rock, rock)] {
                if mesh.indices.is_empty() {
                    continue;
                }
                let file = scratch
                    .path()
                    .join(format!("terrain-v{TERRAIN_VERSION}-{label}-{x}-{z}.clod"));
                archive::cook_and_save(&file, mesh, None, false)?;
                parts.push(part(
                    format!("Highland {label} @ {x},{z}"),
                    VisualAsset::cook_cluster(dir, &file)?,
                    material,
                    Mat4::IDENTITY,
                ));
            }
            Ok(sector(cfg, x, z, [0., 0., width, depth], parts))
        })
        .collect::<Result<_>>()?;
    let mut x = -DISTRICT;
    while x < span + DISTRICT {
        sectors.push(sector(
            cfg,
            x,
            ROAD_Z,
            [0., -704., DISTRICT, 704.],
            vec![part(
                "Highland lake water",
                VisualAsset::Shared(water),
                sea,
                Mat4::from_translation(Vec3::Y * WATER_Y),
            )],
        ));
        x += DISTRICT;
    }
    Ok(sectors)
}

/// Cook collision across the full rendered valley, with duplicated border samples for identical seams.
pub(super) fn cook_contacts(
    cfg: &Settings,
    dir: &Path,
    prototypes: &mut Vec<crate::scene::regions::Prototype>,
    placements: &mut Vec<crate::scene::regions::Placement>,
) -> Result<()> {
    use crate::scene::regions::{Placement, Prototype};
    const CELLS: i32 = 4;
    let step = (CELL as i32) * CELLS;
    let samples = (step as f32 / GRID) as u32 + 1;
    let extent_x = cfg.length_cells as i32 * CELL as i32;
    let x_start = -(DISTRICT as i32);
    let z_start = ROAD_Z as i32 - TERRAIN_HALF_DEPTH as i32;
    for x in (x_start..extent_x + DISTRICT as i32).step_by(step as usize) {
        for z in (z_start..ROAD_Z as i32 + TERRAIN_HALF_DEPTH as i32).step_by(step as usize) {
            let field = HeightField {
                size: [samples; 2],
                spacing: Vec2::splat(GRID),
                layers: u32::MAX,
                heights: (0..samples * samples)
                    .map(|i| {
                        height(
                            x as f32 + (i % samples) as f32 * GRID,
                            z as f32 + (i / samples) as f32 * GRID,
                        )
                    })
                    .collect(),
            };
            let proto = prototypes.len() as u32;
            prototypes.push(Prototype::heightfield(
                dir,
                format!("Ground {x},{z}"),
                &field,
            )?);
            let cell = [
                cfg.origin[0] + i64::from(x.div_euclid(CELL as i32)),
                cfg.origin[1] + i64::from(z.div_euclid(CELL as i32)),
            ];
            let local = Vec3::new(
                x.rem_euclid(CELL as i32) as f32,
                0.,
                z.rem_euclid(CELL as i32) as f32,
            );
            // Tile identities are independent of the dimensions and of decorative placement order.
            let id = (1u64 << 44)
                + ((x - x_start) / step) as u64 * 65536
                + ((z - z_start) / step) as u64;
            placements.push(Placement::in_cell(
                id,
                proto,
                cell,
                Mat4::from_translation(local),
            ));
        }
    }
    Ok(())
}

/// One tiled ripple water mesh shared across districts; terrain above the surface hides it outside lakes.
pub(super) fn water_mesh(w: &mut World) -> Id {
    let nx = 32u32;
    let nz = 44u32;
    let span_z = 1408.0f32;
    let mut water = crate::scene::Mesh {
        positions: Vec::with_capacity(((nx + 1) * (nz + 1)) as usize),
        normals: Vec::with_capacity(((nx + 1) * (nz + 1)) as usize),
        uv: Vec::with_capacity(((nx + 1) * (nz + 1)) as usize),
        indices: Vec::with_capacity((nx * nz * 6) as usize),
        joints: vec![],
        weights: vec![],
    };
    for j in 0..=nz {
        let lz = -0.5 * span_z + span_z * (j as f32 / nz as f32);
        for i in 0..=nx {
            let lx = DISTRICT * (i as f32 / nx as f32);
            let nx_rip = 0.035 * (lx * 0.24 + lz * 0.19).sin();
            let nz_rip = 0.035 * (lz * 0.29 - lx * 0.17).cos();
            water.positions.push([lx, 0.0, lz]);
            water
                .normals
                .push(Vec3::new(nx_rip, 1.0, nz_rip).normalize().into());
            water.uv.push([lx / 16.0, lz / 16.0]);
        }
    }
    let row = nx + 1;
    for j in 0..nz {
        for i in 0..nx {
            let a = j * row + i;
            let b = a + 1;
            let c = a + row;
            let d = c + 1;
            water.indices.extend([a, c, d, a, d, b]);
        }
    }
    spawn_mesh(w, "Highland rippling lake tile", water)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collider_grid_reproduces_render_vertices_and_terraces_are_flat() {
        let z0 = ROAD_Z - TERRAIN_HALF_DEPTH;
        let m = district_meshes(0., z0, DISTRICT, DISTRICT);
        assert!(!m.meadow.indices.is_empty() && !m.rock.indices.is_empty());
        // Every render vertex is a sample of the analytic surface on the collider grid.
        for p in m.meadow.positions.iter().step_by(997) {
            let (x, z) = (p[0], p[2] + z0);
            assert_eq!((x / GRID).fract(), 0.);
            assert!((p[1] - height(x, z)).abs() < 1e-4 || p[1] < height(x, z) - 5.9);
        }
        let road = height(2000., ROAD_Z);
        assert!(
            (road + 0.15).abs() < 1e-3,
            "road band must sit below the deck"
        );
        let t = temple_site(3);
        assert!((height(t.x + 10., t.y - 7.) - (TEMPLE_HEIGHT - 0.25)).abs() < 1e-3);
        let p = plaza_site(2);
        assert!((height(p.x - 9., p.y + 5.) + 0.2).abs() < 1e-3);
        for &(lx, lz, _) in &LAKES {
            assert!(height(lx, lz) < WATER_Y - 2.);
        }
        assert!(
            height(4000., ROAD_Z + 900.) > 80.,
            "ridges must close the horizon"
        );
    }
}
