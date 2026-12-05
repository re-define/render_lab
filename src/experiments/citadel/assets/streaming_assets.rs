//! CPU regional `WorldIndex` tiles (`assets/citadel/regions/`) streamed into the unified
//! `ClusterLod` + `Streamer` virtual geometry backend across the `640m × 640m` Sanctuary estate.
use crate::{
    assets::foliage::Random,
    physics::{BoxCollider, COLLIDER},
    scene::{
        Entity,
        regions::{Placement, Prototype, WorldIndex},
    },
};
use anyhow::Result;
use glam::{Mat4, Quat, Vec3};
use std::{f32::consts::TAU, path::Path};

pub const REGIONS_DIR: &str = "assets/citadel/regions";
const REGION_PROTOTYPES: usize = 8;
pub const STREAM_MESH_TAG_BASE: u64 = 0xC17A_0000;

/// Ground height function shared by Citadel outer terrain and regional `WorldIndex` placements.
pub fn estate_ground_height(x: f32, z: f32) -> f32 {
    let r = (x * x + z * z).sqrt();
    if r <= 56.0 {
        return 0.0;
    }
    let t = ((r - 56.0) / 38.0).clamp(0.0, 1.0);
    let blend = t * t * (3.0 - 2.0 * t);
    let hills = 2.8
        + 2.4 * (x * 0.028 + z * 0.021).sin()
        + 1.6 * (z * 0.043 - x * 0.019).cos()
        + 0.85 * (x * 0.075).sin() * (z * 0.068).cos();
    blend * hills.max(0.0)
}

/// Open or deterministically cook the `640m × 640m` regional `WorldIndex` in `assets/citadel/regions/`.
pub fn open_or_cook_regions(dir: &Path) -> Result<WorldIndex> {
    let cfg = crate::experiments::citadel::settings::Settings::load()?;
    regions_with_range(dir, cfg.visual_radius, cfg.prefetch_margin)
}

pub(crate) fn regions_with_range(
    dir: &Path,
    visual_radius: f32,
    prefetch_margin: f32,
) -> Result<WorldIndex> {
    // Packaged v1 pages are immutable; build the v2 range packs in the asset cache.
    let cache;
    let dir = if dir == Path::new(REGIONS_DIR) {
        cache = crate::assets::cache_dir().join("citadel-regions-v2");
        cache.as_path()
    } else {
        dir
    };
    WorldIndex::open_or_cook_with_interest(
        dir,
        visual_radius,
        prefetch_margin,
        cook_citadel_regions,
    )
}

fn cook_citadel_regions(dir: &Path) -> Result<WorldIndex> {
    let collider_specs: [Option<(Vec3, Vec3)>; REGION_PROTOTYPES] = [
        Some((Vec3::Y * 1.4, Vec3::new(0.68, 1.4, 0.68))),
        Some((Vec3::Y * 1.4, Vec3::new(0.85, 1.4, 0.85))),
        Some((Vec3::Y * 1.4, Vec3::new(0.68, 1.4, 0.68))),
        Some((Vec3::Y * 1.4, Vec3::new(0.85, 1.4, 0.85))),
        None,
        None,
        None,
        None,
    ];
    let names = [
        "Streamed sanctuary shrine (PBR)",
        "Streamed runic obelisk (PBR)",
        "Streamed sanctuary shrine (Toon)",
        "Streamed runic obelisk (Toon)",
        "Streamed outer observatory spire",
        "Streamed outer banyan crown",
        "Streamed outer pine crown",
        "Streamed outer blossom fern",
    ];
    let mut prototypes = Vec::with_capacity(REGION_PROTOTYPES);
    for i in 0..REGION_PROTOTYPES {
        let mut entity = Entity {
            name: names[i].into(),
            ..Default::default()
        };
        let interactive = if let Some((center, half_extents)) = collider_specs[i] {
            entity.components.insert(
                COLLIDER.into(),
                serde_json::to_value(BoxCollider {
                    center,
                    half_extents,
                    ..Default::default()
                })?,
            );
            true
        } else {
            false
        };
        prototypes.push(Prototype {
            entity,
            interactive,
            mesh: STREAM_MESH_TAG_BASE + i as u64,
        });
    }

    let mut placements = Vec::with_capacity(6800);

    // 1. Inner Sanctuary Interactive Shrines & Obelisks along NPC Avenues (`r = 21.5m, 34.5m, 49.5m`),
    // kept strictly clear of sunken Parkour Galleries (`|x| in 22..37, |z| < 34`),
    // Kinetic Cascade Chutes (`|x| in 13..22, |z| in 13..35`), and Cascade Waterfalls (`|x| < 6, |z| in 10..36`).
    for (ring_idx, (radius, count)) in [(21.5f32, 18usize), (34.5, 24), (49.5, 32)]
        .into_iter()
        .enumerate()
    {
        for k in 0..count {
            let a = TAU * (k as f32 + 0.35 * ring_idx as f32) / count as f32;
            let (s, c) = a.sin_cos();
            let (x, z) = (c * radius, s * radius);
            if (x.abs() > 22.0 && x.abs() < 37.5 && z.abs() < 34.0)
                || (x.abs() > 13.0 && x.abs() < 22.0 && z.abs() > 13.0 && z.abs() < 35.0)
                || (x.abs() < 6.0 && z.abs() > 10.0 && z.abs() < 36.0)
            {
                continue;
            }
            let proto = ((k + ring_idx) % 4) as u32;
            let scale = if proto.is_multiple_of(2) { 0.88 } else { 0.48 };
            let xf = Mat4::from_scale_rotation_translation(
                Vec3::splat(scale),
                Quat::from_rotation_y(-a + std::f32::consts::FRAC_PI_2),
                Vec3::new(x, 0.0, z),
            );
            placements.push(Placement::identified((ring_idx * 64 + k) as u64, proto, xf));
        }
    }

    // 2. Vast Outer Sanctuary Estate (`[-320m .. +320m]`, 20 × 20 regional 32m tiles)
    let mut rng = Random::new(0x51c9_a47d);
    for tile_z in -10i32..10 {
        for tile_x in -10i32..10 {
            let base_x = tile_x as f32 * 32.0;
            let base_z = tile_z as f32 * 32.0;
            for sub in 0..18 {
                let px = base_x + 2.5 + ((sub % 6) as f32 + rng.next() * 0.78) * 4.8;
                let pz = base_z + 2.5 + ((sub / 6) as f32 + rng.next() * 0.78) * 9.2;
                let r = (px * px + pz * pz).sqrt();
                if r < 58.0 {
                    continue;
                }
                let py = estate_ground_height(px, pz);
                let proto = if r < 96.0 && sub % 3 == 0 {
                    (sub % 4) as u32
                } else {
                    4 + ((sub
                        + (tile_x.unsigned_abs() as usize) * 3
                        + (tile_z.unsigned_abs() as usize) * 5)
                        % 4) as u32
                };
                let base_scale = match proto {
                    4 => 0.42,
                    5 | 6 => 0.78,
                    7 => 1.05,
                    p if p % 2 == 1 => 0.52,
                    _ => 0.92,
                };
                let scale = base_scale * (0.85 + 0.35 * rng.next());
                let xf = Mat4::from_scale_rotation_translation(
                    Vec3::splat(scale),
                    Quat::from_rotation_y(TAU * rng.next()),
                    Vec3::new(px, py, pz),
                );
                placements.push(Placement::identified(
                    1024 + (((tile_z + 10) * 20 + tile_x + 10) * 18) as u64 + sub as u64,
                    proto,
                    xf,
                ));
            }
        }
    }

    WorldIndex::cook(dir, prototypes, placements)
}
