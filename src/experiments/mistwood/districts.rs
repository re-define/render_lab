//! Canopy, understory, collision and far silhouettes share a deterministic placement.
use super::crowns::Crown;
use super::{Settings, flora::*, terrain::*};
use crate::{
    assets::foliage::{self, Random},
    physics::{BoxCollider, COLLIDER},
    scene::{
        Entity, Id, World,
        regions::{
            CELL, Placement, Prototype, REGIONAL_HLOD, RegionalHlod, VisualAsset, VisualPart,
            VisualSector, WorldIndex, cell_offset, pack_hlod_cell,
        },
    },
};
use anyhow::Result;
use glam::{Mat4, Quat, Vec3};
use std::path::Path;
const CELLS: i32 = DISTRICT / 32;
fn part(asset: VisualAsset, material: Id, name: &str) -> VisualPart {
    VisualPart {
        name: name.into(),
        asset,
        material,
        local: Mat4::IDENTITY,
        components: [(
            crate::render::lighting::shadows::RECEIVER_ONLY.into(),
            true.into(),
        )]
        .into(),
    }
}
fn grove(x: f32, z: f32) -> f32 {
    ((x * 0.021 + z * 0.019).sin() + 0.65 * (z * 0.047 - x * 0.009).cos()) / 1.65
}
fn rng(seed: u32, x: i32, z: i32) -> Random {
    let mut n = seed ^ (x as u32).wrapping_mul(0x9e3779b9) ^ (z as u32).wrapping_mul(0x85ebca6b);
    n ^= n >> 16;
    n = n.wrapping_mul(0x7feb352d);
    Random::new((n ^ (n >> 15)).max(1))
}
fn habitat(x: f32, z: f32, margin: f32) -> bool {
    (x - river(z)).abs() > 15. + margin && (x - trail(z)).abs() > 2. + margin
}
pub(super) fn cook(w: &World, cfg: &Settings, p: &Palette, dir: &Path) -> Result<WorldIndex> {
    let mut prototypes = Vec::new();
    for (i, b) in p.bindings.iter().enumerate() {
        let mut e = Entity::default();
        let solid = matches!(i, PINE_WOOD | BROAD_WOOD | SCAN_TRUNK | STUMP);
        if solid {
            e.name = "Forest trunk".into();
            e.components.insert(
                COLLIDER.into(),
                serde_json::to_value(BoxCollider {
                    center: Vec3::Y * 1.25,
                    half_extents: Vec3::new(0.19, 1.25, 0.19),
                    ..Default::default()
                })?,
            );
        }
        prototypes.push(Prototype {
            mesh: b.tag,
            entity: e,
            interactive: solid,
        });
    }
    let crowns = p
        .horizon
        .map(|_| {
            [1, 3, 5]
                .map(|i| Crown::from_asset(w, p.bindings[i].mesh))
                .into_iter()
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    let mut rows = Vec::new();
    let mut coarse = Vec::new();
    let cut = serde_json::to_value(RegionalHlod {
        horizon: cfg.horizon_m,
    })?;
    let half = cfg.districts_per_side / 2;
    let group = cfg.visual_sector_size_m / DISTRICT;
    let side = cfg.districts_per_side / group;
    let mut sectors = Vec::with_capacity((side * side) as usize);
    for z in 0..side {
        for x in 0..side {
            sectors.push(VisualSector {
                cell: [
                    i64::from((x * group - half) * CELLS),
                    i64::from((z * group - half) * CELLS),
                ],
                bounds: [
                    0.,
                    0.,
                    cfg.visual_sector_size_m as f32,
                    cfg.visual_sector_size_m as f32,
                ],
                parts: Vec::new(),
            });
        }
    }
    for tz in -half..half {
        for tx in -half..half {
            let x = tx * DISTRICT;
            let z = tz * DISTRICT;
            let anchor = [i64::from(tx * CELLS), i64::from(tz * CELLS)];
            let (ground, field) = ground(x, z);
            let ground_proto = prototypes.len() as u32;
            prototypes.push(Prototype::heightfield(
                dir,
                format!("Mistwood ground {tx} {tz}"),
                &field,
            )?);
            rows.push(Placement::in_cell(
                rows.len() as u64 + 1,
                ground_proto,
                anchor,
                Mat4::IDENTITY,
            ));
            let mut far = foliage::empty();
            for cz in 0..CELLS {
                for cx in 0..CELLS {
                    let cell = [anchor[0] + i64::from(cx), anchor[1] + i64::from(cz)];
                    let mut objects = Vec::new();
                    let mut random = rng(cfg.seed, cell[0] as i32, cell[1] as i32);
                    let mut put = |kind: usize, local: Mat4| {
                        let key = rows.len() as u64 + 1;
                        rows.push(Placement::in_cell(key, kind as u32, cell, local));
                        objects.push((p.bindings[kind].tag, local, Some(key)));
                    };
                    let origin = Vec3::new(cell[0] as f32 * CELL, 0., cell[1] as f32 * CELL);
                    for j in 0..cfg.canopy_strata {
                        for i in 0..cfg.canopy_strata {
                            let lx = (i as f32 + 0.1 + 0.8 * random.next()) * CELL
                                / cfg.canopy_strata as f32;
                            let lz = (j as f32 + 0.1 + 0.8 * random.next()) * CELL
                                / cfg.canopy_strata as f32;
                            let (wx, wz) = (lx + origin.x, lz + origin.z);
                            let patch = grove(wx, wz);
                            if !habitat(wx, wz, 1.7) || (patch < -0.58 && random.next() < 0.53) {
                                continue;
                            }
                            let upland = (wx - river(wz)).abs() > 116.;
                            let pick = random.next();
                            let kind = if upland && pick < 0.64 || pick < 0.09 {
                                0
                            } else if pick < 0.23 {
                                1
                            } else {
                                2
                            };
                            let size = (0.85 + 0.69 * random.next()) * [1.52, 1.17, 2.48][kind];
                            let yaw = random.next() * std::f32::consts::TAU;
                            let base = Vec3::new(lx, height(wx, wz) - 0.04, lz);
                            let xf = Mat4::from_scale_rotation_translation(
                                Vec3::splat(size),
                                Quat::from_rotation_y(yaw),
                                base,
                            );
                            let start = [PINE_WOOD, BROAD_WOOD, SCAN_BRANCH][kind];
                            for k in start..start + if kind == 2 { 3 } else { 2 } {
                                put(k, xf);
                            }
                            if let Some(crowns) = &crowns {
                                crowns[kind].append(
                                    &mut far,
                                    base + Vec3::new(cx as f32 * CELL, 0., cz as f32 * CELL),
                                    size,
                                    yaw,
                                    pack_hlod_cell(cx, cz),
                                    kind,
                                );
                            }
                        }
                    }
                    for _ in 0..cfg.understory_per_cell {
                        let lx = CELL * random.next();
                        let lz = CELL * random.next();
                        let wx = origin.x + lx;
                        let wz = origin.z + lz;
                        if super::super::effects::river::shore(wx, wz) < 0.45
                            || (wx - trail(wz)).abs() < 2.2
                        {
                            continue;
                        }
                        let roll = random.next();
                        let k = if roll < 0.045 {
                            ROCK
                        } else if roll < 0.075 {
                            STUMP
                        } else if roll < 0.30 {
                            FERN
                        } else {
                            GRASS
                        };
                        let size = match k {
                            ROCK => 0.6 + random.next() * 2.,
                            STUMP => 0.7 + random.next() * 0.6,
                            GRASS => 0.85 + random.next() * 0.65,
                            _ => 0.5 + random.next() * 0.8,
                        };
                        let xf = Mat4::from_scale_rotation_translation(
                            Vec3::splat(size),
                            Quat::from_rotation_arc(
                                Vec3::Y,
                                Vec3::new(
                                    height(wx - 0.5, wz) - height(wx + 0.5, wz),
                                    1.,
                                    height(wx, wz - 0.5) - height(wx, wz + 0.5),
                                )
                                .normalize(),
                            ) * Quat::from_rotation_y(random.next() * std::f32::consts::TAU),
                            Vec3::new(lx, height(wx, wz) - 0.04, lz),
                        );
                        put(k, xf);
                    }
                    if !objects.is_empty() {
                        coarse.push((cell, objects));
                    }
                }
            }
            let mut parts = vec![part(
                VisualAsset::cook_mesh(dir, &ground)?,
                p.soil,
                "Forest floor",
            )];
            if let Some(stream) = water(x, z) {
                parts.push(part(
                    VisualAsset::cook_mesh(dir, &stream)?,
                    p.water,
                    "Creek",
                ));
            }
            if let Some(material) = p.horizon
                && !far.indices.is_empty()
            {
                let mut canopy = part(
                    VisualAsset::cook_mesh(dir, &far)?,
                    material,
                    "Distant crowns",
                );
                canopy.components.insert(REGIONAL_HLOD.into(), cut.clone());
                parts.push(canopy);
            }
            let sector_index = ((tz + half) / group) * side + (tx + half) / group;
            let sector = &mut sectors[sector_index as usize];
            if sector.cell != anchor {
                let offset = Mat4::from_translation(cell_offset(anchor, sector.cell));
                for part in &mut parts {
                    part.local = offset * part.local;
                }
            }
            sector.parts.extend(parts);
        }
    }
    let mut idx = WorldIndex::cook_with_sector_size(dir, prototypes, rows, CELLS as u16)?;
    coarse.sort_by_key(|(cell, _)| *cell);
    for (cell, parts) in coarse {
        idx.set_cell_proxies_identified(cell, parts)?;
    }
    idx.package_coarse_geometry()?;
    idx.set_visual_sectors(cfg.horizon_m, sectors)?;
    Ok(idx)
}
