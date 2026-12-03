//! Far-field (`640..2,800 m`) per-cell HLOD silhouettes (`district.mesh`) and outer-belt
//! Cluster-LOD forest crowns beyond the `±640 m` streamed corridor so high-altitude vistas
//! show continuous woodland and monuments with zero pop-in.
use super::{Form, Settings, cells::CoarseMap, terrain};
use crate::{
    assets::primitives::spawn_mesh,
    experiments::windward::coast::buildings,
    render::clusters::archive,
    scene::{
        Entity, Id, Instance, Mesh, World,
        regions::{CELL, REGIONAL_HLOD, RegionalHlod, pack_hlod_cell},
    },
};
use anyhow::Result;
use glam::{Mat3, Mat4, Quat, Vec3};
use std::path::Path;

fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Low-poly color-matched silhouettes indexed by `highlands::Form` for `FAR_DISTRICTS`.
fn distant_assets(w: &World, bindings: &[(Id, Id)]) -> Vec<Option<Mesh>> {
    use buildings::{Builder, Finish::*};
    bindings
        .iter()
        .enumerate()
        .map(|(i, &(id, _))| {
            let geo = w.entities.get(&id)?.mesh.as_ref()?;
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = Vec3::splat(f32::NEG_INFINITY);
            for &p in &geo.positions {
                let p = Vec3::from(p);
                lo = lo.min(p);
                hi = hi.max(p);
            }
            let (c, s) = ((lo + hi) * 0.5, hi - lo);
            let mut b = Builder::new();
            let is = |f: Form| i == f as usize;
            if is(Form::PineLeaves) || is(Form::BanyanLeaves) {
                for (offset, k) in [(v(-0.14, -0.18, 0.12), 0.72), (v(0.12, 0.18, -0.10), 0.76)] {
                    let center = c + offset * s;
                    let r = s * k * 0.49;
                    let ring = [
                        center + v(r.x, 0., 0.),
                        center + v(0., 0., -r.z),
                        center - v(r.x, 0., 0.),
                        center + v(0., 0., r.z),
                    ];
                    for j in 0..4 {
                        b.polygon(&[ring[j], ring[(j + 1) % 4], center + Vec3::Y * r.y], Pine);
                        b.polygon(
                            &[ring[(j + 1) % 4], ring[j], center - Vec3::Y * r.y * 0.36],
                            Pine,
                        );
                    }
                }
            } else if is(Form::PineWood) || is(Form::BanyanWood) {
                let base = v(0., lo.y, 0.);
                let radius = (s.x.min(s.z) * 0.07).clamp(0.14, 0.72);
                for j in 0..3 {
                    let p = |k: usize| {
                        let a = k as f32 * std::f32::consts::TAU / 3.;
                        base + radius * v(a.cos(), 0., a.sin())
                    };
                    b.polygon(&[p(j), p((j + 1) % 3), v(c.x, hi.y, c.z)], Timber);
                }
            } else if is(Form::Chalet) || is(Form::TimberHall) {
                let tall = is(Form::TimberHall);
                let (x, z, y) = if tall {
                    (5.6, 3.5, 5.0)
                } else {
                    (3.9, 3.1, 3.8)
                };
                b.block(
                    v(0., y / 2. - 0.4, 0.),
                    v(x * 2., y + 0.8, z * 2.),
                    if tall { Brick } else { Plaster },
                );
                b.roof(x + 0.49, z + 0.43, y, 2.5, if tall { Slate } else { Tile });
            } else if is(Form::BellTower) {
                b.block(v(0., 5.9, 0.), v(3.8, 12., 3.8), Plaster);
                b.roof(2.3, 2.3, 12., 4., Slate);
            } else if is(Form::Market) {
                b.block(v(0., 2.7, 0.), v(5.6, 0.45, 3.2), Tile);
                b.block(v(0., 1.0, 0.), v(4.9, 1.1, 2.15), Timber);
            } else if is(Form::Spire) || is(Form::JadeSpire) {
                let finish = if is(Form::JadeSpire) {
                    SeaGreen
                } else {
                    Plaster
                };
                b.block(
                    v(c.x, lo.y + s.y * 0.25, c.z),
                    v(s.x * 0.48, s.y * 0.50, s.z * 0.48),
                    finish,
                );
                let base_y = lo.y + s.y * 0.48;
                let r = s.x.max(s.z) * 0.22;
                let ring = [
                    v(c.x + r, base_y, c.z),
                    v(c.x, base_y, c.z - r),
                    v(c.x - r, base_y, c.z),
                    v(c.x, base_y, c.z + r),
                ];
                for j in 0..4 {
                    b.polygon(&[ring[j], ring[(j + 1) % 4], v(c.x, hi.y, c.z)], finish);
                }
            } else if is(Form::Obelisk)
                || is(Form::JadeObelisk)
                || is(Form::Shrine)
                || is(Form::JadeShrine)
            {
                let finish = if is(Form::JadeObelisk) || is(Form::JadeShrine) {
                    SeaGreen
                } else {
                    Plaster
                };
                b.block(c, Vec3::new(s.x * 0.65, s.y, s.z * 0.65), finish);
            } else if is(Form::Arch) {
                b.block(c + v(0., s.y * 0.37, 0.), v(s.x, s.y * 0.26, s.z), Plaster);
                for sign in [-1.0f32, 1.0] {
                    b.block(
                        c + v(sign * s.x * 0.38, -0.08 * s.y, 0.),
                        v(s.x * 0.20, s.y * 0.82, s.z),
                        Plaster,
                    );
                }
            } else if is(Form::Terrace) {
                b.block(c, s, Plaster);
            } else if is(Form::Courtyard) {
                b.block(c, Vec3::new(s.x, s.y.max(0.25), s.z), Tile);
            } else if is(Form::Goods) {
                b.block(c, s * 0.85, Timber);
            } else if is(Form::Basalt) {
                b.block(c, s * 0.78, Slate);
            } else if is(Form::Pavilion) {
                b.roof(0.48, 0.48, -0.2, 0.7, Tile);
            } else {
                return None;
            }
            Some(b.0)
        })
        .collect()
}

const OUTER_BELT_VERSION: u32 = 1;

/// Cook an outer-belt forest canopy mesh per `1,024 m` district outside the `±640 m` streamed band
/// so high-altitude aerial shots see continuous forest clothing the lower mountain slopes.
fn outer_belt_canopy(x0: f32, length: f32) -> Mesh {
    let mut out = Mesh {
        positions: vec![],
        normals: vec![],
        indices: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
    };
    let mut step_x = 0.0f32;
    while step_x < length {
        for side in [-1.0f32, 1.0] {
            let mut depth = 668.0f32;
            while depth < 1420.0 {
                let seed = ((x0 + step_x) as i32 as u32).wrapping_mul(0x9e37_79b9)
                    ^ ((depth * side) as i32 as u32).wrapping_mul(0x85eb_ca6b);
                let jitter_x = ((seed & 255) as f32 / 255. - 0.5) * 22.;
                let jitter_z = (((seed >> 8) & 255) as f32 / 255. - 0.5) * 22.;
                let wx = x0 + step_x + 14. + jitter_x;
                let wz = terrain::ROAD_Z + side * depth + jitter_z;
                let wy = terrain::height(wx, wz);
                let n = terrain::normal(wx, wz);
                if wy < 84.0 && n.y > 0.79 {
                    let h = 9.0 + ((seed >> 16) & 63) as f32 * 0.11;
                    let r = h * 0.44;
                    let base = Vec3::new(wx - x0, wy + h * 0.22, wz);
                    let apex = Vec3::new(wx - x0, wy + h, wz);
                    let ring = [
                        base + v(r, 0., 0.),
                        base + v(0., 0., -r),
                        base - v(r, 0., 0.),
                        base + v(0., 0., r),
                    ];
                    let first = out.positions.len() as u32;
                    for p in ring {
                        out.positions.push(p.into());
                        out.normals
                            .push((p - base + Vec3::Y * (r * 0.65)).normalize().into());
                        out.uv.push([0.5, 0.5]);
                    }
                    out.positions.push(apex.into());
                    out.normals.push(Vec3::Y.into());
                    out.uv.push([0.5, 1.0]);
                    for j in 0..4u32 {
                        out.indices
                            .extend([first + j, first + (j + 1) % 4, first + 4]);
                    }
                }
                depth += 28.0;
            }
        }
        step_x += 28.0;
    }
    out
}

pub(super) fn spawn(
    w: &mut World,
    cfg: &Settings,
    dir: &Path,
    bindings: &[(Id, Id)],
    coarse: &CoarseMap,
    harbor_palette_mat: Id,
    foliage_mat: Id,
) -> Result<()> {
    let district_cells = u32::from(cfg.sector_cells);
    let silhouettes = distant_assets(w, bindings);
    let distant_material = w.spawn(Entity {
        name: "Highland far-field silhouettes".into(),
        material: w.entities[&harbor_palette_mat].material.clone(),
        ..Default::default()
    });
    let hlod_setting = serde_json::to_value(RegionalHlod {
        horizon: (cfg.haze.end_m * 1.65).max(2800.0),
    })?;

    let (_, road_mat) = bindings[Form::Deck as usize];
    let mut road_ribbon = crate::assets::primitives::cube();
    let tiles_x = district_cells as f32;
    road_ribbon.uv = [[0., 0.], [tiles_x, 0.], [tiles_x, 1.], [0., 1.]].repeat(6);
    let horizon_road_mesh = spawn_mesh(w, "Highland horizon granite highway", road_ribbon);

    for start in (0..cfg.length_cells).step_by(district_cells as usize) {
        let end = (start + district_cells).min(cfg.length_cells);
        let west = start as f32 * CELL;
        let length = (end - start) as f32 * CELL;
        w.spawn(Entity {
            name: format!("Highland horizon highway @ {west} m"),
            local: Mat4::from_scale_rotation_translation(
                Vec3::new(length, 1.20, 15.8),
                Quat::IDENTITY,
                Vec3::new(west + length * 0.5, -0.64, terrain::ROAD_Z),
            ),
            instance: Some(Instance::new(horizon_road_mesh, Some(road_mat))),
            components: [(crate::render::vsm::RECEIVER_ONLY.into(), true.into())].into(),
            ..Default::default()
        });
        let mut scenery = buildings::Builder::new().0;
        for x in start..end {
            for z in -cfg.half_width_cells..=cfg.half_width_cells {
                let cell = [cfg.origin[0] + i64::from(x), cfg.origin[1] + z];
                let Some(parts) = coarse.get(&cell) else {
                    continue;
                };
                let cell_base = Vec3::new((x - start) as f32 * CELL, 0., z as f32 * CELL);
                let key = pack_hlod_cell((x - start) as i32, z as i32);
                for &(tag, xf, _) in parts {
                    let Some(idx) = (tag as usize).checked_sub(1) else {
                        continue;
                    };
                    let Some(Some(asset)) = silhouettes.get(idx) else {
                        continue;
                    };
                    let first = scenery.positions.len() as u32;
                    let normal = Mat3::from_mat4(xf).inverse().transpose();
                    for ((p, n), uv) in asset.positions.iter().zip(&asset.normals).zip(&asset.uv) {
                        scenery
                            .positions
                            .push((cell_base + xf.transform_point3((*p).into())).into());
                        scenery
                            .normals
                            .push((normal * Vec3::from(*n)).normalize_or_zero().into());
                        scenery.uv.push([uv[0], key]);
                    }
                    scenery
                        .indices
                        .extend(asset.indices.iter().map(|&i| i + first));
                }
            }
        }
        if !scenery.indices.is_empty() {
            let distant_mesh = spawn_mesh(w, "Highland district silhouettes", scenery);
            w.spawn(Entity {
                name: format!("Highland horizon district @ {west} m"),
                local: Mat4::from_translation(Vec3::X * west),
                instance: Some(Instance::new(distant_mesh, Some(distant_material))),
                components: [
                    (crate::render::vsm::RECEIVER_ONLY.into(), true.into()),
                    (REGIONAL_HLOD.into(), hlod_setting.clone()),
                ]
                .into(),
                ..Default::default()
            });
        }

        let belt_path = dir.join(format!(
            "outer-canopy-v{OUTER_BELT_VERSION}-{}.clod",
            west as i32
        ));
        if !belt_path.try_exists()? {
            let belt_mesh = outer_belt_canopy(west, length);
            if !belt_mesh.indices.is_empty() {
                archive::cook_and_save(&belt_path, belt_mesh, None, false)?;
            }
        }
        if belt_path.try_exists()? {
            let belt_id = archive::load(&belt_path)?.spawn_archived(
                w,
                "Outer mountain forest belt",
                &belt_path,
            );
            w.spawn(Entity {
                name: format!("Outer mountain forest @ {west} m"),
                local: Mat4::from_translation(Vec3::X * west),
                instance: Some(Instance::new(belt_id, Some(foliage_mat))),
                components: [(crate::render::vsm::RECEIVER_ONLY.into(), true.into())].into(),
                ..Default::default()
            });
        }
    }
    Ok(())
}
