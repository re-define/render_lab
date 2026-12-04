//! Deterministic cell-by-cell authoring of the Pilgrim Highway, alpine market villages,
//! foothill sanctuary temples, mountain beacon spires, hybrid-voxel groves, 5,000+ walkers,
//! and interactive roadside freight crates.
use super::{Form, Settings, terrain};
use crate::{
    assets::primitives::model,
    experiments::windward::residents::crowd,
    scene::{
        Id,
        regions::{CELL, Placement},
    },
};
use anyhow::Result;
use glam::{Mat4, Quat, Vec2, Vec3};
use std::{collections::BTreeMap, f32::consts::TAU};

pub(super) type CoarseMap = BTreeMap<[i64; 2], Vec<(Id, Mat4, Option<u64>)>>;

pub(super) struct Authoring {
    pub origin: [i64; 2],
    pub length_cells: u32,
    pub half_width_cells: i64,
    pub road_crowd_base: u32,
    pub plaza_crowd_base: u32,
    pub cargo_proto: u32,
    pub cargo_tag: Id,
    pub prototype_tags: Vec<Id>,
    pub next_key: u64,
    pub rows: Vec<Placement>,
    pub coarse: CoarseMap,
}

fn mix(mut v: u32) -> u32 {
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

fn hash(x: i32, z: i32, salt: u32) -> u32 {
    mix((x as u32)
        .wrapping_mul(0x9e37_79b9)
        .wrapping_add((z as u32).wrapping_mul(0x85eb_ca6b))
        ^ salt.wrapping_mul(0xc2b2_ae35))
}

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / 16_777_216.
}

impl Authoring {
    /// Convert local world metres `(wx, wy, wz)` into an integer cell + clamped `[0, 32)` local matrix.
    fn split_world(&self, world_xf: Mat4) -> Option<([i64; 2], Mat4)> {
        let p = world_xf.w_axis.truncate();
        let cx = (p.x / CELL).floor() as i64;
        let cz = (p.z / CELL).floor() as i64;
        if cx < 0
            || cx >= i64::from(self.length_cells)
            || cz < -self.half_width_cells
            || cz > self.half_width_cells
        {
            return None;
        }
        let lx = (p.x - cx as f32 * CELL).clamp(0.005, CELL - 0.005);
        let lz = (p.z - cz as f32 * CELL).clamp(0.005, CELL - 0.005);
        let mut local = world_xf;
        local.w_axis.x = lx;
        local.w_axis.z = lz;
        Some(([self.origin[0] + cx, self.origin[1] + cz], local))
    }

    /// Place an authored prototype at world transform `world_xf`; when `in_coarse` is true, also
    /// register an identified 1:1 coarse cell proxy so `384..640 m` transitions are seamless.
    pub fn put_world(&mut self, proto: u32, tag: Id, world_xf: Mat4, in_coarse: bool) {
        let Some((cell, local)) = self.split_world(world_xf) else {
            return;
        };
        let key = self.next_key;
        self.next_key += 1;
        self.rows.push(Placement::in_cell(key, proto, cell, local));
        if in_coarse {
            self.coarse
                .entry(cell)
                .or_default()
                .push((tag, local, Some(key)));
        }
    }

    pub fn landmark(&mut self, form: Form, world_xf: Mat4) {
        let proto = form as u32;
        self.put_world(proto, form as Id + 1, world_xf, true);
    }

    pub fn tree(&mut self, pine: bool, base: Vec3, scale: f32, yaw: f32) {
        let (wood, leaves) = if pine {
            (Form::PineWood, Form::PineLeaves)
        } else {
            (Form::BanyanWood, Form::BanyanLeaves)
        };
        let xf = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_rotation_y(yaw),
            base,
        );
        self.landmark(wood, xf);
        self.landmark(leaves, xf);
    }

    fn walker(&mut self, base_proto: u32, pos: Vec3, variant: u32, scale: f32) {
        let proto = base_proto + variant % crowd::VARIANTS;
        let tag = self.prototype_tags[proto as usize];
        let yaw = crowd::variant_yaw(variant);
        let xf = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_rotation_y(yaw),
            pos,
        );
        self.put_world(proto, tag, xf, true);
    }
}

pub(super) fn near_special_plaza(x: f32, z: f32, margin: f32) -> bool {
    let p = Vec2::new(x, z);
    for &(px, pz, half) in &[(780.0f32, 42.0f32, 22.0f32), (3960.0, 42.0, 22.0)] {
        let d = (p - Vec2::new(px, pz)).abs();
        if d.x.max(d.y) < half + margin {
            return true;
        }
    }
    let k_temple = ((x - 320.) / 640.).round() as i32;
    if k_temple >= 0 {
        let d = (p - terrain::temple_site(k_temple)).abs();
        if d.x.max(d.y) < terrain::TEMPLE_HALF + margin {
            return true;
        }
    }
    let k_plaza = ((x - 600.) / 1150.).round() as i32;
    if k_plaza >= 0 {
        let d = (p - terrain::plaza_site(k_plaza)).abs();
        if d.x.max(d.y) < terrain::PLAZA_HALF + margin {
            return true;
        }
    }
    false
}

pub(super) fn populate_world(auth: &mut Authoring, cfg: &Settings) -> Result<()> {
    // Small outcrops and felled stumps at the edge of the road, shared by both visual tiers.
    for c in (1..cfg.length_cells).step_by(6) {
        let x = c as f32 * CELL + 9.;
        for (offset, form, scale) in [(0., Form::Boulder, 2.4), (5., Form::Stump, 1.8)] {
            let wx = x + offset;
            let wz = if c % 12 == 1 { -17. } else { 22. };
            let xf = Mat4::from_scale_rotation_translation(
                Vec3::splat(scale),
                Quat::from_rotation_y(unit(hash(c as i32, offset as i32, 73)) * TAU),
                Vec3::new(wx, terrain::height(wx, wz), wz),
            );
            auth.landmark(form, xf);
        }
    }
    // 1. Foothill Astral Sanctuary Temples every 640 m along z = -100 m.
    let temple_count = ((cfg.length_cells as f32 * CELL - 320.) / 640.).floor() as i32 + 1;
    for k in 0..temple_count.max(0) {
        let center = terrain::temple_site(k);
        if center.x + terrain::TEMPLE_HALF >= cfg.length_cells as f32 * CELL - 32. {
            continue;
        }
        build_temple(auth, k, center);
    }

    // 2. Six colossal mountain-crest Astral Beacon Spires framing the skyline.
    for (idx, &(wx, wz)) in [
        (920.0f32, 540.0f32),
        (1680.0, -520.0),
        (2460.0, 560.0),
        (3240.0, -545.0),
        (4180.0, 535.0),
        (5120.0, -530.0),
    ]
    .iter()
    .enumerate()
    {
        if wx < cfg.length_cells as f32 * CELL - 64. {
            let wy = terrain::height(wx, wz) - 0.6;
            let form = if idx % 2 == 0 {
                Form::Spire
            } else {
                Form::JadeSpire
            };
            auth.landmark(
                form,
                Mat4::from_scale_rotation_translation(
                    Vec3::splat(2.35),
                    Quat::from_rotation_y(idx as f32 * 0.7),
                    Vec3::new(wx, wy, wz),
                ),
            );
        }
    }

    // 3. Per-cell highway, market villages, lakeshores, boulders, hybrid-voxel groves, and ferns.
    for x in 0..cfg.length_cells {
        populate_highway_cell(auth, cfg, x);
        for z in -cfg.half_width_cells..=cfg.half_width_cells {
            if z == 0 {
                continue;
            }
            if z.abs() == 1 {
                populate_roadside_band(auth, x, z);
            } else {
                populate_wilderness_cell(auth, x, z);
            }
        }
    }
    Ok(())
}

fn build_temple(auth: &mut Authoring, k: i32, center: Vec2) {
    let y = terrain::TEMPLE_HEIGHT;
    let is_jade = k % 2 == 1;
    // Four 22m × 22m terrace slabs (each inside its own cell quadrant so bounds stay compact).
    for ox in [-11.0f32, 11.0] {
        for oz in [-11.0f32, 11.0] {
            auth.landmark(
                Form::Terrace,
                model(
                    Vec3::new(center.x + ox, y - 0.65, center.y + oz),
                    Vec3::new(22.0, 1.3, 22.0),
                ),
            );
        }
    }
    // Central Astral Armillary Spire.
    auth.landmark(
        if is_jade {
            Form::JadeSpire
        } else {
            Form::Spire
        },
        Mat4::from_scale_rotation_translation(
            Vec3::splat(1.18),
            Quat::from_rotation_y(k as f32 * 0.45),
            Vec3::new(center.x, y, center.y),
        ),
    );
    // Four corner Helical Runic Obelisks.
    for (i, (dx, dz)) in [
        (-16.5f32, -16.5f32),
        (16.5, -16.5),
        (16.5, 16.5),
        (-16.5, 16.5),
    ]
    .into_iter()
    .enumerate()
    {
        let ob_form = if (i + k as usize).is_multiple_of(2) {
            Form::Obelisk
        } else {
            Form::JadeObelisk
        };
        auth.landmark(
            ob_form,
            Mat4::from_rotation_translation(
                Quat::from_rotation_y(i as f32 * std::f32::consts::FRAC_PI_2),
                Vec3::new(center.x + dx, y, center.y + dz),
            ),
        );
    }
    // Three Corinthian Colonnade Arches with Relief Medallions (North entrance + East/West wings).
    for (dx, dz, yaw) in [
        (0.0f32, 19.5f32, 0.0f32),
        (-19.5, 0.0, std::f32::consts::FRAC_PI_2),
        (19.5, 0.0, -std::f32::consts::FRAC_PI_2),
    ] {
        let arch_xf = Mat4::from_scale_rotation_translation(
            Vec3::splat(0.94),
            Quat::from_rotation_y(yaw),
            Vec3::new(center.x + dx, y, center.y + dz),
        );
        auth.landmark(Form::Arch, arch_xf);
        for side_x in [-2.4f32, 2.4] {
            let med_xf = arch_xf
                * Mat4::from_translation(Vec3::new(side_x, 8.2, 0.88))
                * Mat4::from_scale(Vec3::splat(0.68));
            auth.landmark(Form::Medallion, med_xf);
        }
    }
    // Two Sanctuary Sundial Shrines.
    for (idx, dx) in [-9.5f32, 9.5].into_iter().enumerate() {
        let sh = if idx == 0 {
            Form::Shrine
        } else {
            Form::JadeShrine
        };
        auth.landmark(
            sh,
            Mat4::from_translation(Vec3::new(center.x + dx, y, center.y - 11.5)),
        );
    }
    // Four sacred banyan & pine trees framing the outer corners of the terrace.
    for (i, (dx, dz)) in [
        (-24.5f32, -22.0f32),
        (24.5, -22.0),
        (24.5, 22.0),
        (-24.5, 22.0),
    ]
    .into_iter()
    .enumerate()
    {
        let wx = center.x + dx;
        let wz = center.y + dz;
        auth.tree(
            i % 2 == 0,
            Vec3::new(wx, terrain::height(wx, wz), wz),
            1.15,
            i as f32 * 1.3,
        );
    }
    // 18 Sanctuary Pilgrims strolling across the flat temple terrace.
    for p_idx in 0..18u32 {
        let h = hash(k, p_idx as i32, 701);
        let px = center.x + (unit(h) - 0.5) * 22.;
        let pz = center.y + (unit(h.rotate_left(13)) - 0.5) * 28.;
        if (px - center.x).abs() < 4.8 && (pz - center.y).abs() < 4.8 {
            continue;
        }
        auth.walker(
            auth.plaza_crowd_base,
            Vec3::new(px, y + 0.02, pz),
            h >> 11,
            0.94 + 0.12 * unit(h.rotate_left(7)),
        );
    }
}

fn populate_highway_cell(auth: &mut Authoring, cfg: &Settings, x: u32) {
    let x0 = x as f32 * CELL;
    // 32m × 16m granite road slab (`top = 0.0 m`) centered at `ROAD_Z = 16.0`.
    auth.landmark(
        Form::Deck,
        model(
            Vec3::new(x0 + 16., -0.65, terrain::ROAD_Z),
            Vec3::new(32., 1.3, 16.),
        ),
    );
    for side in [8.25f32, 23.75] {
        auth.landmark(
            Form::Curb,
            model(Vec3::new(x0 + 16., 0.09, side), Vec3::new(32., 0.18, 0.48)),
        );
    }
    // Triumphal Corinthian Arch spanning the highway every 16 cells (512 m).
    if x % 16 == 6 {
        let arch_xf = Mat4::from_scale_rotation_translation(
            Vec3::splat(1.18),
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            Vec3::new(x0 + 16., 0., terrain::ROAD_Z),
        );
        auth.landmark(Form::Arch, arch_xf);
        for sx in [-2.6f32, 2.6] {
            auth.landmark(
                Form::Medallion,
                arch_xf
                    * Mat4::from_translation(Vec3::new(sx, 8.65, 0.92))
                    * Mat4::from_scale(Vec3::splat(0.72)),
            );
        }
    } else if x % 8 == 3 {
        // Wayside Runic Obelisk milestone & shrine on opposite shoulders.
        auth.landmark(
            if (x / 8).is_multiple_of(2) {
                Form::Obelisk
            } else {
                Form::JadeObelisk
            },
            Mat4::from_translation(Vec3::new(x0 + 8., 0., 5.2)),
        );
        auth.landmark(
            Form::Shrine,
            Mat4::from_translation(Vec3::new(x0 + 24., 0., 26.8)),
        );
    }

    // Wayside trees & market stalls along the outer grass verges (`z = 2.6` and `29.4`) of cell z=0.
    let h0 = hash(x as i32, 0, 19);
    if !x.is_multiple_of(3) {
        for (idx, wz) in [2.6f32, 29.4].into_iter().enumerate() {
            let wx = x0 + 6. + 20. * unit(h0.rotate_left(idx as u32 * 9 + 3));
            if !near_special_plaza(wx, wz, 8.) {
                let wy = terrain::height(wx, wz);
                auth.tree(
                    (x as usize + idx).is_multiple_of(2),
                    Vec3::new(wx, wy, wz),
                    0.92 + 0.32 * unit(h0.rotate_left(17)),
                    unit(h0.rotate_left(23)) * TAU,
                );
            }
        }
    } else {
        // Roadside market cluster + interactive dynamic wooden freight crates!
        for &(dx, wz) in &[(10.0f32, 5.2f32), (22.0, 26.8)] {
            auth.landmark(
                Form::Market,
                Mat4::from_translation(Vec3::new(
                    x0 + dx,
                    terrain::height(x0 + dx, wz).max(-0.05),
                    wz,
                )),
            );
        }
        if x > 1 && x + 2 < cfg.length_cells {
            for c_idx in 0..8u32 {
                let hc = hash(x as i32, c_idx as i32, 911);
                let side_z = if c_idx % 2 == 0 {
                    9.45 + 0.55 * unit(hc)
                } else {
                    22.55 - 0.55 * unit(hc)
                };
                let wx = x0 + 4.0 + 24.0 * unit(hc.rotate_left(11));
                let crate_xf = Mat4::from_scale_rotation_translation(
                    Vec3::splat(0.88),
                    Quat::from_rotation_y(unit(hc.rotate_left(5)) * TAU),
                    Vec3::new(wx, 0.46 + (c_idx / 6) as f32 * 0.90, side_z),
                );
                auth.put_world(auth.cargo_proto, auth.cargo_tag, crate_xf, true);
            }
        }
    }

    // Highway Pilgrim Caravans (4 lanes inside z = 10..22).
    let lanes = [10.4f32, 13.1, 18.9, 21.6];
    let margin = 28.0f32;
    let max_x = cfg.length_cells as f32 * CELL - margin;
    for n in 0..cfg.road_walkers_per_cell {
        let hw = hash(x as i32, n as i32, 313);
        let frac = (n as f32 + 0.15 + 0.7 * unit(hw)) / cfg.road_walkers_per_cell.max(1) as f32;
        let wx = (x0 + frac * CELL).clamp(margin, max_x);
        let wz = lanes[((n + x) % 4) as usize] + (unit(hw.rotate_left(9)) - 0.5) * 1.1;
        auth.walker(
            auth.road_crowd_base,
            Vec3::new(wx, 0.02, wz),
            hw >> 16,
            0.93 + 0.14 * unit(hw.rotate_left(19)),
        );
    }
}

fn populate_roadside_band(auth: &mut Authoring, x: u32, z: i64) {
    let x0 = x as f32 * CELL;
    let z0 = z as f32 * CELL;
    let h = hash(x as i32, z as i32, 57);
    // Alternating alpine market villages (5 cells long every 9 cells) and forested meadows.
    let in_village = ((x / 5) + if z > 0 { 0 } else { 2 }) % 3 != 2;
    let center_x = x0 + 16.;
    let center_z = z0 + 16.;
    if near_special_plaza(center_x, center_z, 18.) || terrain::in_lake(center_x, center_z, 12.) {
        return;
    }
    if in_village {
        let lane_z = z0 + if z > 0 { 13.5 } else { 18.5 };
        let lane_y = terrain::height(center_x, lane_z);
        auth.landmark(
            Form::Courtyard,
            Mat4::from_translation(Vec3::new(center_x, lane_y + 0.12, lane_z)),
        );
        // Two alpine chalets / timber halls / bell towers per village cell.
        for slot in 0..2u32 {
            let hs = hash(x as i32, z as i32, 200 + slot);
            let bx = x0 + 8.0 + slot as f32 * 16.0 + (unit(hs) - 0.5) * 2.2;
            let bz = z0 + if z > 0 { 23.0 } else { 9.0 } + (unit(hs.rotate_left(11)) - 0.5) * 2.0;
            if near_special_plaza(bx, bz, 12.) {
                continue;
            }
            let by = terrain::height(bx, bz);
            let form = if (x + slot).is_multiple_of(9) {
                Form::BellTower
            } else if hs.is_multiple_of(3) {
                Form::TimberHall
            } else {
                Form::Chalet
            };
            let yaw = if z > 0 { std::f32::consts::PI } else { 0. }
                + (unit(hs.rotate_left(7)) - 0.5) * 0.28;
            auth.landmark(
                form,
                Mat4::from_scale_rotation_translation(
                    Vec3::splat(0.88 + 0.22 * unit(hs.rotate_left(17))),
                    Quat::from_rotation_y(yaw),
                    Vec3::new(bx, by, bz),
                ),
            );
        }
        auth.landmark(
            Form::Goods,
            Mat4::from_translation(Vec3::new(
                x0 + 16.,
                terrain::height(x0 + 16., lane_z + if z > 0 { -3.5 } else { 3.5 }),
                lane_z + if z > 0 { -3.5 } else { 3.5 },
            )),
        );
        // Village garden tree + 4 strolling townsfolk on the courtyard terrace.
        let tx = x0 + 27.0;
        let tz = z0 + if z > 0 { 27.5 } else { 4.5 };
        auth.tree(
            !h.is_multiple_of(3),
            Vec3::new(tx, terrain::height(tx, tz), tz),
            0.95 + 0.25 * unit(h),
            unit(h.rotate_left(13)) * TAU,
        );
        if x > 1 && x + 2 < auth.length_cells {
            for v_idx in 0..4u32 {
                let hv = hash(x as i32, z as i32 * 8 + v_idx as i32, 607);
                let vx = x0 + 9.0 + 14.0 * unit(hv);
                let vz = lane_z + (unit(hv.rotate_left(9)) - 0.5) * 2.4;
                auth.walker(
                    auth.plaza_crowd_base,
                    Vec3::new(vx, terrain::height(vx, vz) + 0.04, vz),
                    hv >> 14,
                    0.94 + 0.12 * unit(hv.rotate_left(5)),
                );
            }
        }
    } else {
        populate_wilderness_cell(auth, x, z);
    }
}

fn populate_wilderness_cell(auth: &mut Authoring, x: u32, z: i64) {
    let x0 = x as f32 * CELL;
    let z0 = z as f32 * CELL;
    let h_cell = hash(x as i32, z as i32, 89);

    // Sample up to 3 jittered tree slots per 32 m × 32 m cell.
    for slot in 0..3u32 {
        let hs = hash(x as i32, z as i32, 400 + slot);
        let wx = x0 + 4.0 + 24.0 * unit(hs);
        let wz = z0 + 4.0 + 24.0 * unit(hs.rotate_left(13));
        if terrain::in_lake(wx, wz, 5.0) || near_special_plaza(wx, wz, 10.0) {
            continue;
        }
        let wy = terrain::height(wx, wz);
        let n = terrain::normal(wx, wz);
        if !(terrain::WATER_Y + 0.35..=86.0).contains(&wy) || n.y < 0.78 {
            if wy > 55.0 && slot == 0 && hs.is_multiple_of(2) {
                auth.landmark(
                    Form::Basalt,
                    model(
                        Vec3::new(wx, wy - 0.4, wz),
                        Vec3::new(
                            12.0 + 6.0 * unit(hs),
                            4.5 + 3.0 * unit(hs.rotate_left(7)),
                            10.0,
                        ),
                    ),
                );
            }
            continue;
        }
        let pine = wy > 26.0 || !hs.is_multiple_of(3);
        let scale = (0.85 + 0.52 * unit(hs.rotate_left(7))) * (1.0 - (wy / 160.0).clamp(0.0, 0.35));
        auth.tree(
            pine,
            Vec3::new(wx, wy, wz),
            scale,
            unit(hs.rotate_left(19)) * TAU,
        );
    }

    // Blossom Ferns carpeting clearings and lakeshores (fine-page detail only; sub-pixel past 384 m).
    if z.abs() <= 14 {
        for f_slot in 0..3u32 {
            let hf = hash(x as i32, z as i32, 820 + f_slot);
            let wx = x0 + 3.0 + 26.0 * unit(hf);
            let wz = z0 + 3.0 + 26.0 * unit(hf.rotate_left(11));
            if terrain::in_lake(wx, wz, 1.5) || near_special_plaza(wx, wz, 6.0) {
                continue;
            }
            let wy = terrain::height(wx, wz);
            if (terrain::WATER_Y + 0.2..58.0).contains(&wy) && terrain::normal(wx, wz).y > 0.84 {
                auth.landmark(
                    Form::Fern,
                    Mat4::from_scale_rotation_translation(
                        Vec3::splat(0.85 + 0.55 * unit(hf.rotate_left(5))),
                        Quat::from_rotation_y(unit(hf.rotate_left(17)) * TAU),
                        Vec3::new(wx, wy, wz),
                    ),
                );
            }
        }
    }

    // Occasional basalt outcrop, wayside pavilion or alpine heath scrub.
    if h_cell.is_multiple_of(4) {
        let wx = x0 + 16.0 + (unit(h_cell) - 0.5) * 14.0;
        let wz = z0 + 16.0 + (unit(h_cell.rotate_left(9)) - 0.5) * 14.0;
        let wy = terrain::height(wx, wz);
        if !terrain::in_lake(wx, wz, 4.0)
            && !near_special_plaza(wx, wz, 8.0)
            && wy > terrain::WATER_Y + 0.5
        {
            if z.abs() <= 6 && h_cell.is_multiple_of(16) {
                auth.landmark(
                    Form::Pavilion,
                    model(Vec3::new(wx, wy + 1.8, wz), Vec3::new(4.2, 3.6, 4.2)),
                );
            } else if wy < 68.0 {
                auth.landmark(
                    Form::Scrub,
                    Mat4::from_scale_rotation_translation(
                        Vec3::splat(1.1 + 0.5 * unit(h_cell.rotate_left(5))),
                        Quat::from_rotation_y(unit(h_cell.rotate_left(15)) * TAU),
                        Vec3::new(wx, wy, wz),
                    ),
                );
            } else {
                auth.landmark(
                    Form::Basalt,
                    model(Vec3::new(wx, wy - 0.3, wz), Vec3::new(13.0, 4.2, 10.5)),
                );
            }
        }
    }
}
