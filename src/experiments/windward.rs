//! Windward Reach, a continuous tidal causeway with cell-local terrain, signals and a walking character.
mod coast;
pub mod residents;
mod shadows;
use super::assembly::{Primary, Registration};
use crate::{
    assets::{citadel as heritage, primitives},
    movement::character::CharacterBody,
    physics::BoxCollider,
    render::{
        Camera, CameraRoute,
        clusters::{self, RegionClusterBinding, archive},
    },
    scene::{
        Entity, Id, Instance, Interpolation, Light, Material, Mesh, MotionPolicy, Track,
        TrackValues, World,
        regions::{Placement, Prototype, WorldIndex},
    },
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::{path::Path, sync::Arc};

const SETTING: &str = "lab.windward_reach";
const RIDGE: &str = "lab.windward_reach.basalt";
const ARCHIVE: &str = "lab.windward_reach.clod";
pub(super) const FAR_DISTRICTS: &str = "lab.windward.far_districts";
#[derive(Serialize, Deserialize, Clone, Copy)]
#[serde(deny_unknown_fields)]
struct Settings {
    origin: [i64; 2],
    length_cells: u32,
    half_width_cells: i64,
    sector_cells: u16,
    startup_refinement_frames: u16,
    visual_radius: f32,
    prefetch_margin: f32,
    haze: clusters::plant::DistanceHaze,
    walk_speed_m_s: f32,
    tour_seconds: f32,
    signal_period_seconds: f32,
}
impl Settings {
    fn validate(self) -> Result<()> {
        self.haze.validate()?;
        ensure!(
            (80..=4096).contains(&self.length_cells)
                && (4..=32).contains(&self.half_width_cells)
                && self.sector_cells.is_power_of_two()
                && self.sector_cells <= 64
                && self.origin.iter().all(|&x| x.checked_add(4096).is_some()
                    && x.checked_sub(self.half_width_cells).is_some()),
            "invalid causeway extent"
        );
        ensure!(
            [
                self.walk_speed_m_s,
                self.tour_seconds,
                self.signal_period_seconds
            ]
            .iter()
            .all(|v| v.is_finite() && *v > 0.),
            "invalid causeway timing"
        );
        Ok(())
    }
}
pub(super) const MODULE: Registration = Registration {
    key: SETTING,
    root_writers: &[],
    primary: Primary::Visibility,
    restore: Some(restore),
    install: |w, a| {
        let cfg: Settings = serde_json::from_value(
            w.first_raw_component(SETTING)
                .context("missing causeway settings")?
                .1
                .clone(),
        )?;
        cfg.validate()?;
        residents::install(&mut a.schedule)?;
        shadows::install(w, a)?;
        coast::install(a);
        a.camera = Some(camera(0.));
        a.camera_route = Some(CameraRoute {
            seconds: cfg.tour_seconds,
            sample: camera,
        });
        Ok(())
    },
};
pub fn camera(progress: f32) -> Camera {
    let t = progress.clamp(0., 1.);
    let smooth = |v: f32| {
        let v = v.clamp(0., 1.);
        v * v * (3. - 2. * v)
    };
    let outbound = 7.5 * smooth(t / 0.16) + 2040.5 * smooth((t - 0.16) / 0.36);
    let back = smooth((t - 0.52) / 0.48);
    let x = 239. + outbound * (1. - back);
    let turn = smooth((t - 0.46) / 0.12);
    let home = smooth((t - 0.89) / 0.11);
    let heading = std::f32::consts::PI * (turn + home) + 0.54;
    let launch = smooth((t - 0.15) / 0.10) * (1. - home);
    let village = smooth((t - 0.28) / 0.14) * (1. - smooth((t - 0.62) / 0.15));
    let z = 7.4 - 13.9 * launch + 18. * turn * (1. - home) + 117. * village;
    let quay_height = 2.4 + launch * (7.4 + 9. * (t * std::f32::consts::PI).sin());
    let eye = Vec3::new(
        x,
        quay_height + village * (9.5 + coast::tour_ground(x, z).max(0.)),
        z,
    );
    let target = eye
        + Vec3::new(
            heading.cos() * 42.,
            -4.4 - launch * 2.5 - village * 10.,
            heading.sin() * 42.,
        );
    let arm = eye - target;
    Camera {
        target,
        distance: arm.length(),
        pitch: (arm.y / arm.length()).asin(),
        yaw: arm.x.atan2(arm.z),
        near_floor: 0.12,
    }
}
fn model(center: Vec3, size: Vec3) -> Mat4 {
    Mat4::from_scale_rotation_translation(size, Quat::IDENTITY, center)
}
fn material(w: &mut World, name: &str, color: [f32; 3], metal: f32, rough: f32) -> Id {
    w.spawn(Entity {
        name: name.into(),
        material: Some(Material {
            base_color: [color[0], color[1], color[2], 1.],
            metallic: metal,
            roughness: rough,
            ..Default::default()
        }),
        ..Default::default()
    })
}
fn mesh(w: &mut World, name: &str, source: Mesh) -> Id {
    w.spawn(Entity {
        name: name.into(),
        mesh: Some(Arc::new(source)),
        ..Default::default()
    })
}
fn surface_texture(w: &mut World, id: Id, name: &str, pixels: impl Fn(f32, f32) -> [u8; 3]) {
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
        texture: Some(Arc::new(crate::scene::Texture {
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

fn stone(u: f32, v: f32) -> [u8; 3] {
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

fn sea_height(x: f32, z: f32) -> f32 {
    let a = std::f32::consts::TAU / 32.;
    0.13 * (a * (x + 3. * z)).sin()
        + 0.04 * (a * (4. * x - 5. * z)).sin()
        + 0.022 * (a * (11. * x + 2. * z)).cos()
}

fn water_tile(n: u32) -> Mesh {
    let mut m = Mesh {
        positions: vec![],
        indices: vec![],
        normals: vec![],
        uv: vec![],
        joints: vec![],
        weights: vec![],
    };
    for j in 0..=n {
        for i in 0..=n {
            let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
            let (x, z) = ((u - 0.5) * 32., (v - 0.5) * 32.);
            m.positions.push([x, sea_height(x, z), z]);
            m.normals.push(
                Vec3::new(
                    sea_height(x - 0.01, z) - sea_height(x + 0.01, z),
                    0.02,
                    sea_height(x, z - 0.01) - sea_height(x, z + 0.01),
                )
                .normalize()
                .into(),
            );
            m.uv.push([u, v]);
            if i < n && j < n {
                let a = j * (n + 1) + i;
                m.indices
                    .extend([a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2]);
            }
        }
    }
    m
}

/// Revolved profile with flat caps, centered at the origin and one metre high and wide.
fn taper(top_radius: f32) -> Mesh {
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
    let mut geom = primitives::cube();
    geom.positions.clear();
    geom.normals.clear();
    geom.indices.clear();
    geom.uv.clear();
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
fn ridge_asset(dir: &Path) -> Result<archive::CookedAsset> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join("basalt-v2.clod");
    if !path.try_exists()? {
        archive::cook_and_save(&path, rocky_tile(64), None, false)?;
    }
    archive::load(&path)
}

// Prototype indices match the regional bindings below. The coarse pass receives independent material parts.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Form {
    Deck,
    Sea,
    Ridge,
    RedSteel,
    Ivory,
    WhiteTower,
    RedTower,
    IronRing,
    Glass,
    Roof,
    Iron,
    PineWood,
    PineLeaves,
    BanyanWood,
    BanyanLeaves,
    Arch,
    Shrine,
    FisherHouse,
    NetLoft,
    Jetty,
    Sloop,
    Crane,
    Market,
    Shore,
    BellTower,
    QuaysideGoods,
    Courtyard,
    Scrub,
}
pub(super) fn terrain_tag(tag: Id) -> bool {
    [Form::Deck, Form::Sea, Form::Ridge, Form::Shore]
        .into_iter()
        .any(|form| tag == form as Id + 1)
}
struct CoastCell<'a> {
    cell: [i64; 2],
    next: u64,
    rows: &'a mut Vec<Placement>,
    proxy: Vec<(Id, Mat4, Option<u64>)>,
}
impl CoastCell<'_> {
    fn put(&mut self, form: Form, xf: Mat4) {
        self.rows
            .push(Placement::in_cell(self.next, form as u32, self.cell, xf));
        self.next += 1;
    }
    fn landmark(&mut self, form: Form, xf: Mat4) {
        let key = self.next;
        self.put(form, xf);
        self.proxy.push((form as Id + 1, xf, Some(key)));
    }
    fn tree(&mut self, pine: bool, base: Vec3, scale: f32, angle: f32) {
        let (bark, leaves) = if pine {
            (Form::PineWood, Form::PineLeaves)
        } else {
            (Form::BanyanWood, Form::BanyanLeaves)
        };
        let xf = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_rotation_y(angle),
            base,
        );
        // Both cell representations use the same cooked DAG and wind bind frame. Resident root
        // clusters draw immediately and the GPU refines either representation under its page budget.
        self.landmark(bark, xf);
        self.landmark(leaves, xf);
    }
    fn lighthouse(&mut self) {
        let center = Vec3::new(14., 0., 23.);
        let parts = [
            (Form::IronRing, -0.4, 9.6, 2.4),
            (Form::WhiteTower, 2.35, 5.5, 3.3),
            (Form::RedTower, 5.65, 4.68, 3.3),
            (Form::WhiteTower, 8.95, 3.98, 3.3),
            (Form::RedTower, 12.25, 3.38, 3.3),
            (Form::IronRing, 14.1, 4.45, 0.4),
            (Form::Glass, 15.22, 2.5, 1.85),
            (Form::IronRing, 16.21, 3.8, 0.23),
            (Form::Roof, 16.94, 4.15, 1.3),
        ];
        for (form, y, d, h) in parts {
            self.landmark(form, model(center + Vec3::Y * y, Vec3::new(d, h, d)));
        }
        for r in 0..8 {
            let a = r as f32 * std::f32::consts::TAU / 8.;
            self.put(
                Form::Iron,
                model(
                    center + Vec3::new(1.3 * a.cos(), 15.2, 1.3 * a.sin()),
                    Vec3::new(0.12, 1.9, 0.12),
                ),
            );
        }
        self.put(
            Form::Ivory,
            model(Vec3::new(14., 0.1, 10.0), Vec3::new(2.1, 0.45, 20.0)),
        );
    }
    fn populate(&mut self, x: u32, z: i64) {
        match z.abs() {
            0 => {
                self.landmark(
                    Form::Deck,
                    model(Vec3::new(16., -0.7, 16.), Vec3::new(32., 1.4, 32.)),
                );
                for side in [0.45, 31.55] {
                    self.landmark(
                        Form::Ivory,
                        model(Vec3::new(16., 0.10, side), Vec3::new(32., 0.20, 0.45)),
                    );
                    for along in [4., 20.] {
                        self.put(
                            Form::IronRing,
                            model(Vec3::new(along, 0.52, side), Vec3::new(0.52, 1.04, 0.52)),
                        );
                        self.put(
                            Form::RedSteel,
                            model(Vec3::new(along, 0.78, side), Vec3::new(0.52, 0.14, 0.52)),
                        );
                        self.put(
                            Form::Ivory,
                            model(Vec3::new(along, 1.08, side), Vec3::new(0.55, 0.09, 0.55)),
                        );
                    }
                }
                if x % 12 == 8 {
                    let xf = Mat4::from_scale_rotation_translation(
                        Vec3::splat(0.95),
                        Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                        Vec3::new(22., 0., 25.5),
                    );
                    self.landmark(Form::Arch, xf);
                } else if x % 5 == 2 {
                    self.landmark(
                        Form::Shrine,
                        model(Vec3::new(8., 0., 27.5), Vec3::splat(0.92)),
                    );
                }
                if x % 4 == 3 || x % 6 == 2 {
                    self.tree(
                        !x.is_multiple_of(3),
                        Vec3::new(22., 0., 28.8),
                        0.84 + 0.08 * (x % 4) as f32,
                        0.75 * x as f32,
                    );
                }
                if x % 7 != 4 && x % 12 != 8 {
                    let center = Vec3::new(6. + 9. * (x % 2) as f32, 0., 26.5);
                    self.landmark(Form::Market, Mat4::from_translation(center));
                }
                if x % 3 != 1 {
                    self.landmark(
                        Form::QuaysideGoods,
                        Mat4::from_translation(Vec3::new(22., 0., 1.5)),
                    );
                }
            }
            1 => {
                self.landmark(
                    Form::Sea,
                    Mat4::from_translation(Vec3::new(16., -1.47, 16.)),
                );
                if z == 1 && x % 12 == 9 {
                    self.lighthouse();
                }
                coast::harbor(self, x, z);
            }
            _ => {
                coast::inland(self, x, z);
            }
        }
    }
}
fn restore(w: &mut World) -> Result<()> {
    residents::register_proxy_motion(w);
    for id in w.entities.component_owners(ARCHIVE).to_vec() {
        let path = w.entities[&id].components[ARCHIVE]
            .as_str()
            .context("invalid Windward asset archive")?;
        ensure!(
            COAST_ARCHIVES.contains(&path),
            "unknown Windward asset archive {path}"
        );
        let asset = heritage::load_or_cook(path)?;
        let row = w.entities.get_mut(&id).unwrap();
        row.mesh = Some(asset.mesh);
        row.meshlets = Some(asset.meshlets);
        row.hierarchy = Some(asset.hierarchy);
        row.plant = asset.plant;
    }
    let Some((id, _)) = w.first_raw_component(RIDGE) else {
        anyhow::bail!("causeway has no basalt asset")
    };
    let asset = ridge_asset(&crate::assets::cache_dir().join("windward-reach"))?;
    let e = w.entities.get_mut(&id).unwrap();
    e.mesh = Some(asset.mesh);
    e.hierarchy = Some(asset.hierarchy);
    e.meshlets = Some(asset.meshlets);
    Ok(())
}
const COAST_ARCHIVES: [&str; 6] = [
    heritage::IMPERIAL_PINE_WOOD_CLOD,
    heritage::IMPERIAL_PINE_CANOPY_CLOD,
    heritage::SACRED_BANYAN_WOOD_CLOD,
    heritage::SACRED_BANYAN_CANOPY_CLOD,
    heritage::CORINTHIAN_ARCH_CLOD,
    heritage::SANCTUARY_SHRINE_CLOD,
];
pub fn scene() -> Result<World> {
    let cfg: Settings = crate::config::module(
        "windward-reach.json",
        include_str!("../../config/windward-reach.json"),
    )?;
    cfg.validate()?;
    build(cfg, &crate::assets::cache_dir().join("windward-reach"))
}
fn build(cfg: Settings, dir: &Path) -> Result<World> {
    let mut w = World::default();
    w.region_origin = cfg.origin;
    w.spawn(Entity {
        name: "Windward Reach".into(),
        components: [(SETTING.into(), serde_json::to_value(cfg)?)].into(),
        ..Default::default()
    });
    let mut block = primitives::cube();
    block.uv = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]].repeat(6);
    let cube = mesh(&mut w, "Causeway masonry", block);
    let water_mesh = mesh(&mut w, "Wind ruffles, 32 m wave tile", water_tile(28));
    let tower = mesh(&mut w, "Tapered lighthouse masonry", taper(0.425));
    let rim = mesh(&mut w, "Lighthouse gallery", taper(0.5));
    let roof = mesh(&mut w, "Conical lantern roof", taper(0.065));
    let high = ridge_asset(dir)?.spawn_into(&mut w, "Stratified basalt headland");
    w.entities
        .get_mut(&high)
        .unwrap()
        .components
        .insert(RIDGE.into(), true.into());
    let road = material(
        &mut w,
        "Weathered granite pavers",
        [0.75, 0.76, 0.69],
        0.,
        0.82,
    );
    surface_texture(&mut w, road, "Salt-worn staggered granite sets", stone);
    let sea = material(&mut w, "Tidal inlet", [0.045, 0.37, 0.48], 0.15, 0.22);
    surface_texture(&mut w, sea, "Tidal wavelets", |u, v| {
        let a = std::f32::consts::TAU;
        let swell = (a * (11. * u + 29. * v) + 2. * (a * (4. * v - u)).sin()).sin();
        let glint = swell.max(0.).powf(10.) * (a * (3. * u - v)).cos().max(0.);
        [
            118. + swell * 9. + glint * 92.,
            179. + swell * 10. + glint * 58.,
            183. + swell * 11. + glint * 64.,
        ]
        .map(|v| v as u8)
    });
    let basalt = material(&mut w, "Weathered basalt", [0.21, 0.28, 0.26], 0., 0.82);
    let copper = material(
        &mut w,
        "Oxide-red navigation steel",
        [0.78, 0.18, 0.055],
        0.36,
        0.45,
    );
    let enamel = material(&mut w, "Ivory limewash", [0.92, 0.82, 0.59], 0.04, 0.59);
    let dark = material(&mut w, "Cast-iron gallery", [0.09, 0.13, 0.16], 0.44, 0.46);
    let amber = material(&mut w, "Amber lantern glass", [1., 0.64, 0.18], 0.18, 0.22);
    let wood = material(&mut w, "Maritime pine bark", [0.26, 0.19, 0.12], 0., 0.88);
    let needle = material(
        &mut w,
        "Blue-green pine needles",
        [0.09, 0.26, 0.175],
        0.,
        0.83,
    );
    let leaf = material(
        &mut w,
        "Saltwind banyan foliage",
        [0.23, 0.37, 0.13],
        0.,
        0.85,
    );
    let palette = heritage::spawn_surface_palette(&mut w);
    let carved = w.spawn(Entity {
        name: "Carved coastal stone and oxidized bronze".into(),
        material: Some(Material {
            pbr_map: Some(crate::scene::PbrMap::SurfacePalette(palette)),
            base_color: [1.; 4],
            ..Default::default()
        }),
        ..Default::default()
    });
    let mut bindings = vec![
        (cube, road),
        (water_mesh, sea),
        (high, basalt),
        (cube, copper),
        (cube, enamel),
        (tower, enamel),
        (tower, copper),
        (rim, dark),
        (rim, amber),
        (roof, copper),
        (cube, dark),
    ];
    for (&path, mat) in COAST_ARCHIVES
        .iter()
        .zip([wood, needle, wood, leaf, carved, carved])
    {
        let asset = heritage::load_or_cook(path)?;
        let id = asset.spawn_into(&mut w, path);
        w.entities
            .get_mut(&id)
            .unwrap()
            .components
            .insert(ARCHIVE.into(), path.into());
        bindings.push((id, mat));
    }
    let earth = material(
        &mut w,
        "Salt meadow and weathered sandstone",
        [0.78, 0.83, 0.76],
        0.,
        0.92,
    );
    surface_texture(
        &mut w,
        earth,
        "Coastal heath, limestone and salt grass",
        coast::heath,
    );
    let harbor_assets = coast::assets(&mut w, earth);
    bindings.extend(harbor_assets.iter().copied());
    coast::horizon(&mut w, cfg, cube, road, sea, earth, &bindings)?;
    w.spawn(Entity {
        name: "Coastal wind and sea haze".into(),
        components: [(
            clusters::plant::PLANT_SETTING.into(),
            serde_json::to_value(clusters::plant::PlantSettings {
                pixels: 1.35,
                wind: 0.9,
                haze: Some(cfg.haze),
                preset: clusters::plant::AtmospherePreset::River,
                ..Default::default()
            })?,
        )]
        .into(),
        ..Default::default()
    });
    clusters::set_region_bindings(
        &mut w,
        &bindings
            .iter()
            .enumerate()
            .map(|(i, &(mesh, material))| RegionClusterBinding {
                tag: i as u64 + 1,
                mesh,
                material,
            })
            .collect::<Vec<_>>(),
    )?;
    let ground = Entity {
        name: "Streamed limestone deck".into(),
        components: [
            (
                crate::physics::COLLIDER.into(),
                serde_json::to_value(BoxCollider::default())?,
            ),
            (
                crate::scene::MOTION_POLICY.into(),
                serde_json::to_value(MotionPolicy::FIXED_COLLIDER)?,
            ),
        ]
        .into(),
        ..Default::default()
    };
    let jetty = Entity {
        name: "Streamed harbor jetty".into(),
        components: [
            (
                crate::physics::COLLIDER.into(),
                serde_json::to_value(BoxCollider {
                    center: Vec3::new(0., 0., -0.355),
                    half_extents: Vec3::new(2.2, 0.125, 6.645),
                    ..Default::default()
                })?,
            ),
            (
                crate::scene::MOTION_POLICY.into(),
                serde_json::to_value(MotionPolicy::FIXED_COLLIDER)?,
            ),
        ]
        .into(),
        ..Default::default()
    };
    let residents = residents::build(&mut w)?;
    let mut prototypes = bindings
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let entity = if i == Form::Deck as usize {
                ground.clone()
            } else if i == Form::Jetty as usize {
                jetty.clone()
            } else {
                Entity::default()
            };
            Prototype {
                mesh: i as u64 + 1,
                interactive: i == Form::Deck as usize || i == Form::Jetty as usize,
                entity,
            }
        })
        .collect::<Vec<_>>();
    let recipe = serde_json::to_vec(&(cfg, &prototypes, &residents))?;
    let directory = dir.join(crate::assets::key_name(&crate::assets::content_key(
        "windward-cells",
        12,
        &recipe,
    )));
    let mut index = WorldIndex::open_or_cook_with_interest(
        &directory,
        cfg.visual_radius,
        cfg.prefetch_margin,
        |dir| {
            let mut rows = vec![];
            let mut coarse = vec![];
            for x in 0..cfg.length_cells {
                for z in -cfg.half_width_cells..=cfg.half_width_cells {
                    let cell = [cfg.origin[0] + i64::from(x), cfg.origin[1] + z];
                    let mut tile = CoastCell {
                        cell,
                        next: (u64::from(x) * 65 + (z + 32) as u64) * 128,
                        rows: &mut rows,
                        proxy: vec![],
                    };
                    tile.populate(x, z);
                    coarse.push((cell, tile.proxy));
                }
            }
            residents::append(
                &mut prototypes,
                &mut rows,
                &mut coarse,
                cfg.origin,
                cfg.length_cells,
                &residents,
            )?;
            let mut index =
                WorldIndex::cook_with_sector_size(dir, prototypes, rows, cfg.sector_cells)?;
            index.startup_refinement_frames = cfg.startup_refinement_frames;
            for (cell, parts) in coarse {
                index.set_cell_proxies_identified(cell, parts);
            }
            Ok(index)
        },
    )?;
    index.startup_refinement_frames = cfg.startup_refinement_frames;
    w.regions = Some(Arc::new(index));
    let at = Vec3::new(24., 0.05, 14.);
    let actor = w.spawn(Entity {
        name: "Causeway surveyor".into(),
        local: Mat4::from_translation(at),
        ..Default::default()
    });
    w.set_character_body(actor, CharacterBody::new(at))?;
    w.set_motion_policy(actor, MotionPolicy::DYNAMIC)?;
    w.enable_character_control(actor, cfg.walk_speed_m_s)?;
    w.select_control_target(Some(actor));
    for (name, mat, center, size) in [
        (
            "Surveyor jacket",
            copper,
            Vec3::new(0., 0.90, 0.),
            Vec3::new(0.58, 1.22, 0.45),
        ),
        (
            "Surveyor helmet",
            enamel,
            Vec3::new(0., 1.65, 0.),
            Vec3::new(0.50, 0.36, 0.50),
        ),
    ] {
        w.spawn(Entity {
            name: name.into(),
            parent: Some(actor),
            local: model(center, size),
            instance: Some(Instance::new(cube, Some(mat))),
            ..Default::default()
        });
    }
    let hub = w.spawn(Entity {
        name: "Tide signal hub".into(),
        local: Mat4::from_translation(Vec3::new(302., 18.2, 55.)),
        ..Default::default()
    });
    for angle in [0., std::f32::consts::FRAC_PI_2] {
        w.spawn(Entity {
            name: "Tide signal vane".into(),
            parent: Some(hub),
            local: Mat4::from_rotation_x(angle) * Mat4::from_scale(Vec3::new(0.3, 4.6, 0.38)),
            instance: Some(Instance::new(cube, Some(enamel))),
            ..Default::default()
        });
    }
    let times = (0..=4)
        .map(|i| cfg.signal_period_seconds * i as f32 / 4.)
        .collect();
    let clip = w.spawn(Entity {
        name: "Tide signal revolution".into(),
        animation: Some(Arc::new(vec![Track {
            target: hub,
            times,
            values: TrackValues::Rotation(
                (0..=4)
                    .map(|i| {
                        Quat::from_rotation_x(i as f32 * std::f32::consts::FRAC_PI_2).to_array()
                    })
                    .collect(),
            ),
            interpolation: Interpolation::Linear,
        }])),
        ..Default::default()
    });
    crate::animation::playback::attach(&mut w, &[clip])?;
    w.spawn(Entity {
        name: "Late afternoon sun".into(),
        local: Light::aiming(Vec3::new(-0.28, -0.72, 0.66))?,
        light: Some(Light::directional([1., 0.91, 0.78], 2.45)),
        ..Default::default()
    });
    clusters::prepare_selected(&mut w, |id, _| {
        [cube, water_mesh, tower, rim, roof].contains(&id)
            || harbor_assets.iter().any(|&(mesh, _)| mesh == id)
    })?;
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        experiments::assembly::SceneConfiguration,
        movement::{AnalogMove, character::control::CONTROL},
        scene::regions::Residency,
    };

    #[test]
    fn queued_cell_and_resident_cell_use_the_same_tree_parts_and_wind_frames() {
        let mut rows = Vec::new();
        let cell = [94, -7];
        let mut tile = CoastCell {
            cell,
            next: 100,
            rows: &mut rows,
            proxy: Vec::new(),
        };
        tile.tree(true, Vec3::new(12., 4., 10.), 1.3, 0.8);
        tile.tree(false, Vec3::new(22., 1.5, 24.), 0.85, 2.);
        let parts = tile.proxy;
        let expected = [
            Form::PineWood,
            Form::PineLeaves,
            Form::BanyanWood,
            Form::BanyanLeaves,
        ];
        assert_eq!(rows.len(), expected.len());
        assert_eq!(parts.len(), expected.len());
        for (i, (row, (tag, xf, key))) in rows.iter().zip(parts).enumerate() {
            let form = expected[i] as u32;
            assert_eq!(tag, u64::from(form) + 1);
            let restored = Placement::in_cell(100 + i as u64, form, cell, xf);
            assert_eq!(key, Some(100 + i as u64));
            assert_eq!(bytemuck::bytes_of(row), bytemuck::bytes_of(&restored));
        }
    }

    #[test]
    fn tour_tracks_the_crossing_then_returns_to_its_first_view() {
        let first = camera(0.);
        let crossing = camera(4. / 36.);
        let last = camera(1.);
        assert!(crossing.eye().distance(Vec3::new(256., 1., 14.)) < 15.);
        assert!(first.eye().abs_diff_eq(last.eye(), 0.001));
        assert!(first.target.abs_diff_eq(last.target, 0.001));
        assert!(camera(0.52).eye().x - first.eye().x >= 2047.);
        // On the final approach the camera used to clip the near pillar at (278, 23).
        for sample in 0..=1440 {
            let eye = camera(sample as f32 / 1440.).eye();
            if (eye.x - 278.).abs() < 3. {
                assert!(eye.z < 18.);
            }
        }
    }

    #[test]
    fn surveyor_walks_across_two_streamed_deck_seams_and_signal_animates() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cfg: Settings = serde_json::from_str(include_str!("../../config/windward-reach.json"))?;
        let mut world = build(cfg, dir.path())?;
        coast::check_tour_clearance(&world)?;
        world.validate()?;
        let actor = world.entities.component_owners(CONTROL)[0];
        let hub = world
            .entities
            .iter()
            .find(|(_, e)| e.name == "Tide signal hub")
            .unwrap()
            .0
            .to_owned();
        let initial_signal = world.entities[&hub].local;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut systems = SceneConfiguration::prepare(&world, &pool, Default::default())?;
        let mut residency = Residency::open(&world)?.unwrap();
        systems.movement.apply_analog(
            &mut world,
            actor,
            AnalogMove {
                side: 1.,
                forward: 0.,
            },
        )?;
        let mut world = Arc::new(world);
        let mut supports = std::collections::BTreeSet::new();
        let start = std::time::Instant::now();
        for _ in 0..3600 {
            let p = world.entities[&actor].local.w_axis.truncate();
            residency.advance_actors(Arc::make_mut(&mut world), &[p], &[(actor, p)], 1. / 60.)?;
            systems.schedule.tick(&mut world, 1. / 60., &pool)?;
            let next = world.entities[&actor].local.w_axis.truncate();
            ensure!(
                next.y > -0.05 && next.y < 0.2,
                "actor lost the deck at {next:?}"
            );
            if let Some(id) = world.resolved_motion(actor)?.and_then(|r| r.support) {
                supports.insert(id);
            }
            if next.x >= 68. {
                break;
            }
            ensure!(
                start.elapsed().as_secs() < 20,
                "timed out awaiting physical terrain at {p:?}"
            );
            std::thread::yield_now();
        }
        assert!(world.entities[&actor].local.w_axis.x >= 68.);
        assert!(
            supports.len() >= 3,
            "expected three different streamed supports, got {supports:?}"
        );
        assert_ne!(world.entities[&hub].local, initial_signal);
        assert!(residency.page_errors().next().is_none());
        Ok(())
    }
}
