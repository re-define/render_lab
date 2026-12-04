//! Mistwood Creek. Placement, collision and canopy HLOD are authored in the same sector space.
mod crowns;
mod districts;
mod flora;
mod terrain;
use super::{
    assembly::{Primary, Registration},
    motion::silver::contact,
};
use crate::{
    assets,
    render::{
        Camera, CameraRoute,
        clusters::{
            self,
            plant::{DistanceHaze, PLANT_SETTING, PlantSettings},
        },
        lighting::shadows::{REGIONAL_VSM, RegionalVsmSettings},
        post,
    },
    scene::{Entity, Light, World, regions::WorldIndex},
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

const KEY: &str = "lab.mistwood";
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    districts_per_side: i32,
    #[serde(
        default = "default_sector_size",
        skip_serializing_if = "default_sectors"
    )]
    visual_sector_size_m: i32,
    seed: u32,
    canopy_strata: u32,
    understory_per_cell: u32,
    patrols: usize,
    visual_radius_m: f32,
    prefetch_m: f32,
    #[serde(default, skip_serializing_if = "zero_width")]
    handoff_m: f32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    native_canopy_only: bool,
    horizon_m: f32,
    tour_seconds: f32,
    foliage_error_px: f32,
    #[serde(default, skip_serializing_if = "zero_width")]
    leaf_transmission: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scan_tree_model: Option<PathBuf>,
    wind: f32,
}
fn default_sector_size() -> i32 {
    terrain::DISTRICT
}
fn default_sectors(size: &i32) -> bool {
    *size == terrain::DISTRICT
}
fn zero_width(width: &f32) -> bool {
    *width == 0.
}
impl Settings {
    fn validate(&self) -> Result<()> {
        let (max_visual_radius, min_horizon) = if self.native_canopy_only {
            (2048., self.visual_radius_m)
        } else {
            (384., self.visual_radius_m + self.prefetch_m)
        };
        ensure!(
            (6..=16).contains(&self.districts_per_side)
                && self.districts_per_side % 2 == 0
                && [terrain::DISTRICT, 2 * terrain::DISTRICT].contains(&self.visual_sector_size_m)
                && (1..=4).contains(&self.canopy_strata)
                && self.understory_per_cell <= 32
                && self.patrols <= 32
                && (32.0..=max_visual_radius).contains(&self.visual_radius_m)
                && (0.0..=192.).contains(&self.prefetch_m)
                && self.visual_radius_m + self.prefetch_m <= 2048.
                && (min_horizon..=2048.).contains(&self.horizon_m)
                && (0.0..=self.visual_radius_m).contains(&self.handoff_m)
                && (2.0..=180.).contains(&self.tour_seconds)
                && (0.1..=16.).contains(&self.foliage_error_px)
                && (0.0..=1.).contains(&self.leaf_transmission)
                && (0.0..=2.).contains(&self.wind),
            "invalid Mistwood world or streaming settings"
        );
        Ok(())
    }
}
pub(super) const MODULE: Registration = Registration {
    key: KEY,
    root_writers: &[],
    primary: Primary::Visibility,
    restore: None,
    install: |w, a| {
        let cfg: Settings = serde_json::from_value(
            w.first_raw_component(KEY)
                .context("missing Mistwood settings")?
                .1
                .clone(),
        )?;
        cfg.validate()?;
        a.camera = Some(camera(0.));
        a.camera_route = Some(CameraRoute {
            seconds: cfg.tour_seconds,
            sample: camera,
        });
        Ok(())
    },
};
fn patrol(i: usize) -> Mat4 {
    let z = -544. + (i % 8) as f32 * 134. + (i / 8) as f32 * 16.;
    let x = terrain::trail(z);
    let yaw = ((terrain::trail(z + 1.) - terrain::trail(z - 1.)) * 0.5).atan();
    Mat4::from_rotation_translation(
        Quat::from_rotation_y(yaw),
        Vec3::new(x, terrain::height(x, z) + 0.04, z),
    )
}
pub fn scene() -> Result<World> {
    scene_with_population(None)
}
fn settings() -> Result<Settings> {
    crate::config::module("mistwood.json", include_str!("../../config/mistwood.json"))
}

/// Reproduce a regional HLOD handoff at a specified near radius for side-by-side comparisons.
pub fn scene_with_regional_crowns(visual_radius_m: f32) -> Result<World> {
    let cfg = Settings {
        native_canopy_only: false,
        visual_radius_m,
        ..settings()?
    };
    build(cfg, &assets::cache_dir().join("mistwood"))
}
pub fn scene_with_population(npcs: Option<usize>) -> Result<World> {
    let mut cfg = settings()?;
    if let Some(n) = npcs {
        cfg.patrols = n;
    }
    build(cfg, &assets::cache_dir().join("mistwood"))
}
fn build(cfg: Settings, cache: &Path) -> Result<World> {
    cfg.validate()?;
    let mut w = if cfg.patrols == 0 {
        World::default()
    } else {
        contact::patrol_world(cfg.patrols, patrol)?
    };
    if cfg.patrols > 0 {
        super::cartoon::disable_image_outline(&mut w)?;
    }
    let palette = flora::load(
        &mut w,
        !cfg.native_canopy_only,
        cfg.leaf_transmission,
        cfg.scan_tree_model.as_deref(),
    )?;
    super::effects::river::install(&mut w);
    clusters::set_region_bindings(&mut w, &palette.bindings)?;
    let mut layout = Settings {
        handoff_m: 0.,
        leaf_transmission: 0.,
        ..cfg.clone()
    };
    if cfg.native_canopy_only {
        // The native district payload is shared by all interest radii.
        layout.visual_radius_m = 0.;
        layout.prefetch_m = 0.;
        layout.scan_tree_model = None;
    }
    let mut recipe = serde_json::to_vec(&(
        layout,
        &palette.bindings,
        palette.soil,
        palette.water,
        palette.horizon,
    ))?;
    if !cfg.native_canopy_only && cfg.scan_tree_model.is_some() {
        // Regional crown shapes depend on the source vertices. The archive URI contains their digest.
        let canopy = palette.bindings[flora::SCAN_BRANCH + 1].mesh;
        serde_json::to_writer(
            &mut recipe,
            &w.entities[&canopy].components[clusters::archive::ARCHIVE],
        )?;
    }
    let dir = cache.join(assets::key_name(&assets::content_key(
        "mistwood-districts",
        4,
        &recipe,
    )));
    let mut index = WorldIndex::open_or_cook_with_interest(
        &dir,
        cfg.visual_radius_m,
        cfg.prefetch_m,
        |path| districts::cook(&w, &cfg, &palette, path),
    )?;
    if cfg.patrols > 0 {
        index
            .contact_clocks
            .push(contact::character_clock().name.into());
    }
    w.regions = Some(Arc::new(index));
    w.spawn(Entity {
        name: "Mistwood afternoon sun".into(),
        local: Light::aiming(Vec3::new(-0.42, -0.68, 0.49))?,
        light: Some(Light::directional([1., 0.91, 0.76], 2.15)),
        components: [
            (KEY.into(), serde_json::to_value(&cfg)?),
            (
                crate::scene::regions::HLOD_HANDOFF.into(),
                if cfg.native_canopy_only {
                    0.
                } else {
                    cfg.handoff_m
                }
                .into(),
            ),
            (post::POST_MODE.into(), "taa".into()),
            (
                PLANT_SETTING.into(),
                serde_json::to_value(PlantSettings {
                    wind: cfg.wind,
                    pixels: cfg.foliage_error_px,
                    haze: Some(DistanceHaze {
                        start_m: 75.,
                        end_m: cfg.horizon_m * 0.88,
                        max_opacity: 0.76,
                    }),
                    ..Default::default()
                })?,
            ),
            (
                REGIONAL_VSM.into(),
                serde_json::to_value(RegionalVsmSettings {
                    finest_page_metres: 7.,
                    silhouette_triangles: 144,
                })?,
            ),
            (
                "lab.ibl".into(),
                serde_json::json!({"exposure":-0.65,"yaw":0.8,"sky":false,"view":"combined"}),
            ),
        ]
        .into(),
        ..Default::default()
    });
    w.validate()?;
    Ok(w)
}
pub fn camera(t: f32) -> Camera {
    let t = t.clamp(0., 1.);
    let z = -575. + 1190. * t;
    let flight = (std::f32::consts::PI * t).sin().powi(4);
    let position = |z: f32, lead: f32| {
        let bank_visit = (-((t - 0.23) / 0.11).powi(2)).exp();
        let x = (terrain::trail(z) - bank_visit * 21.) * (1. - flight * flight)
            + (terrain::river(z) - 92.) * flight * flight;
        Vec3::new(x, terrain::height(x, z) + 2.25 + flight * (58. - lead), z)
    };
    let eye = position(z, 0.);
    let target = position(z + 16. + 45. * flight, 17.);
    let arm = eye - target;
    Camera {
        target,
        distance: arm.length(),
        yaw: arm.x.atan2(arm.z),
        pitch: (arm.y / arm.length()).asin(),
        near_floor: 0.,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_negative_and_positive_districts_share_geometry_and_contact_heights() {
        let (west, west_field) = terrain::ground(-terrain::DISTRICT, 0);
        let (east, east_field) = terrain::ground(0, 0);
        let n = west_field.size[0] as usize;
        for row in 0..n {
            let a = (row + 1) * n - 1;
            let b = row * n;
            assert_eq!(west.positions[a][1], east.positions[b][1]);
            assert_eq!(west.normals[a], east.normals[b]);
            assert_eq!(west_field.heights[a], east_field.heights[b]);
        }
        for (fx, fz) in [(0.22, 0.76), (0.85, 0.18)] {
            let a = west.positions[0][1];
            let b = west.positions[1][1];
            let c = west.positions[n][1];
            let d = west.positions[n + 1][1];
            let interpolated = if fx >= fz {
                a * (1. - fx) + b * (fx - fz) + d * fz
            } else {
                a * (1. - fz) + c * (fz - fx) + d * fx
            };
            assert!((interpolated - terrain::height(-256. + 4. * fx, 4. * fz)).abs() < 0.001);
        }
    }
    #[test]
    fn static_water_leaves_the_animated_channel_clear() {
        use super::super::effects::river;
        for z in (-768..256).step_by(256) {
            for x in [-256, 0] {
                if let Some(mesh) = terrain::water(x, z) {
                    for face in mesh.indices.chunks_exact(3) {
                        let center = face
                            .iter()
                            .map(|&i| mesh.positions[i as usize][2] + z as f32)
                            .sum::<f32>()
                            / 3.;
                        assert!(!(river::START..river::END).contains(&center));
                    }
                }
            }
        }
        let local = terrain::water(-256, -768).unwrap();
        assert!(!local.indices.is_empty());
        assert!(camera(0.).eye().distance(camera(1.).eye()) > 1100.);
        assert!(camera(0.5).eye().is_finite());
    }
    #[test]
    fn forest_cook_has_independent_visual_sectors_and_real_placements() -> Result<()> {
        use crate::scene::regions::{REGIONAL_HLOD, VisualPart};
        let mut cfg: Settings = serde_json::from_str(include_str!("../../config/mistwood.json"))?;
        let mut population = None;
        for (native, size) in [(false, 256), (false, 512), (true, 256), (true, 512)] {
            let mut w = World::default();
            let dir = tempfile::tempdir()?;
            cfg.native_canopy_only = native;
            cfg.visual_sector_size_m = size;
            cfg.visual_radius_m = if native { cfg.horizon_m } else { 112. };
            cfg.validate()?;
            let assets = flora::load(
                &mut w,
                !native,
                cfg.leaf_transmission,
                cfg.scan_tree_model.as_deref(),
            )?;
            let index = districts::cook(
                &w,
                &Settings {
                    districts_per_side: 2,
                    ..cfg.clone()
                },
                &assets,
                dir.path(),
            )?;
            assert_eq!(index.visual_sector_count(), (512 / size).pow(2) as usize);
            assert!(index.placements() > 4_000);
            if let Some(n) = population.replace(index.placements()) {
                assert_eq!(n, index.placements());
            }
            assert!(assets.bindings.iter().any(|b| {
                w.entities[&b.mesh]
                    .plant
                    .as_ref()
                    .is_some_and(|p| p.voxel_cell_size.is_some())
            }));
            let saved = serde_json::to_value(&index)?;
            let scenery = &saved["scenery"];
            let mut ground_origins = std::collections::BTreeSet::new();
            for (sector, key) in scenery["sectors"]
                .as_array()
                .unwrap()
                .iter()
                .zip(scenery["manifests"].as_array().unwrap())
            {
                let origin: [i64; 2] = serde_json::from_value(sector["cell"].clone())?;
                let bytes = std::fs::read(dir.path().join(key.as_str().unwrap()))?;
                let parts: Vec<VisualPart> = serde_json::from_slice(&bytes)?;
                for part in &parts {
                    if part.name == "Forest floor" {
                        let p = crate::scene::regions::cell_offset(origin, [0; 2])
                            + part.local.w_axis.truncate();
                        ground_origins.insert((p.x as i32, p.z as i32));
                    }
                }
                assert_eq!(
                    parts
                        .iter()
                        .any(|p| p.components.contains_key(REGIONAL_HLOD)),
                    !native
                );
            }
            assert_eq!(
                ground_origins,
                [(-256, -256), (-256, 0), (0, -256), (0, 0)].into()
            );
        }
        Ok(())
    }
}
