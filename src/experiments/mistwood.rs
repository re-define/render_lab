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
use std::{path::Path, sync::Arc};

const KEY: &str = "lab.mistwood";
#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    districts_per_side: i32,
    seed: u32,
    canopy_strata: u32,
    understory_per_cell: u32,
    patrols: usize,
    visual_radius_m: f32,
    prefetch_m: f32,
    #[serde(default, skip_serializing_if = "zero_width")]
    handoff_m: f32,
    horizon_m: f32,
    tour_seconds: f32,
    foliage_error_px: f32,
    wind: f32,
}
fn zero_width(width: &f32) -> bool {
    *width == 0.
}
impl Settings {
    fn validate(&self) -> Result<()> {
        ensure!(
            (6..=16).contains(&self.districts_per_side)
                && self.districts_per_side % 2 == 0
                && (1..=4).contains(&self.canopy_strata)
                && self.understory_per_cell <= 32
                && self.patrols <= 32
                && (32.0..=384.).contains(&self.visual_radius_m)
                && (0.0..=self.visual_radius_m).contains(&self.handoff_m)
                && (0.0..=192.).contains(&self.prefetch_m)
                && (self.visual_radius_m + self.prefetch_m..=2048.).contains(&self.horizon_m)
                && (2.0..=180.).contains(&self.tour_seconds)
                && (0.1..=16.).contains(&self.foliage_error_px)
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
pub fn scene_with_population(npcs: Option<usize>) -> Result<World> {
    let mut cfg: Settings =
        crate::config::module("mistwood.json", include_str!("../../config/mistwood.json"))?;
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
    let palette = flora::load(&mut w)?;
    super::effects::river::install(&mut w);
    clusters::set_region_bindings(&mut w, &palette.bindings)?;
    let recipe = serde_json::to_vec(&(
        Settings {
            handoff_m: 0.,
            ..cfg
        },
        &palette.bindings,
        palette.soil,
        palette.water,
        palette.horizon,
    ))?;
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
            (KEY.into(), serde_json::to_value(cfg)?),
            (
                crate::scene::regions::HLOD_HANDOFF.into(),
                cfg.handoff_m.into(),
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
        let dir = tempfile::tempdir()?;
        let mut w = World::default();
        let mut cfg: Settings = serde_json::from_str(include_str!("../../config/mistwood.json"))?;
        cfg.validate()?;
        cfg.districts_per_side = 2;
        let assets = flora::load(&mut w)?;
        let index = districts::cook(&w, &cfg, &assets, dir.path())?;
        assert_eq!(index.visual_sector_count(), 4);
        assert!(index.placements() > 4_000);
        assert!(assets.bindings.iter().any(|b| {
            w.entities[&b.mesh]
                .plant
                .as_ref()
                .is_some_and(|p| p.voxel_cell_size.is_some())
        }));
        Ok(())
    }
}
