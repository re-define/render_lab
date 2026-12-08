use crate::{
    experiments::restir,
    render::{
        clusters::{StreamBudgetConfig, plant::PlantSettings},
        ibl,
        lighting::shadows::VsmConfig,
    },
    scene::{Light, LightKind, World},
};
use anyhow::{Context, Result, ensure};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

const BUILTIN: &str = include_str!("../../../config/citadel.json");
pub(crate) const SUN_NAME: &str = "Citadel golden sun";

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Layers {
    forest: bool,
    water: bool,
    actor: bool,
    ibl: bool,
    restir: bool,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Lights {
    pub sun_toward_sky: Vec3,
    pub sun: Light,
    pub sky_direction: Vec3,
    pub sky: Light,
    pub uplight: Light,
    pub beacon_amber: Light,
    pub beacon_cyan: Light,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Settings {
    pub default_npcs: usize,
    pub tour_seconds: f32,
    pub cluster_pixel_error: f32,
    pub actor_vsm_base_metres: f32,
    pub receiver_height_m: Option<[f32; 2]>,
    pub visual_radius: f32,
    pub prefetch_margin: f32,
    pub cluster_pages: StreamBudgetConfig,
    pub layers: Layers,
    pub vegetation: PlantSettings,
    pub ibl: ibl::Settings,
    pub restir: restir::Settings,
    pub lighting: Lights,
    #[serde(default)]
    pub day_cycle: super::day_night::DayCycleConfig,
}

/// Stored alongside the NPC and inventory metadata so imported scenes reproduce the authored camera and shadow scale.
#[derive(Clone, Copy, Deserialize, Serialize)]
pub(crate) struct View {
    pub tour_seconds: f32,
    sun_toward_sky: Vec3,
    actor_vsm_base_metres: f32,
    pub receiver_height_m: Option<[f32; 2]>,
}
impl View {
    /// Old saves lack the view metadata but already contain the authored key light.
    pub fn for_world(world: &World) -> Result<Self> {
        if let Some(raw) = world
            .first_raw_component(crate::experiments::citadel::SETTING)
            .and_then(|(_, metadata)| metadata.get("view"))
        {
            return Ok(serde_json::from_value(raw.clone())?);
        }
        let mut view = serde_json::from_str::<Settings>(BUILTIN)?.view();
        if let Some((&id, _)) = world.entities.iter().find(|(_, entity)| {
            entity.name == SUN_NAME
                && entity
                    .light
                    .as_deref()
                    .is_some_and(|light| light.kind == LightKind::Directional)
        }) {
            let model = world.world_transform(id)?;
            view.sun_toward_sky = model.transform_vector3(Vec3::Z);
        }
        Ok(view)
    }

    pub fn shadow(self) -> Result<VsmConfig> {
        ensure!(
            self.tour_seconds.is_finite() && self.tour_seconds > 0.,
            "invalid Citadel tour duration"
        );
        ensure!(
            self.receiver_height_m
                .is_none_or(|[lo, hi]| lo.is_finite() && hi.is_finite() && lo <= hi),
            "invalid Citadel VSM receiver height band"
        );
        let sun = self.sun_toward_sky.normalize_or_zero();
        ensure!(
            sun.is_finite()
                && sun != Vec3::ZERO
                && self.actor_vsm_base_metres.is_finite()
                && self.actor_vsm_base_metres > 0.,
            "invalid Citadel VSM light direction or page width"
        );
        Ok(VsmConfig {
            sun_direction: sun,
            base_metres: self.actor_vsm_base_metres,
            history_seed: 0x5653_4d43_4954_4144,
            ..Default::default()
        })
    }

    pub fn skinned_vsm(self) -> crate::render::lighting::shadows::SkinnedVsmSettings {
        crate::render::lighting::shadows::SkinnedVsmSettings {
            base_metres: self.actor_vsm_base_metres,
            receiver_height_m: self.receiver_height_m,
            sun_direction: Some(self.sun_toward_sky.normalize().to_array()),
            history_seed: Some(0x5653_4d43_4954_4144),
        }
    }
}

impl Settings {
    pub fn load() -> Result<Self> {
        let value: Self = crate::config::module("citadel.json", BUILTIN)?;
        value.validate().context("citadel.json")?;
        Ok(value)
    }
    pub fn view(&self) -> View {
        View {
            tour_seconds: self.tour_seconds,
            sun_toward_sky: self.lighting.sun_toward_sky,
            actor_vsm_base_metres: self.actor_vsm_base_metres,
            receiver_height_m: self.receiver_height_m,
        }
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            self.default_npcs <= crate::experiments::citadel::MAX_NPCS,
            "invalid default NPC count"
        );
        ensure!(
            self.cluster_pixel_error.is_finite() && self.cluster_pixel_error >= 0.,
            "invalid cluster pixel error"
        );
        self.view().shadow()?;
        crate::streaming::settings::view_range(self.visual_radius, self.prefetch_margin)?;
        self.cluster_pages.validate()?;
        PlantSettings::decode(&serde_json::to_value(self.vegetation)?)?;
        ibl::decode(&serde_json::to_value(&self.ibl)?)?;
        self.restir.validate()?;
        self.day_cycle.validate()?;
        let lights = self.lighting;
        for (light, direction) in [
            (lights.sun, -lights.sun_toward_sky),
            (lights.sky, lights.sky_direction),
        ] {
            ensure!(
                light.kind == LightKind::Directional,
                "Citadel sun and sky must be directional"
            );
            light.validate(Light::aiming(direction)?)?;
        }
        for light in [lights.uplight, lights.beacon_amber, lights.beacon_cyan] {
            ensure!(
                matches!(light.kind, LightKind::Point { .. }),
                "Citadel beacons and uplights must be point lights"
            );
            light.validate(Mat4::IDENTITY)?;
        }
        Ok(())
    }
}
