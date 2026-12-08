//! Continuous 24-hour celestial day-night cycle for the Astral Botanical Citadel.
//!
//! Keeps the authored directional key light (`"Citadel golden sun"`) at a stable entity slot across
//! the entire 24-hour orbit—transitioning smoothly from Solar daylight through Dawn/Sunset into
//! opposite silver-blue Moonlight at night—so ReSTIR DI's Primary Sun Direct Split, NRD ReLAX
//! temporal history, GI-1.2 radiance cache, and GPU Skinned VSM shadows track continuously with
//! zero history resets or cubemap re-bake stalls.
use super::settings::{SUN_NAME, Settings};
use crate::{
    engine::Engine,
    render::{clusters::plant::PlantSettings, ibl},
    scene::{Id, Light, LightKind, World},
    sim::{Edit, SimulationData, System, SystemAccess},
};
use anyhow::{Context, Result, bail, ensure};
use glam::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::{f32::consts::TAU, sync::Arc};

pub const SETTING: &str = "lab.citadel.day_cycle";
const SKY_FILL_NAME: &str = "Citadel zenith sky fill";
const UPLIGHT_PREFIX: &str = "Central spire uplight ";
const BEACON_PREFIX: &str = "Obelisk point light ";

fn default_enabled() -> bool {
    true
}
fn default_start_hour() -> f32 {
    15.8
}
fn default_cycle_seconds() -> f32 {
    72.0
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DayCycleConfig {
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    #[serde(default = "default_start_hour")]
    pub start_hour: f32,
    #[serde(default = "default_cycle_seconds")]
    pub cycle_seconds: f32,
}

impl Default for DayCycleConfig {
    fn default() -> Self {
        Self {
            enabled: default_enabled(),
            start_hour: default_start_hour(),
            cycle_seconds: default_cycle_seconds(),
        }
    }
}

impl DayCycleConfig {
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.start_hour.is_finite() && (0.0..=24.0).contains(&self.start_hour),
            "invalid Citadel day_cycle.start_hour (expected 0..=24)"
        );
        ensure!(
            self.cycle_seconds.is_finite() && self.cycle_seconds > 0.0,
            "invalid Citadel day_cycle.cycle_seconds (expected > 0)"
        );
        Ok(())
    }
}

/// Persisted world component driving Citadel's real-time celestial progression.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
pub struct DayCycleState {
    pub enabled: bool,
    pub hour: f32,
    pub cycle_seconds: f32,
    pub base_sun_intensity: f32,
    pub base_sky_intensity: f32,
    pub base_uplight_intensity: f32,
    pub base_beacon_amber_intensity: f32,
    pub base_beacon_cyan_intensity: f32,
    pub base_ibl_exposure: f32,
}

impl DayCycleState {
    pub(crate) fn from_settings(cfg: &Settings) -> Self {
        Self {
            enabled: cfg.day_cycle.enabled,
            hour: cfg.day_cycle.start_hour.rem_euclid(24.0),
            cycle_seconds: cfg.day_cycle.cycle_seconds,
            base_sun_intensity: cfg.lighting.sun.intensity,
            base_sky_intensity: cfg.lighting.sky.intensity,
            base_uplight_intensity: cfg.lighting.uplight.intensity,
            base_beacon_amber_intensity: cfg.lighting.beacon_amber.intensity,
            base_beacon_cyan_intensity: cfg.lighting.beacon_cyan.intensity,
            base_ibl_exposure: cfg.ibl.exposure,
        }
    }

    pub fn read_world(world: &World) -> Result<(Id, Self)> {
        let (id, raw) = world
            .first_raw_component(SETTING)
            .context("open the Citadel scene first")?;
        let state: Self = serde_json::from_value(raw.clone())?;
        ensure!(
            state.hour.is_finite() && state.cycle_seconds.is_finite() && state.cycle_seconds > 0.0,
            "invalid Citadel day-cycle state"
        );
        Ok((id, state))
    }
}

/// Instantaneous lighting & atmosphere evaluation at a given 24-hour clock value.
#[derive(Clone, Copy, Debug)]
pub struct CelestialFrame {
    pub hour: f32,
    pub phase: &'static str,
    /// Unit vector pointing toward the true 3D Sun (`y < 0` below the horizon at night).
    pub true_sun_dir: Vec3,
    /// Unit vector pointing toward the opposite Moon (`-true_sun_dir`).
    pub true_moon_dir: Vec3,
    /// Unit vector pointing toward the active directional key light (clamped `y >= 0.08`).
    pub key_toward_sky: Vec3,
    pub key_color: [f32; 3],
    pub key_intensity_scale: f32,
    pub key_angular_radius_degrees: f32,
    pub sky_fill_color: [f32; 3],
    pub sky_fill_intensity_scale: f32,
    pub beacon_intensity_scale: f32,
    pub ibl_exposure_offset: f32,
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Evaluate Citadel's continuous 24-hour celestial ephemeris and physical light/IBL curves.
pub fn sample_celestial(hour: f32) -> CelestialFrame {
    let h = hour.rem_euclid(24.0);
    let theta = (h - 6.0) * (TAU / 24.0);
    let (s, c) = theta.sin_cos();

    // Tilted solar ecliptic (26 deg northern tilt, -22 deg azimuth yaw) so:
    // - Dawn (~06:20) rakes warm golden-rose light from the East-Northeast,
    // - Noon (12:00) climbs to 64 deg elevation with crisp architectural shadows,
    // - Sunset (~17:40) places the solar disc directly in the Citadel opening vista sky,
    // - Night (21:00..04:00) lifts the opposite silver-blue Moon across the astral sky.
    let tilt = 26.0_f32.to_radians();
    let base = Vec3::new(c, s * tilt.cos(), -s * tilt.sin());
    let true_sun_dir = Quat::from_rotation_y(-22.0_f32.to_radians())
        .mul_vec3(base)
        .normalize();
    let true_moon_dir = -true_sun_dir;
    let sun_elev = true_sun_dir.y;

    let sun_above = sun_elev >= 0.0;
    let raw_key = if sun_above {
        true_sun_dir
    } else {
        true_moon_dir
    };
    let key_toward_sky = Vec3::new(raw_key.x, raw_key.y.max(0.08), raw_key.z).normalize();

    let sun_vis = smoothstep(0.0, 0.22, sun_elev);
    let high_sun = smoothstep(0.12, 0.72, sun_elev);
    let moon_vis = smoothstep(0.0, 0.22, -sun_elev);
    let twilight = (-((sun_elev - 0.02) / 0.14).powi(2)).exp();
    let night_t = 1.0 - smoothstep(-0.14, 0.16, sun_elev);

    let (key_color, key_intensity_scale, key_angular_radius_degrees) = if sun_above {
        let low_color = if h < 12.0 {
            Vec3::new(1.0, 0.56, 0.28)
        } else {
            Vec3::new(1.0, 0.44, 0.16)
        };
        let col = low_color.lerp(Vec3::new(1.0, 0.96, 0.89), high_sun);
        let intensity = 0.025 + sun_vis * (1.05 + 0.45 * high_sun);
        let radius = lerp_f32(0.46, 0.27, high_sun);
        (col.to_array(), intensity, radius)
    } else {
        let high_moon = smoothstep(0.22, 0.85, -sun_elev);
        let col = Vec3::new(0.56, 0.72, 1.0);
        let intensity = 0.025 + moon_vis * (0.14 + 0.06 * high_moon);
        (col.to_array(), intensity, 0.48)
    };

    let base_sky = Vec3::new(0.16, 0.24, 0.48).lerp(
        Vec3::new(0.50, 0.74, 1.0),
        smoothstep(-0.08, 0.30, sun_elev),
    );
    let sky_fill_color = base_sky
        .lerp(Vec3::new(0.78, 0.48, 0.62), twilight * 0.65)
        .to_array();
    let sky_fill_intensity_scale = lerp_f32(0.14, 0.38, smoothstep(-0.14, 0.45, sun_elev));

    let beacon_intensity_scale = lerp_f32(0.45, 1.95, night_t);
    let ibl_exposure_offset = lerp_f32(-2.20, -0.55, smoothstep(-0.16, 0.40, sun_elev));

    let phase = if sun_elev < -0.14 {
        "Astral Night"
    } else if sun_elev < 0.0 {
        "Twilight"
    } else if sun_elev < 0.22 {
        if h < 12.0 { "Dawn" } else { "Sunset" }
    } else if sun_elev < 0.62 {
        if h < 12.0 {
            "Morning"
        } else {
            "Golden Afternoon"
        }
    } else {
        "Noon"
    };

    CelestialFrame {
        hour: h,
        phase,
        true_sun_dir,
        true_moon_dir,
        key_toward_sky,
        key_color,
        key_intensity_scale,
        key_angular_radius_degrees,
        sky_fill_color,
        sky_fill_intensity_scale,
        beacon_intensity_scale,
        ibl_exposure_offset,
    }
}

struct PreparedUpdates {
    lights: Vec<(Id, Light, glam::Mat4)>,
    ibl: Option<(Id, serde_json::Value)>,
    veg: Option<(Id, serde_json::Value)>,
    state: Option<(Id, serde_json::Value)>,
}

fn prepare_updates(world: &World, state: &DayCycleState) -> Result<PreparedUpdates> {
    let frame = sample_celestial(state.hour);
    let key_local = Light::aiming(-frame.key_toward_sky)?;

    let mut lights: Vec<(Id, Light, glam::Mat4)> = Vec::with_capacity(24);
    for (&id, ent) in &world.entities {
        let Some(light_box) = &ent.light else {
            continue;
        };
        let mut light = **light_box;
        if ent.name == SUN_NAME && light.kind == LightKind::Directional {
            light.color = frame.key_color;
            light.intensity = (state.base_sun_intensity * frame.key_intensity_scale).max(0.01);
            light.angular_radius_degrees = frame.key_angular_radius_degrees;
            lights.push((id, light, key_local));
        } else if ent.name == SKY_FILL_NAME && light.kind == LightKind::Directional {
            light.color = frame.sky_fill_color;
            light.intensity = (state.base_sky_intensity * frame.sky_fill_intensity_scale).max(0.01);
            lights.push((id, light, ent.local));
        } else if ent.name.starts_with(UPLIGHT_PREFIX)
            && matches!(light.kind, LightKind::Point { .. })
        {
            light.intensity =
                (state.base_uplight_intensity * frame.beacon_intensity_scale).max(0.1);
            lights.push((id, light, ent.local));
        } else if ent.name.starts_with(BEACON_PREFIX)
            && matches!(light.kind, LightKind::Point { .. })
        {
            let base = if light.color[0] >= light.color[2] {
                state.base_beacon_amber_intensity
            } else {
                state.base_beacon_cyan_intensity
            };
            light.intensity = (base * frame.beacon_intensity_scale).max(0.1);
            lights.push((id, light, ent.local));
        }
    }

    let ibl_update = if let Some((id, raw)) = world.first_raw_component(ibl::SETTING) {
        let mut ibl_cfg = ibl::decode(raw)?;
        ibl_cfg.exposure = state.base_ibl_exposure + frame.ibl_exposure_offset;
        Some((id, serde_json::to_value(&ibl_cfg)?))
    } else {
        None
    };

    let veg_update = if let Ok((id, mut veg)) = PlantSettings::read(world) {
        veg.sky_sun_dir = Some(frame.true_sun_dir.to_array());
        Some((id, serde_json::to_value(veg)?))
    } else {
        None
    };

    let state_update = if let Some((id, _)) = world.first_raw_component(SETTING) {
        Some((id, serde_json::to_value(*state)?))
    } else {
        None
    };

    Ok(PreparedUpdates {
        lights,
        ibl: ibl_update,
        veg: veg_update,
        state: state_update,
    })
}

fn commit_updates(world: &mut World, prepared: PreparedUpdates) -> Result<()> {
    for (id, light, local) in prepared.lights {
        world.set_light_instance(id, light, local)?;
    }
    if let Some((id, value)) = prepared.ibl {
        world.set_setting(id, ibl::SETTING, value);
    }
    if let Some((id, value)) = prepared.veg {
        world.set_setting(id, crate::render::clusters::plant::PLANT_SETTING, value);
    }
    if let Some((id, value)) = prepared.state {
        world.set_setting(id, SETTING, value);
    }
    Ok(())
}

/// Apply a [`DayCycleState`] snapshot to Citadel's directional lights, 20 local beacons/uplights,
/// IBL exposure, procedural 24-hour sky vector, and persisted component.
pub fn apply_state(world: &mut World, state: &DayCycleState) -> Result<()> {
    let prepared = prepare_updates(world, state)?;
    commit_updates(world, prepared)
}

/// Frame-rate simulation system advancing Citadel's 24-hour celestial cycle when enabled.
pub struct DayNightSystem;

impl System for DayNightSystem {
    fn access(&self) -> SystemAccess<'_> {
        SystemAccess {
            name: "Citadel day-night cycle",
            reads: &[SimulationData::World],
            writes: &[SimulationData::World],
        }
    }

    fn update(&self, world: &World, dt: f32) -> Result<Edit> {
        if !dt.is_finite() || dt <= 0.0 {
            return Ok(Box::new(|_| {}));
        }
        let Ok((_, mut state)) = DayCycleState::read_world(world) else {
            return Ok(Box::new(|_| {}));
        };
        if !state.enabled {
            return Ok(Box::new(|_| {}));
        }
        state.hour = (state.hour + dt * (24.0 / state.cycle_seconds)).rem_euclid(24.0);
        let prepared = prepare_updates(world, &state)?;
        Ok(Box::new(move |w| {
            let _ = commit_updates(w, prepared);
        }))
    }
}

fn format_status(state: DayCycleState) -> String {
    let frame = sample_celestial(state.hour);
    let total_minutes = (frame.hour * 60.0).round() as u32 % (24 * 60);
    let hh = total_minutes / 60;
    let mm = total_minutes % 60;
    let sun_deg = frame.true_sun_dir.y.clamp(-1.0, 1.0).asin().to_degrees();
    format!(
        "Citadel {hh:02}:{mm:02} ({}) · sun {sun_deg:+.1}° · beacons {:.2}× · day-cycle {} ({:.1} s/day)",
        frame.phase,
        frame.beacon_intensity_scale,
        if state.enabled { "on" } else { "off" },
        state.cycle_seconds,
    )
}

/// Console command handler for `citadel time [0..24]` and `citadel day-cycle [on|off|speed SEC]`.
pub fn command(engine: &mut Engine, args: &str) -> Result<String> {
    let (id, mut state) = DayCycleState::read_world(&engine.world)?;
    let tokens: Vec<&str> = args.split_whitespace().collect();
    match tokens.as_slice() {
        [] | ["time"] | ["day-cycle"] | ["status"] => Ok(format_status(state)),
        ["time", value] => {
            let hour: f32 = value.parse().context("expected hour in 0..24")?;
            ensure!(
                hour.is_finite() && (0.0..=24.0).contains(&hour),
                "citadel time expects a finite hour in 0..=24"
            );
            state.hour = hour.rem_euclid(24.0);
            apply_state(Arc::make_mut(&mut engine.world), &state)?;
            engine.post.reset();
            Ok(format_status(state))
        }
        ["day-cycle", "on"] => {
            state.enabled = true;
            Arc::make_mut(&mut engine.world).set_setting(id, SETTING, serde_json::to_value(state)?);
            Ok(format_status(state))
        }
        ["day-cycle", "off"] => {
            state.enabled = false;
            Arc::make_mut(&mut engine.world).set_setting(id, SETTING, serde_json::to_value(state)?);
            Ok(format_status(state))
        }
        ["day-cycle", "speed", value] => {
            let sec: f32 = value.parse().context("expected positive seconds per day")?;
            ensure!(
                sec.is_finite() && sec > 0.0,
                "citadel day-cycle speed expects positive seconds per 24h day"
            );
            state.cycle_seconds = sec;
            Arc::make_mut(&mut engine.world).set_setting(id, SETTING, serde_json::to_value(state)?);
            Ok(format_status(state))
        }
        _ => bail!("citadel time [0..24] · citadel day-cycle [on|off|speed SECONDS]"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiments::citadel::scene_with_npcs;

    #[test]
    fn celestial_ephemeris_spans_dawn_noon_sunset_and_starry_night_smoothly() {
        let dawn = sample_celestial(6.35);
        let noon = sample_celestial(12.0);
        let sunset = sample_celestial(17.65);
        let night = sample_celestial(23.0);

        assert_eq!(dawn.phase, "Dawn");
        assert_eq!(noon.phase, "Noon");
        assert_eq!(sunset.phase, "Sunset");
        assert_eq!(night.phase, "Astral Night");

        assert!(noon.true_sun_dir.y > 0.85, "noon sun must be high");
        assert!(dawn.true_sun_dir.y > 0.05 && dawn.true_sun_dir.y < 0.20);
        assert!(sunset.true_sun_dir.y > 0.05 && sunset.true_sun_dir.y < 0.20);
        assert!(
            night.true_sun_dir.y < -0.75,
            "night sun must be far below horizon"
        );
        assert!(
            night.true_moon_dir.y > 0.75,
            "night moon must be high in the sky"
        );
        assert!(
            night.key_toward_sky.y >= 0.08,
            "key directional light stays above horizon"
        );

        // Sunset & dawn are visibly warmer than noon; night moonlight is cool blue.
        assert!(sunset.key_color[0] / sunset.key_color[2] > noon.key_color[0] / noon.key_color[2]);
        assert!(night.key_color[2] > night.key_color[0]);
        // Local beacons shine dramatically brighter at night than at midday.
        assert!(night.beacon_intensity_scale > noon.beacon_intensity_scale * 3.5);
        assert!(night.ibl_exposure_offset < noon.ibl_exposure_offset - 1.5);
    }

    #[test]
    fn day_cycle_updates_all_citadel_lights_sky_and_console_controls() -> Result<()> {
        let mut engine = crate::experiments::open(scene_with_npcs(0)?)?;

        let status = command(&mut engine, "time 12.0")?;
        assert!(
            status.contains("12:00") && status.contains("Noon"),
            "{status}"
        );
        let noon_sun_intensity = engine
            .world
            .entities
            .values()
            .find(|e| e.name == SUN_NAME)
            .and_then(|e| e.light.as_deref())
            .unwrap()
            .intensity;
        let noon_beacon_intensity = engine
            .world
            .entities
            .values()
            .find(|e| e.name == "Obelisk point light 0-0")
            .and_then(|e| e.light.as_deref())
            .unwrap()
            .intensity;

        let night_status = command(&mut engine, "time 23.0")?;
        assert!(
            night_status.contains("23:00") && night_status.contains("Astral Night"),
            "{night_status}"
        );
        let night_sun_intensity = engine
            .world
            .entities
            .values()
            .find(|e| e.name == SUN_NAME)
            .and_then(|e| e.light.as_deref())
            .unwrap()
            .intensity;
        let night_beacon_intensity = engine
            .world
            .entities
            .values()
            .find(|e| e.name == "Obelisk point light 0-0")
            .and_then(|e| e.light.as_deref())
            .unwrap()
            .intensity;
        let (_, veg) = PlantSettings::read(&engine.world)?;
        assert!(
            veg.sky_sun_dir.unwrap()[1] < -0.75,
            "sky_sun_dir must track true sub-horizon sun at night"
        );
        assert!(noon_sun_intensity > night_sun_intensity * 3.0);
        assert!(night_beacon_intensity > noon_beacon_intensity * 3.5);

        let off = command(&mut engine, "day-cycle off")?;
        assert!(off.contains("day-cycle off"));
        let (_, before) = DayCycleState::read_world(&engine.world)?;
        engine
            .schedule
            .tick(&mut engine.world, 1.0, &engine.tasks)?;
        let (_, after_off) = DayCycleState::read_world(&engine.world)?;
        assert_eq!(before.hour, after_off.hour);

        command(&mut engine, "day-cycle speed 24")?;
        command(&mut engine, "day-cycle on")?;
        let mut extractor =
            crate::render::SceneExtractor::from_registry(crate::experiments::snapshot_registry());
        let _ = extractor.snapshot(
            &engine.world,
            engine.camera,
            [64, 64],
            engine.materials.clone(),
        )?;
        engine
            .schedule
            .tick(&mut engine.world, 1.0, &engine.tasks)?;
        let incremental = extractor.snapshot(
            &engine.world,
            engine.camera,
            [64, 64],
            engine.materials.clone(),
        )?;
        assert!(
            !incremental.scene.stats.full_rebuild,
            "day-night tick must stay on the incremental SceneExtractor path"
        );
        let (_, after_on) = DayCycleState::read_world(&engine.world)?;
        let delta = (after_on.hour - before.hour).rem_euclid(24.0);
        assert!(
            (delta - 1.0).abs() < 1e-3,
            "expected +1.0h advance, got {delta}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.4, mesh shaders, and RTX hardware"]
    fn citadel_day_night_cycle_and_distant_pillar_stability_on_gpu() -> Result<()> {
        let mut engine = crate::experiments::open(scene_with_npcs(0)?)?;
        let out_dir = std::env::var("RENDER_LAB_CITADEL_CYCLE_DIR").ok();
        let extent = if out_dir.is_some() {
            [960, 540]
        } else {
            [320, 180]
        };
        let phases = [
            ("dawn", 6.35_f32),
            ("noon", 12.0_f32),
            ("sunset", 17.65_f32),
            ("night", 23.0_f32),
        ];
        // Freeze automatic progression during steady-state per-phase convergence capture.
        command(&mut engine, "day-cycle off")?;

        let mut phase_luma = Vec::new();
        let mut phase_warmth = Vec::new();
        let mut max_steady_delta = 0.0_f64;
        let mut max_pillar_delta = 0.0_f64;

        let w = extent[0] as usize;
        let h = extent[1] as usize;
        // Front Corinthian colonnade arches + fluted pillars crop (~55-75m distance).
        let pillar_x0 = w * 34 / 100;
        let pillar_x1 = w * 64 / 100;
        let pillar_y0 = h * 58 / 100;
        let pillar_y1 = h * 76 / 100;

        for (label, hour) in phases {
            command(&mut engine, &format!("time {hour}"))?;
            let mut frames = Vec::new();
            for _ in 0..20 {
                assert!(engine.tick(0.0, extent)?);
                let frame = engine
                    .wait_frame(std::time::Duration::from_secs(30))
                    .expect("citadel day-night GPU frame")
                    .map_err(anyhow::Error::msg)?;
                frames.push(frame);
            }
            let prev = &frames[frames.len() - 2];
            let last = frames.last().unwrap();

            let mut sum_luma = 0.0_f64;
            let mut sum_r = 0.0_f64;
            let mut sum_b = 0.0_f64;
            let mut delta_sum = 0.0_f64;
            let mut pillar_delta_sum = 0.0_f64;
            let mut pillar_pixels = 0usize;
            let mut gt5 = 0usize;
            let pixel_count = w * h;
            for p in 0..pixel_count {
                let o = p * 4;
                // Readback pixels are BGRA8.
                let b = f64::from(last.pixels[o]);
                let g = f64::from(last.pixels[o + 1]);
                let r = f64::from(last.pixels[o + 2]);
                sum_luma += 0.2126 * r + 0.7152 * g + 0.0722 * b;
                sum_r += r;
                sum_b += b;
                let d = (i32::from(last.pixels[o]) - i32::from(prev.pixels[o]))
                    .abs()
                    .max((i32::from(last.pixels[o + 1]) - i32::from(prev.pixels[o + 1])).abs())
                    .max((i32::from(last.pixels[o + 2]) - i32::from(prev.pixels[o + 2])).abs());
                delta_sum += f64::from(d);
                if d > 5 {
                    gt5 += 1;
                }
                let px = p % w;
                let py = p / w;
                if (pillar_x0..pillar_x1).contains(&px) && (pillar_y0..pillar_y1).contains(&py) {
                    pillar_delta_sum += f64::from(d);
                    pillar_pixels += 1;
                }
            }
            let mean_luma = sum_luma / pixel_count as f64;
            let warmth = sum_r / sum_b.max(1.0);
            let steady_delta = delta_sum / pixel_count as f64;
            let pillar_delta = pillar_delta_sum / pillar_pixels.max(1) as f64;
            let gt5_pct = 100.0 * gt5 as f64 / pixel_count as f64;
            eprintln!(
                "Citadel {label:>6} ({hour:05.2}h): mean_luma={mean_luma:.1}/255, R/B={warmth:.3}, steady_delta={steady_delta:.3}/255, pillar_roi_delta={pillar_delta:.3}/255, >5={gt5_pct:.2}%"
            );
            let mut night_max_pillar_jump = 0_i32;
            let mut night_max_xy = (0usize, 0usize, 0i32, 0i32);
            let mut night_flash_pixels = 0usize;
            if label == "night" {
                // Dedicated pure-arch Corinthian pillar & gilded medallion crop (excludes foreground
                // emissive lantern bulbs) to guard against ReSTIR DI night-time bright flashes.
                let arch_x0 = w * 54 / 100;
                let arch_x1 = w * 63 / 100;
                let arch_y0 = h * 60 / 100;
                let arch_y1 = h * 75 / 100;
                let arch_pixels = (arch_x1 - arch_x0) * (arch_y1 - arch_y0);
                for pair in frames[frames.len() - 8..].windows(2) {
                    let (a, b) = (&pair[0].pixels, &pair[1].pixels);
                    for py in arch_y0..arch_y1 {
                        for px in arch_x0..arch_x1 {
                            let o = (py * w + px) * 4;
                            let la = (2126 * i32::from(a[o + 2])
                                + 7152 * i32::from(a[o + 1])
                                + 722 * i32::from(a[o]))
                                / 10000;
                            let lb = (2126 * i32::from(b[o + 2])
                                + 7152 * i32::from(b[o + 1])
                                + 722 * i32::from(b[o]))
                                / 10000;
                            let jump = (lb - la).abs();
                            if jump > night_max_pillar_jump {
                                night_max_pillar_jump = jump;
                                night_max_xy = (px, py, la, lb);
                            }
                            if jump > 55 {
                                night_flash_pixels += 1;
                            }
                        }
                    }
                }
                let total_samples = arch_pixels.max(1) * 7;
                let flash_pct = 100.0 * night_flash_pixels as f64 / total_samples as f64;
                eprintln!(
                    "Citadel  night arch flash check (7 steady pairs): max_jump={night_max_pillar_jump}/255 at ({},{}) [{}->{}], >55={night_flash_pixels} ({flash_pct:.4}%)",
                    night_max_xy.0, night_max_xy.1, night_max_xy.2, night_max_xy.3
                );
                assert!(
                    night_flash_pixels == 0 && night_max_pillar_jump <= 60,
                    "Citadel night Corinthian arch sudden bright flashes detected: max_jump={night_max_pillar_jump}/255, >55={night_flash_pixels} ({flash_pct:.4}%)"
                );
            }
            if let Some(dir) = &out_dir {
                std::fs::create_dir_all(dir)?;
                let path = std::path::Path::new(dir).join(format!("citadel_{label}.png"));
                crate::recording::save_capture(path, extent, last.pixels.clone())?;
            }
            assert!(
                mean_luma > 10.0,
                "Citadel {label} unexpectedly black ({mean_luma:.1})"
            );
            max_steady_delta = max_steady_delta.max(steady_delta);
            max_pillar_delta = max_pillar_delta.max(pillar_delta);
            phase_luma.push(mean_luma);
            phase_warmth.push(warmth);
        }
        let (pillar_limit, full_limit) = if extent[0] >= 640 {
            (2.2, 3.4)
        } else {
            (3.2, 4.2)
        };
        assert!(
            max_pillar_delta < pillar_limit,
            "Citadel distant pillar ROI excessive flicker: max_pillar_delta={max_pillar_delta:.3}/255 (limit {pillar_limit})"
        );
        assert!(
            max_steady_delta < full_limit,
            "Citadel full-frame excessive flicker: max_steady_delta={max_steady_delta:.3}/255 (limit {full_limit})"
        );

        // Noon must be distinctly brighter than Astral Night, and Sunset warmer than Noon.
        assert!(
            phase_luma[1] > phase_luma[3] + 25.0,
            "expected Noon ({:.1}) markedly brighter than Night ({:.1})",
            phase_luma[1],
            phase_luma[3]
        );
        assert!(
            phase_warmth[2] > phase_warmth[1] + 0.08,
            "expected Sunset R/B ({:.3}) warmer than Noon R/B ({:.3})",
            phase_warmth[2],
            phase_warmth[1]
        );
        eprintln!(
            "Citadel 24h cycle max steady_delta across all 4 phases: {max_steady_delta:.3}/255"
        );
        Ok(())
    }
}
