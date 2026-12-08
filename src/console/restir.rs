//! Console commands for core ReSTIR direct lighting, GI-1.2, denoiser, and ray traversal settings.
use crate::{
    engine::Engine,
    render::{
        accel::Traversal,
        denoise::Denoise,
        lighting::{
            diffuse_gi::DiffuseGi,
            restir::{self, LightSource, RayBackend, SETTING, Sampling, VEGETATION_SETTING},
        },
    },
};
use anyhow::{Result, bail};
use std::sync::Arc;

pub(super) fn command(engine: &mut Engine, args: &str) -> Result<String> {
    let (id, mut cfg) = restir::read(&engine.world)?;
    let previous_cfg = cfg;
    let words: Vec<_> = args.split_whitespace().collect();
    let mut selected = args;
    match words.as_slice() {
        ["gi", "direct"] => cfg.gi = DiffuseGi::Direct,
        ["gi", "single"] => cfg.gi = DiffuseGi::Single,
        ["gi", "uncached"] => cfg.gi = DiffuseGi::Uncached,
        ["gi", "multi"] => cfg.gi = DiffuseGi::Multi,
        ["uniform"] => cfg.sampling = Sampling::Uniform,
        ["ris"] => cfg.sampling = Sampling::Ris,
        ["reuse"] => cfg.sampling = Sampling::Restir,
        ["rays", "hardware"] => cfg.rays = RayBackend::Hardware,
        ["rays", "status"] => {
            let caps = engine.ray_caps;
            let active = cfg.selected_rays(
                caps,
                engine
                    .world
                    .first_raw_component(VEGETATION_SETTING)
                    .map(|(_, v)| v),
            )?;
            return Ok(format!(
                "requested {:?}, active {active:?}; KHR pipeline {}, inline query {}, NV clusters {}",
                cfg.rays, caps.pipeline, caps.inline, caps.clusters
            ));
        }
        ["rays", "auto"] => cfg.rays = RayBackend::Auto,
        ["rays", "inline"] => cfg.rays = RayBackend::Inline,
        ["rays", "software"] => cfg.rays = RayBackend::Software,
        ["rays", "toggle"] => {
            let vegetation = engine.world.first_raw_component(VEGETATION_SETTING);
            (cfg.rays, selected) = if cfg
                .selected_rays(engine.ray_caps, vegetation.map(|(_, value)| value))?
                != Traversal::Software
            {
                (RayBackend::Software, "rays software")
            } else if !engine.ray_caps.pipeline && engine.ray_caps.inline {
                (RayBackend::Inline, "rays inline")
            } else {
                (RayBackend::Hardware, "rays hardware")
            };
        }
        ["reference"] => cfg.sampling = Sampling::Reference,
        ["denoise", "off"] => cfg.denoise = Denoise::Off,
        ["denoise", "spatial"] => cfg.denoise = Denoise::Spatial,
        ["denoise", "svgf"] => cfg.denoise = Denoise::Svgf,
        ["denoise", "relax"] => cfg.denoise = Denoise::Relax,
        ["lights", count] => cfg.lights = count.parse()?,
        ["source", "auto"] => cfg.light_source = LightSource::Auto,
        ["source", "scene"] => cfg.light_source = LightSource::Scene,
        ["source", "bank"] => cfg.light_source = LightSource::Bank,
        ["candidates", count] => cfg.candidates = count.parse()?,
        ["samples", count] => cfg.reference_samples = count.parse()?,
        ["ev", ev] => cfg.ev = ev.parse()?,
        ["history-stats", "on"] => cfg.history_stats = true,
        ["history-stats", "off"] => cfg.history_stats = false,
        ["camera", view] => {
            engine.camera = restir::camera(view)?;
            return Ok(format!("restir {selected}"));
        }
        _ => bail!(
            "restir gi direct/single/multi/uncached · restir rays auto/hardware/inline/software/toggle · restir uniform/ris/reuse/reference · restir denoise off/spatial/svgf/relax · restir source auto/scene/bank · restir lights N · restir candidates N · restir samples N · restir ev EV · restir camera overview/contact · restir history-stats on/off"
        ),
    }
    cfg.validate()?;
    cfg.selected_rays(
        engine.ray_caps,
        engine
            .world
            .first_raw_component(VEGETATION_SETTING)
            .map(|(_, v)| v),
    )?;
    if previous_cfg.gi != cfg.gi {
        cfg.gi_revision = cfg.gi_revision.wrapping_add(1);
    }
    let settings = serde_json::to_value(cfg)?;
    if settings != serde_json::to_value(previous_cfg)? {
        Arc::make_mut(&mut engine.world).set_setting(id, SETTING, settings);
    }
    Ok(format!("restir {selected}"))
}
