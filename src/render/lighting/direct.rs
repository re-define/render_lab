//! Pluggable direct-lighting algorithm interface for RDG lighting stacks.

use super::{
    AddLight, Contribution, Signal,
    restir::{LIGHT_MAX, LightSource, Sampling},
};
use crate::render::{
    Snapshot,
    pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// Independent scene component key configuring direct lighting without `lab.restir`.
pub const SETTING: &str = "engine.lighting.direct";

fn default_true() -> bool {
    true
}
fn default_sampling() -> Sampling {
    Sampling::Restir
}
fn default_lights() -> u32 {
    16384
}
fn default_candidates() -> u32 {
    16
}
fn default_reference_samples() -> u32 {
    256
}

/// Independent scene-authored direct lighting settings for `engine.lighting.direct`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectSettings {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_sampling")]
    pub sampling: Sampling,
    #[serde(default)]
    pub light_source: LightSource,
    #[serde(default = "default_lights")]
    pub lights: u32,
    #[serde(default = "default_candidates")]
    pub candidates: u32,
    #[serde(default = "default_reference_samples")]
    pub reference_samples: u32,
    #[serde(default)]
    pub ev: f32,
    #[serde(default)]
    pub history_stats: bool,
}

impl Default for DirectSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            sampling: Sampling::Restir,
            light_source: LightSource::Auto,
            lights: 16384,
            candidates: 16,
            reference_samples: 256,
            ev: 0.,
            history_stats: false,
        }
    }
}

impl DirectSettings {
    pub fn validate(self) -> Result<()> {
        ensure!(
            (1..=LIGHT_MAX).contains(&self.lights),
            "lights must be in 1..={LIGHT_MAX}"
        );
        ensure!(
            (1..=64).contains(&self.candidates),
            "candidates must be in 1..=64"
        );
        ensure!(
            (32..=512).contains(&self.reference_samples),
            "reference samples must be in 32..=512"
        );
        ensure!((-6. ..=6.).contains(&self.ev), "EV must be in [-6, 6]");
        Ok(())
    }
}

pub fn decode_settings(raw: &serde_json::Value) -> Result<DirectSettings> {
    let cfg = DirectSettings::deserialize(raw)?;
    cfg.validate()?;
    Ok(cfg)
}

/// Encapsulates a direct-lighting estimator producing [`Signal::RawDirect`] or
/// [`Signal::Direct`] inside the RDG lighting DAG.
pub trait DirectLightAlgorithm: RenderAlgorithm {
    fn uses_shadow_rays(&self) -> bool {
        false
    }
    fn uses_shadow_rays_for(&self, _s: &Snapshot) -> bool {
        self.uses_shadow_rays()
    }
    fn needs_motion(&self, _s: &Snapshot) -> bool {
        false
    }
    fn stage<'a>(&'a self, s: &'a Snapshot) -> AddLight<'a>;
    fn stage_for<'a>(&'a self, s: &'a Snapshot) -> Result<Option<AddLight<'a>>> {
        Ok(Some(self.stage(s)))
    }
}

/// Neutral disabled direct-lighting algorithm publishing zeroed direct radiance.
#[derive(Default)]
pub struct DisabledDirectAlgorithm;

impl RenderAlgorithm for DisabledDirectAlgorithm {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "lighting.direct.disabled",
            label: "Disabled Direct Lighting",
            module: RenderModuleKind::DirectLighting,
        }
    }
}

impl DirectLightAlgorithm for DisabledDirectAlgorithm {
    fn stage<'a>(&'a self, _s: &'a Snapshot) -> AddLight<'a> {
        AddLight::new(
            "Disabled direct lighting",
            &[],
            Signal::Direct,
            |g, _, _| {
                Ok(Contribution::Direct(
                    g.input("Disabled direct radiance", vec![0; 16]),
                    g.input("Disabled direct controls", vec![0; 192]),
                ))
            },
        )
    }
}
