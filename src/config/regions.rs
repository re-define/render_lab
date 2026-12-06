//! Regional streaming radii, pacing budgets, and view-range validation (L0 pure config).
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::sync::LazyLock;

const BUILTIN_STREAMING: &str = include_str!("../../config/streaming.json");

#[derive(Deserialize)]
struct StreamingRegionsEnvelope {
    regions: Regions,
}

pub(crate) static EMBEDDED_REGIONS: LazyLock<Regions> = LazyLock::new(|| {
    serde_json::from_str::<StreamingRegionsEnvelope>(BUILTIN_STREAMING)
        .expect("built-in streaming.json regions")
        .regions
});

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Regions {
    pub visual_radius: f32,
    pub prefetch_margin: f32,
    pub actor_radius: f32,
    pub prediction_seconds: f32,
    pub detail_radius_fraction: f32,
    pub activate_radius: f32,
    pub retain_radius: f32,
    pub max_pending_pages: usize,
    #[serde(default = "default_visual_pending")]
    pub visual_pending_sectors: usize,
    #[serde(default = "default_cpu_staging")]
    pub cpu_staging_mib: usize,
    #[serde(default = "default_contact_prefetch")]
    pub contact_prefetch_m: f32,
    pub rows_per_tick: usize,
    pub row_budget_ms: u64,
    pub retry_ms: u64,
    #[serde(default = "default_handoff_timeout_ms")]
    pub handoff_timeout_ms: u64,
}

const fn default_cpu_staging() -> usize {
    96
}
const fn default_contact_prefetch() -> f32 {
    24.
}
const fn default_visual_pending() -> usize {
    8
}
const fn default_handoff_timeout_ms() -> u64 {
    5_000
}

pub(crate) fn view_range(visual: f32, prefetch: f32) -> Result<()> {
    ensure!(
        visual.is_finite() && visual > 0. && prefetch >= 0. && visual + prefetch <= 2048.,
        "invalid region view range"
    );
    Ok(())
}

impl Regions {
    pub(crate) fn load() -> Result<Self> {
        let env: StreamingRegionsEnvelope = super::module("streaming.json", BUILTIN_STREAMING)?;
        env.regions.validate()?;
        Ok(env.regions)
    }

    pub(crate) fn embedded() -> Self {
        *EMBEDDED_REGIONS
    }

    pub(crate) fn validate(self) -> Result<()> {
        view_range(self.visual_radius, self.prefetch_margin)?;
        ensure!(
            self.actor_radius.is_finite()
                && self.actor_radius >= self.activate_radius
                && self.actor_radius <= 1024.
                && self.prediction_seconds.is_finite()
                && self.prediction_seconds >= 0.
                && (0.0..=1.0).contains(&self.detail_radius_fraction)
                && self.activate_radius > 0.
                && self.retain_radius >= self.activate_radius
                && self.retain_radius <= 1024.,
            "invalid region activation or retention radius"
        );
        ensure!(
            self.max_pending_pages > 0
                && (1..=1024).contains(&self.visual_pending_sectors)
                && (1..=2048).contains(&self.cpu_staging_mib)
                && (0.0..=1024.).contains(&self.contact_prefetch_m)
                && self.rows_per_tick > 0
                && self.row_budget_ms > 0
                && self.retry_ms > 0
                && (1..=300_000).contains(&self.handoff_timeout_ms),
            "region I/O, row, time and retry budgets must be positive"
        );
        Ok(())
    }
}
