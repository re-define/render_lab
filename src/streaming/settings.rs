use super::{Budget, StreamBudgetConfig};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::sync::LazyLock;

const BUILTIN: &str = include_str!("../../config/streaming.json");
/// Fixed physical page count shared by the shadow pool and its update budget.
pub const VSM_PHYSICAL_SLOTS: usize = 128;
pub const MAX_WOODLAND_NPCS: usize = 128;
pub(crate) static EMBEDDED: LazyLock<Settings> =
    LazyLock::new(|| serde_json::from_str(BUILTIN).expect("built-in streaming.json"));

#[derive(Clone, Copy, Deserialize)]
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

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Woodland {
    pub visual_radius: f32,
    pub prefetch_margin: f32,
    pub tree_distance: f32,
    pub pixel_error: f32,
    pub default_npcs: usize,
    pub cache_frames: u64,
    pub pool_pages: usize,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Settings {
    pub shared: SharedLimits,
    pub regions: Regions,
    pub pages: Budget,
    pub texture_pages: Budget,
    pub cache_frames: u64,
    pub target_fps: f64,
    pub retry_frames: u64,
    pub vsm_updates: u32,
    pub cluster_pages: StreamBudgetConfig,
    pub cluster_pixel_error: f32,
    pub woodland: Woodland,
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

/// Transfers consume 64 KiB pages. Shadow updates consume GPU-rendered tiles.
#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SharedLimits {
    pub read_pages: usize,
    pub copy_pages: usize,
    pub shadow_updates_per_view: u32,
    pub resident_mib: u64,
}

pub(crate) fn view_range(visual: f32, prefetch: f32) -> Result<()> {
    ensure!(
        visual.is_finite() && visual > 0. && prefetch >= 0. && visual + prefetch <= 2048.,
        "invalid region view range"
    );
    Ok(())
}

impl Settings {
    pub(crate) fn load() -> Result<Self> {
        let settings: Self = crate::config::module("streaming.json", BUILTIN)?;
        settings.validate().context("streaming.json")?;
        Ok(settings)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            (1..=VSM_PHYSICAL_SLOTS as u32).contains(&self.vsm_updates),
            "VSM update budget must fit its physical pool"
        );
        let r = self.regions;
        view_range(r.visual_radius, r.prefetch_margin)?;
        ensure!(
            r.actor_radius.is_finite()
                && r.actor_radius >= r.activate_radius
                && r.actor_radius <= 1024.
                && r.prediction_seconds.is_finite()
                && r.prediction_seconds >= 0.
                && (0.0..=1.0).contains(&r.detail_radius_fraction)
                && r.activate_radius > 0.
                && r.retain_radius >= r.activate_radius
                && r.retain_radius <= 1024.,
            "invalid region activation or retention radius"
        );
        ensure!(
            r.max_pending_pages > 0
                && (1..=1024).contains(&r.visual_pending_sectors)
                && (1..=2048).contains(&r.cpu_staging_mib)
                && (0.0..=1024.).contains(&r.contact_prefetch_m)
                && r.rows_per_tick > 0
                && r.row_budget_ms > 0
                && r.retry_ms > 0
                && (1..=300_000).contains(&r.handoff_timeout_ms),
            "region I/O, row, time and retry budgets must be positive"
        );
        self.pages.validate()?;
        self.texture_pages.validate()?;
        self.cluster_pages.validate()?;
        ensure!(
            self.target_fps.is_finite()
                && self.target_fps > 0.
                && (1000. / self.target_fps).is_finite()
                && self.retry_frames > 0,
            "invalid GPU streaming target FPS or retry interval"
        );
        let forest = self.woodland;
        view_range(forest.visual_radius, forest.prefetch_margin)?;
        ensure!(
            forest.tree_distance.is_finite() && forest.tree_distance > 0.,
            "woodland tree distance must be finite and positive"
        );
        ensure!(
            forest.pixel_error.is_finite()
                && forest.pixel_error > 0.
                && forest.default_npcs <= MAX_WOODLAND_NPCS,
            "invalid woodland pixel error or default NPC count"
        );
        ensure!(
            self.cluster_pixel_error.is_finite() && self.cluster_pixel_error >= 0.,
            "invalid cluster pixel error"
        );
        Budget {
            pool_pages: forest.pool_pages,
            ..self.pages
        }
        .validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_runtime_budgets_fail_validation() {
        let mut policy = *EMBEDDED;
        assert!(policy.validate().is_ok());
        policy.regions.retain_radius = policy.regions.activate_radius * 0.5;
        assert!(policy.validate().is_err());
        policy = *EMBEDDED;
        policy.cluster_pages.pool_pages = 16_385;
        assert!(policy.validate().is_err());
        policy = *EMBEDDED;
        policy.vsm_updates = VSM_PHYSICAL_SLOTS as u32 + 1;
        assert!(policy.validate().is_err());
    }
}
