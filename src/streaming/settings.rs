use super::{Budget, StreamBudgetConfig};
pub(crate) use crate::config::regions::{Regions, view_range};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::sync::LazyLock;

const BUILTIN: &str = include_str!("../../config/streaming.json");
/// Fixed physical page count shared by the shadow pool and its update budget.
pub const VSM_PHYSICAL_SLOTS: usize = 128;
pub(crate) static EMBEDDED: LazyLock<Settings> =
    LazyLock::new(|| serde_json::from_str(BUILTIN).expect("built-in streaming.json"));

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
        self.regions.validate()?;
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
        ensure!(
            self.cluster_pixel_error.is_finite() && self.cluster_pixel_error >= 0.,
            "invalid cluster pixel error"
        );
        Ok(())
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
