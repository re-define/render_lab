//! Pure L0 streaming budgets, shared transfer/shadow limits, and `config/streaming.json` loader.
pub(crate) use super::regions::{Regions, view_range};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

const BUILTIN: &str = include_str!("../../config/streaming.json");

/// Fixed physical page count shared by the shadow pool and its update budget.
pub const VSM_PHYSICAL_SLOTS: usize = 128;

pub(crate) static EMBEDDED: LazyLock<Settings> =
    LazyLock::new(|| serde_json::from_str(BUILTIN).expect("built-in streaming.json"));

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub requests: usize,
    pub upload_pages: usize,
    pub in_flight: usize,
    pub pool_pages: usize,
}

impl Default for Budget {
    fn default() -> Self {
        EMBEDDED.pages
    }
}

impl Budget {
    pub(crate) fn validate(self) -> Result<()> {
        ensure!(
            self.requests > 0 && self.upload_pages > 0 && self.pool_pages > 0,
            "invalid stream budget"
        );
        self.validate_refinement()
    }

    pub(crate) fn validate_refinement(self) -> Result<()> {
        ensure!(
            self.in_flight > 0 && self.pool_pages <= 16384,
            "invalid stream budget"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamBudgetConfig {
    pub requests: usize,
    pub upload_pages: usize,
    pub in_flight: usize,
    pub pool_pages: usize,
    #[serde(default = "default_cache_frames")]
    pub cache_frames: u64,
}

fn default_cache_frames() -> u64 {
    12
}

impl Default for StreamBudgetConfig {
    fn default() -> Self {
        EMBEDDED.cluster_pages
    }
}

impl StreamBudgetConfig {
    pub(crate) fn validate(self) -> Result<()> {
        // Zero physical pages keeps the pinned root cut. Either transfer budget may
        // also be paused independently without invalidating already resident units.
        Budget::from(self).validate_refinement()
    }
}

impl From<StreamBudgetConfig> for Budget {
    fn from(cfg: StreamBudgetConfig) -> Self {
        Self {
            requests: cfg.requests,
            upload_pages: cfg.upload_pages,
            in_flight: cfg.in_flight,
            pool_pages: cfg.pool_pages,
        }
    }
}

/// Transfers consume 64 KiB pages. Shadow updates consume GPU-rendered tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SharedLimits {
    pub read_pages: usize,
    pub copy_pages: usize,
    pub shadow_updates_per_view: u32,
    pub resident_mib: u64,
}

impl SharedLimits {
    pub(crate) fn validate(self) -> Result<()> {
        ensure!(
            self.read_pages > 0 && self.copy_pages > 0 && self.resident_mib > 0,
            "shared streaming read_pages, copy_pages, and resident_mib must be positive"
        );
        ensure!(
            (1..=VSM_PHYSICAL_SLOTS as u32).contains(&self.shadow_updates_per_view),
            "shared shadow_updates_per_view must be within 1..={VSM_PHYSICAL_SLOTS}"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize)]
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

impl Settings {
    #[cfg(test)]
    pub(crate) fn embedded() -> Self {
        *EMBEDDED
    }

    pub(crate) fn load() -> Result<Self> {
        let settings: Self = crate::config::module("streaming.json", BUILTIN)?;
        settings.validate().context("streaming.json")?;
        Ok(settings)
    }

    #[cfg(test)]
    pub(crate) fn load_from_dir(dir: &std::path::Path) -> Result<Self> {
        let settings: Self = crate::config::read_from_dir(dir, "streaming.json", BUILTIN)?;
        settings.validate().context("streaming.json")?;
        Ok(settings)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        self.shared.validate()?;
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
    fn invalid_runtime_budgets_and_shared_limits_fail_validation() {
        let mut policy = Settings::embedded();
        assert!(policy.validate().is_ok());

        policy.regions.retain_radius = policy.regions.activate_radius * 0.5;
        assert!(policy.validate().is_err());

        policy = Settings::embedded();
        policy.cluster_pages.pool_pages = 16_385;
        assert!(policy.validate().is_err());

        policy = Settings::embedded();
        policy.vsm_updates = VSM_PHYSICAL_SLOTS as u32 + 1;
        assert!(policy.validate().is_err());

        policy = Settings::embedded();
        policy.shared.read_pages = 0;
        assert!(policy.validate().is_err());

        policy = Settings::embedded();
        policy.shared.shadow_updates_per_view = VSM_PHYSICAL_SLOTS as u32 + 1;
        assert!(policy.validate().is_err());

        let dir = tempfile::tempdir().unwrap();
        assert!(Settings::load_from_dir(dir.path()).is_ok());
    }
}
