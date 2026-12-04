use super::SHADOW_PAGE_BUDGET;
use crate::render::RenderScene;
use anyhow::{Context, Result};
use serde::Deserialize;
use std::num::NonZeroU32;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Settings {
    shadow_page_budget: NonZeroU32,
}

impl Settings {
    const BUILTIN: &str = include_str!("../../../../config/cluster_lod.json");

    pub fn load() -> Result<Self> {
        crate::config::module("cluster_lod.json", Self::BUILTIN)
    }

    pub fn embedded() -> Self {
        serde_json::from_str(Self::BUILTIN).expect("built-in cluster_lod.json")
    }

    /// Non-sentinel pages in the active ray cut, subject to native capacity.
    pub fn pages(&self, scene: &RenderScene) -> Result<u32> {
        let Some(value) = scene.setting(SHADOW_PAGE_BUDGET) else {
            return Ok(self.shadow_page_budget.get());
        };
        NonZeroU32::deserialize(value)
            .map(NonZeroU32::get)
            .context(SHADOW_PAGE_BUDGET)
    }
}
