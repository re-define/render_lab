//! Pluggable direct-lighting algorithm interface for RDG lighting stacks.

use super::{AddLight, Contribution, Signal};
use crate::render::{
    Snapshot,
    pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
};
use anyhow::Result;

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
                    g.input("Disabled direct controls", vec![0; 144]),
                ))
            },
        )
    }
}
