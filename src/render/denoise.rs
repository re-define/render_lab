//! Standalone spatiotemporal denoising module (`render::denoise`).
//!
//! Encapsulates pluggable direct-lighting (diffuse + specular) and indirect-lighting
//! (post-resolve GI-1.2 diffuse) denoisers without depending on `render::lighting` internals:
//! - [`RelaxDenoiser`]: Native Slang port of NVIDIA NRD ReLAX (pre-pass anti-firefly,
//!   fast/main dual-history temporal accumulation with variance-normalized anti-lag,
//!   multi-radius disocclusion history fix, variance-guided À-trous wavelet filtering,
//!   and neighborhood-clamped temporal stabilization with ping-pong history).
//! - [`SvgfDenoiser`]: Dual-lobe SVGF 2.0 (temporal moments + 5-step À-trous).
//! - [`SpatialAtrousDenoiser`]: Spatial-only 3-step À-trous baseline.
//! - [`PassthroughDenoiser`]: Unfiltered passthrough preserving ReSTIR reservoir commit.

pub mod relax;
pub mod sigma;
pub mod svgf;
#[cfg(test)]
mod tests;

pub use relax::RelaxDenoiser;
pub use svgf::{PassthroughDenoiser, SpatialAtrousDenoiser, SvgfDenoiser};

use crate::{
    rdg::{
        Access, Dispatch, ImageDesc, ImageFormat, Op, PassPhase, Resource, Shader, Storage, ViewId,
    },
    render::{FrameGraph, Snapshot, pipeline::modules::RenderAlgorithm},
};
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Independent scene component key configuring denoising without `lab.restir`.
pub const SETTING: &str = "engine.lighting.denoiser";

/// Selectable spatiotemporal denoising backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[repr(u32)]
pub enum Denoise {
    Off = 0,
    Spatial = 1,
    Svgf = 2,
    #[default]
    Relax = 3,
}

impl Denoise {
    /// True when this denoiser accumulates temporal history across frames.
    pub const fn uses_temporal_history(self) -> bool {
        matches!(self, Self::Svgf | Self::Relax)
    }

    /// True when this denoiser also filters post-resolve indirect diffuse illumination.
    pub const fn filters_indirect(self) -> bool {
        matches!(self, Self::Relax)
    }
}

/// Independent scene-authored denoiser settings for `engine.lighting.denoiser`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DenoiserSettings {
    #[serde(default)]
    pub mode: Denoise,
}

pub fn decode_settings(raw: &serde_json::Value) -> Result<DenoiserSettings> {
    Ok(DenoiserSettings::deserialize(raw)?)
}

/// Reconstructed visible-surface context shared by direct and indirect denoisers.
///
/// Decoupled from `render::lighting::SurfaceLighting` so `render::denoise` stays a
/// self-contained render subsystem with zero dependency on `render::lighting`.
#[derive(Clone, Copy, Debug)]
pub struct DenoiseSurface {
    pub current: Resource,
    pub materials: Resource,
    pub config: Resource,
    pub lights: Resource,
    pub motion: Resource,
    pub depth: Resource,
    pub clock: Resource,
    pub frame_clock: u32,
    pub view_id: ViewId,
    pub direct_history_key: u64,
    pub indirect_history_key: u64,
}

/// Raw direct-lighting inputs produced by ReSTIR / RIS / Reference samplers.
#[derive(Clone, Copy, Debug)]
pub struct DirectDenoiseInput {
    pub raw: Resource,
    pub initial_reservoirs: Resource,
    pub restir_history: Resource,
    /// Optional separated primary directional sun visibility + hit distance stream for NRD SIGMA.
    pub sun_shadow: Option<Resource>,
}

/// Pluggable spatiotemporal denoiser transforming raw direct and/or indirect lighting
/// into stable full-resolution signals ready for material shading.
pub trait DenoiserAlgorithm: RenderAlgorithm {
    fn mode(&self) -> Denoise;

    fn needs_motion(&self, _s: &Snapshot) -> bool {
        self.mode().uses_temporal_history()
    }

    /// True when this denoiser should filter post-resolve indirect diffuse signals
    /// (e.g. GI-1.2 `Signal::RawIndirectDiffuse -> Signal::IndirectDiffuse`).
    fn filters_indirect(&self, _s: &Snapshot) -> bool {
        self.mode().filters_indirect()
    }

    /// Resolve per-snapshot denoiser mode (used by scene-driven wrappers).
    fn mode_for(&self, _s: &Snapshot) -> Result<Option<Denoise>> {
        Ok(Some(self.mode()))
    }

    /// Denoise direct lighting (demodulated diffuse + GGX specular) and commit ReSTIR history.
    fn denoise_direct(
        &self,
        g: &mut FrameGraph,
        surface: &DenoiseSurface,
        input: DirectDenoiseInput,
    ) -> Resource;

    /// Snapshot-aware direct denoising hook (overridden by scene-configured wrappers).
    fn denoise_direct_for(
        &self,
        _s: &Snapshot,
        g: &mut FrameGraph,
        surface: &DenoiseSurface,
        input: DirectDenoiseInput,
    ) -> Result<Resource> {
        Ok(self.denoise_direct(g, surface, input))
    }

    /// Denoise post-resolve indirect diffuse irradiance (default: zero-cost passthrough).
    fn denoise_indirect(
        &self,
        _g: &mut FrameGraph,
        _surface: &DenoiseSurface,
        raw_indirect: Resource,
    ) -> Resource {
        raw_indirect
    }

    /// Snapshot-aware indirect denoising hook (overridden by scene-configured wrappers).
    fn denoise_indirect_for(
        &self,
        _s: &Snapshot,
        g: &mut FrameGraph,
        surface: &DenoiseSurface,
        raw_indirect: Resource,
    ) -> Result<Resource> {
        Ok(self.denoise_indirect(g, surface, raw_indirect))
    }
}

/// Construct the concrete [`DenoiserAlgorithm`] for a selected [`Denoise`] mode.
pub fn algorithm(mode: Denoise) -> Box<dyn DenoiserAlgorithm> {
    match mode {
        Denoise::Off => Box::new(PassthroughDenoiser),
        Denoise::Spatial => Box::new(SpatialAtrousDenoiser),
        Denoise::Svgf => Box::new(SvgfDenoiser),
        Denoise::Relax => Box::new(RelaxDenoiser),
    }
}

fn pixel_buffer(g: &mut FrameGraph, name: &str, stride: usize) -> Resource {
    let [w, h] = g.extent;
    g.local_buffer(name, w as usize * h as usize * stride)
}

fn rgba16f_image(g: &mut FrameGraph, name: &str) -> Resource {
    let extent = g.extent;
    g.resource(
        name,
        Storage::Image(ImageDesc::new(extent, ImageFormat::Rgba16Float)),
    )
}

fn dispatch_fullscreen(
    g: &mut FrameGraph,
    phase: PassPhase,
    name: &str,
    shader: &'static [u8],
    bindings: Vec<(Resource, Access)>,
    push: Vec<u8>,
) {
    let [w, h] = g.extent;
    g.pass_in(
        phase,
        name,
        Op::Compute {
            program: Dispatch {
                shader: Shader::Compute(shader),
                bindings,
                push,
            },
            groups: [w.div_ceil(8), h.div_ceil(8), 1],
        },
    );
}
