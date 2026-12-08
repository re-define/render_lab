use super::{AddLight, Contribution, Samples, Signal, SurfaceLighting, pass, pixel_buffer};
use crate::{
    rdg::{Access, ImageDesc, ImageFormat, PassPhase, Resource, Shader, Storage},
    render::{
        FrameGraph, Snapshot,
        pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
    },
};
use Access::{
    ComputeImageWrite as IW, ComputeRead as R, ComputeReadWrite as RW, ComputeSample as S,
    ComputeWrite as W,
};
use anyhow::Result;
use serde::{Deserialize, Serialize};
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[repr(u32)]
pub enum Denoise {
    Off,
    Spatial,
    #[default]
    Svgf,
}

/// Independent scene component key configuring direct-light denoising without `lab.restir`.
pub const SETTING: &str = "engine.lighting.denoiser";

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

macro_rules! spirv {
    ($shader:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $shader, ".comp.spv"))
    };
}

/// Pluggable spatiotemporal denoiser transforming [`Signal::RawDirect`] into [`Signal::Direct`].
pub trait DenoiserAlgorithm: RenderAlgorithm {
    fn needs_motion(&self, _s: &Snapshot) -> bool {
        false
    }

    fn denoise(&self, g: &mut FrameGraph, scene: &SurfaceLighting, samples: Samples) -> Resource;

    fn stage<'a>(&'a self) -> AddLight<'a> {
        AddLight::new(
            self.meta().label,
            &[Signal::Surfaces, Signal::RawDirect],
            Signal::Direct,
            move |g, _, products| {
                let samples = products.samples()?;
                let scene = products.surfaces()?;
                Ok(Contribution::Direct(
                    self.denoise(g, scene, *samples),
                    scene.config,
                ))
            },
        )
    }

    fn stage_for<'a>(&'a self, _s: &'a Snapshot) -> Result<Option<AddLight<'a>>> {
        Ok(Some(self.stage()))
    }
}

/// Spatiotemporal Variance-Guided Filtering (SVGF 2.0: temporal accumulation + 5-step À-trous).
#[derive(Default)]
pub struct SvgfDenoiser;

impl RenderAlgorithm for SvgfDenoiser {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "denoise.svgf",
            label: "SVGF Spatiotemporal Denoiser",
            module: RenderModuleKind::Denoiser,
        }
    }
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.extend([
            Shader::Compute(spirv!("restir_temporal_filter")),
            Shader::Compute(spirv!("restir_commit")),
            Shader::Compute(spirv!("restir_atrous")),
            Shader::Compute(spirv!("restir_atrous_final")),
        ]);
    }
}

impl DenoiserAlgorithm for SvgfDenoiser {
    fn needs_motion(&self, _s: &Snapshot) -> bool {
        true
    }

    fn denoise(&self, g: &mut FrameGraph, scene: &SurfaceLighting, samples: Samples) -> Resource {
        resolve(g, scene, samples, Denoise::Svgf)
    }
}

/// Spatial-only 3-step edge-stopping À-trous denoiser (`[1, 2, 4]`).
#[derive(Default)]
pub struct SpatialAtrousDenoiser;

impl RenderAlgorithm for SpatialAtrousDenoiser {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "denoise.spatial_atrous",
            label: "Spatial À-Trous Denoiser",
            module: RenderModuleKind::Denoiser,
        }
    }
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.extend([
            Shader::Compute(spirv!("restir_temporal_filter")),
            Shader::Compute(spirv!("restir_commit")),
            Shader::Compute(spirv!("restir_atrous")),
            Shader::Compute(spirv!("restir_atrous_final")),
        ]);
    }
}

impl DenoiserAlgorithm for SpatialAtrousDenoiser {
    fn denoise(&self, g: &mut FrameGraph, scene: &SurfaceLighting, samples: Samples) -> Resource {
        resolve(g, scene, samples, Denoise::Spatial)
    }
}

/// Passthrough denoiser committing history without spatial or temporal filtering.
#[derive(Default)]
pub struct PassthroughDenoiser;

impl RenderAlgorithm for PassthroughDenoiser {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "denoise.passthrough",
            label: "Passthrough (Unfiltered)",
            module: RenderModuleKind::Denoiser,
        }
    }
    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.extend([
            Shader::Compute(spirv!("restir_temporal_filter")),
            Shader::Compute(spirv!("restir_commit")),
        ]);
    }
}

impl DenoiserAlgorithm for PassthroughDenoiser {
    fn denoise(&self, g: &mut FrameGraph, scene: &SurfaceLighting, samples: Samples) -> Resource {
        resolve(g, scene, samples, Denoise::Off)
    }
}

/// Construct the concrete [`DenoiserAlgorithm`] for a selected [`Denoise`] mode.
pub fn algorithm(mode: Denoise) -> Box<dyn DenoiserAlgorithm> {
    match mode {
        Denoise::Off => Box::new(PassthroughDenoiser),
        Denoise::Spatial => Box::new(SpatialAtrousDenoiser),
        Denoise::Svgf => Box::new(SvgfDenoiser),
    }
}

pub fn stage_with<'a>(denoiser: std::sync::Arc<dyn DenoiserAlgorithm>) -> AddLight<'a> {
    AddLight::new(
        denoiser.meta().label,
        &[Signal::Surfaces, Signal::RawDirect],
        Signal::Direct,
        move |g, _, products| {
            let samples = products.samples()?;
            let scene = products.surfaces()?;
            Ok(Contribution::Direct(
                denoiser.denoise(g, scene, *samples),
                scene.config,
            ))
        },
    )
}

pub fn stage<'a>(mode: Denoise) -> AddLight<'a> {
    stage_with(std::sync::Arc::from(algorithm(mode)))
}

fn resolve(
    g: &mut FrameGraph,
    scene: &SurfaceLighting,
    Samples { raw, initial }: Samples,
    mode: Denoise,
) -> Resource {
    let SurfaceLighting {
        current,
        materials,
        config,
        history,
        motion,
        depth,
        ..
    } = *scene;
    let extent = g.extent;
    let rgba16f = |g: &mut FrameGraph, name: &str| {
        g.resource(
            name,
            Storage::Image(ImageDesc::new(extent, ImageFormat::Rgba16Float)),
        )
    };
    let accum_diff = rgba16f(g, "SVGF 2.0 diffuse + variance (RGBA16F)");
    let accum_spec = rgba16f(g, "SVGF 2.0 specular + age (RGBA16F)");
    let accum_moments = pixel_buffer(g, "SVGF 2.0 temporal moments", 16);
    pass(
        g,
        PassPhase::Denoise,
        "SVGF: temporal reprojection and moments",
        spirv!("restir_temporal_filter"),
        vec![
            (current, R),
            (config, R),
            (history, R),
            (raw, R),
            (motion, R),
            (materials, R),
            (accum_diff, IW),
            (accum_spec, IW),
            (accum_moments, W),
        ],
        vec![],
    );
    pass(
        g,
        PassPhase::Lighting,
        "Store results for the next rendered frame",
        spirv!("restir_commit"),
        vec![
            (current, R),
            (config, R),
            (initial, R),
            (raw, R),
            (history, RW),
            (motion, R),
            (depth, S),
            (accum_diff, S),
            (accum_spec, S),
            (accum_moments, R),
        ],
        vec![],
    );
    let steps = match mode {
        Denoise::Off => return raw,
        Denoise::Spatial => &[1i32, 2, 4][..],
        Denoise::Svgf => &[1, 2, 4, 8, 16][..],
    };
    let ping_diff = rgba16f(g, "À-trous diffuse A (RGBA16F)");
    let ping_spec = rgba16f(g, "À-trous specular A (RGBA16F)");
    let pong_diff = rgba16f(g, "À-trous diffuse B (RGBA16F)");
    let pong_spec = rgba16f(g, "À-trous specular B (RGBA16F)");
    let final_output = pixel_buffer(g, "Denoised direct diffuse and specular", 32);

    let (mut src_diff, mut src_spec) = (accum_diff, accum_spec);
    for (i, &stride) in steps.iter().enumerate() {
        let is_last = i + 1 == steps.len();
        if is_last {
            pass(
                g,
                PassPhase::Denoise,
                &format!("À-trous denoise step {stride}"),
                spirv!("restir_atrous_final"),
                vec![
                    (current, R),
                    (config, R),
                    (materials, R),
                    (src_diff, S),
                    (src_spec, S),
                    (final_output, W),
                ],
                stride.to_ne_bytes().to_vec(),
            );
        } else {
            let (dst_diff, dst_spec) = if i % 2 == 0 {
                (ping_diff, ping_spec)
            } else {
                (pong_diff, pong_spec)
            };
            pass(
                g,
                PassPhase::Denoise,
                &format!("À-trous denoise step {stride}"),
                spirv!("restir_atrous"),
                vec![
                    (current, R),
                    (config, R),
                    (materials, R),
                    (src_diff, S),
                    (src_spec, S),
                    (dst_diff, IW),
                    (dst_spec, IW),
                ],
                stride.to_ne_bytes().to_vec(),
            );
            src_diff = dst_diff;
            src_spec = dst_spec;
        }
    }
    final_output
}
