//! SVGF 2.0, Spatial À-trous, and Passthrough denoisers plus shared ReSTIR reservoir commit.

use super::{
    Denoise, DenoiseSurface, DenoiserAlgorithm, DirectDenoiseInput, dispatch_fullscreen,
    pixel_buffer, rgba16f_image,
};
use crate::{
    rdg::{Access, PassPhase, Resource, Shader},
    render::{
        FrameGraph,
        pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
        spirv,
    },
};
use Access::{
    ComputeImageWrite as IW, ComputeRead as R, ComputeReadWrite as RW, ComputeSample as S,
    ComputeWrite as W,
};

/// Commit ReSTIR pre-spatial temporal reservoirs + surface correspondence history
/// without requiring SVGF's auxiliary moment textures.
pub(super) fn commit_reservoir_history(
    g: &mut FrameGraph,
    surface: &DenoiseSurface,
    input: DirectDenoiseInput,
) {
    dispatch_fullscreen(
        g,
        PassPhase::Lighting,
        "Store results for the next rendered frame",
        spirv!("restir_commit_reservoir.comp"),
        vec![
            (surface.current, R),
            (surface.config, R),
            (input.initial_reservoirs, R),
            (input.raw, R),
            (input.restir_history, RW),
            (surface.motion, R),
            (surface.depth, S),
        ],
        vec![],
    );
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
            Shader::Compute(spirv!("svgf_temporal.comp")),
            Shader::Compute(spirv!("restir_commit.comp")),
            Shader::Compute(spirv!("svgf_atrous.comp")),
            Shader::Compute(spirv!("svgf_atrous_final.comp")),
        ]);
    }
}

impl DenoiserAlgorithm for SvgfDenoiser {
    fn mode(&self) -> Denoise {
        Denoise::Svgf
    }

    fn denoise_direct(
        &self,
        g: &mut FrameGraph,
        surface: &DenoiseSurface,
        input: DirectDenoiseInput,
    ) -> Resource {
        resolve_svgf(g, surface, input, Denoise::Svgf)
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
            Shader::Compute(spirv!("svgf_temporal.comp")),
            Shader::Compute(spirv!("restir_commit.comp")),
            Shader::Compute(spirv!("svgf_atrous.comp")),
            Shader::Compute(spirv!("svgf_atrous_final.comp")),
        ]);
    }
}

impl DenoiserAlgorithm for SpatialAtrousDenoiser {
    fn mode(&self) -> Denoise {
        Denoise::Spatial
    }

    fn denoise_direct(
        &self,
        g: &mut FrameGraph,
        surface: &DenoiseSurface,
        input: DirectDenoiseInput,
    ) -> Resource {
        resolve_svgf(g, surface, input, Denoise::Spatial)
    }
}

/// Passthrough denoiser committing ReSTIR reservoir history without spatial or temporal filtering.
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
        shaders.push(Shader::Compute(spirv!("restir_commit_reservoir.comp")));
    }
}

impl DenoiserAlgorithm for PassthroughDenoiser {
    fn mode(&self) -> Denoise {
        Denoise::Off
    }

    fn denoise_direct(
        &self,
        g: &mut FrameGraph,
        surface: &DenoiseSurface,
        input: DirectDenoiseInput,
    ) -> Resource {
        commit_reservoir_history(g, surface, input);
        input.raw
    }
}

fn resolve_svgf(
    g: &mut FrameGraph,
    surface: &DenoiseSurface,
    input: DirectDenoiseInput,
    mode: Denoise,
) -> Resource {
    let accum_diff = rgba16f_image(g, "SVGF 2.0 diffuse + variance (RGBA16F)");
    let accum_spec = rgba16f_image(g, "SVGF 2.0 specular + age (RGBA16F)");
    let accum_moments = pixel_buffer(g, "SVGF 2.0 temporal moments", 16);

    dispatch_fullscreen(
        g,
        PassPhase::Denoise,
        "SVGF: temporal reprojection and moments",
        spirv!("svgf_temporal.comp"),
        vec![
            (surface.current, R),
            (surface.config, R),
            (input.restir_history, R),
            (input.raw, R),
            (surface.motion, R),
            (surface.materials, R),
            (accum_diff, IW),
            (accum_spec, IW),
            (accum_moments, W),
        ],
        vec![],
    );

    dispatch_fullscreen(
        g,
        PassPhase::Lighting,
        "Store results for the next rendered frame",
        spirv!("restir_commit.comp"),
        vec![
            (surface.current, R),
            (surface.config, R),
            (input.initial_reservoirs, R),
            (input.raw, R),
            (input.restir_history, RW),
            (surface.motion, R),
            (surface.depth, S),
            (accum_diff, S),
            (accum_spec, S),
            (accum_moments, R),
        ],
        vec![],
    );

    let steps: &[i32] = match mode {
        Denoise::Spatial => &[1, 2, 4],
        Denoise::Svgf => &[1, 2, 4, 8, 16],
        Denoise::Off | Denoise::Relax => return input.raw,
    };

    let ping_diff = rgba16f_image(g, "À-trous diffuse A (RGBA16F)");
    let ping_spec = rgba16f_image(g, "À-trous specular A (RGBA16F)");
    let pong_diff = rgba16f_image(g, "À-trous diffuse B (RGBA16F)");
    let pong_spec = rgba16f_image(g, "À-trous specular B (RGBA16F)");
    let final_output = pixel_buffer(g, "Denoised direct diffuse and specular", 32);

    let (mut src_diff, mut src_spec) = (accum_diff, accum_spec);
    for (i, &stride) in steps.iter().enumerate() {
        let is_last = i + 1 == steps.len();
        if is_last {
            dispatch_fullscreen(
                g,
                PassPhase::Denoise,
                &format!("À-trous denoise step {stride}"),
                spirv!("svgf_atrous_final.comp"),
                vec![
                    (surface.current, R),
                    (surface.config, R),
                    (surface.materials, R),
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
            dispatch_fullscreen(
                g,
                PassPhase::Denoise,
                &format!("À-trous denoise step {stride}"),
                spirv!("svgf_atrous.comp"),
                vec![
                    (surface.current, R),
                    (surface.config, R),
                    (surface.materials, R),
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
