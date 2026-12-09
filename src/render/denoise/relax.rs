//! Native Slang/RDG port of NVIDIA NRD ReLAX spatiotemporal denoiser.
//!
//! Runs a 5-stage compute pipeline under pure `VK_EXT_descriptor_heap` (zero `VkDescriptorSet`
//! external SDK dependency) for both dual-lobe direct illumination (ReSTIR DI diffuse + GGX
//! specular) and post-resolve indirect diffuse illumination (GI-1.2, without touching GI-1.2 core):
//!
//! 1. **Pre-pass**: Geometry-aware 3×3 firefly suppression + tight spatial pre-blur.
//! 2. **Temporal accumulation**: Ping-pong dual-history (Fast + Main) 2×2 bilinear reprojection
//!    with variance-normalized Fast-vs-Main Anti-Lag and curvature-aware specular capping.
//! 3. **History fix**: Multi-radius (`round(4 / age)`) sparse bilateral reconstruction on
//!    disoccluded / young pixels (`age < 4`) to prevent disocclusion popping and crawl.
//! 4. **À-trous wavelet**: Variance-guided 3×3 edge-stopping spatial filtering (`[1, 2, 4, 8]`
//!    for Direct, `[1, 2, 4]` for Indirect) with roughness-adaptive specular footprint.
//! 5. **History clamping & commit**: Post-À-trous 3×3 neighborhood variance clamping against
//!    previous stabilized history, controlled young-pixel feedback, ping-pong history commit,
//!    and output packing.

use super::{
    Denoise, DenoiseSurface, DenoiserAlgorithm, DirectDenoiseInput, dispatch_fullscreen,
    pixel_buffer, rgba16f_image, svgf::commit_reservoir_history,
};
use crate::{
    rdg::{Access, PassPhase, Resource, Shader},
    render::{
        FrameGraph,
        pipeline::modules::{AlgorithmMeta, RenderAlgorithm, RenderModuleKind},
        spirv,
    },
};
use Access::{ComputeImageWrite as IW, ComputeRead as R, ComputeSample as S, ComputeWrite as W};
use std::hash::{DefaultHasher, Hash, Hasher};

const DIRECT_HISTORY_STRIDE: usize = 64; // 4 x uint4 cache-line record
const INDIRECT_HISTORY_STRIDE: usize = 48; // 3 x uint4 record
const DIRECT_ATROUS_STEPS: [i32; 4] = [1, 2, 4, 8];
const INDIRECT_ATROUS_STEPS: [i32; 3] = [1, 2, 4];

/// Native NVIDIA NRD ReLAX spatiotemporal denoiser for both Direct (Diffuse + Specular)
/// and Indirect (GI-1.2 Diffuse) illumination.
#[derive(Default)]
pub struct RelaxDenoiser;

impl RenderAlgorithm for RelaxDenoiser {
    fn meta(&self) -> AlgorithmMeta {
        AlgorithmMeta {
            id: "denoise.nrd_relax",
            label: "NRD ReLAX Spatiotemporal Denoiser",
            module: RenderModuleKind::Denoiser,
        }
    }

    fn prewarm_shaders(&self, shaders: &mut Vec<Shader>) {
        shaders.extend([
            Shader::Compute(spirv!("restir_commit_reservoir.comp")),
            Shader::Compute(spirv!("sigma_spatial.comp")),
            Shader::Compute(spirv!("sigma_temporal.comp")),
            Shader::Compute(spirv!("relax_direct_prepass.comp")),
            Shader::Compute(spirv!("relax_direct_temporal.comp")),
            Shader::Compute(spirv!("relax_direct_history_fix.comp")),
            Shader::Compute(spirv!("relax_direct_atrous.comp")),
            Shader::Compute(spirv!("relax_direct_clamp.comp")),
            Shader::Compute(spirv!("relax_indirect_prepass.comp")),
            Shader::Compute(spirv!("relax_indirect_temporal.comp")),
            Shader::Compute(spirv!("relax_indirect_history_fix.comp")),
            Shader::Compute(spirv!("relax_indirect_atrous.comp")),
            Shader::Compute(spirv!("relax_indirect_clamp.comp")),
        ]);
    }
}

impl DenoiserAlgorithm for RelaxDenoiser {
    fn mode(&self) -> Denoise {
        Denoise::Relax
    }

    fn denoise_direct(
        &self,
        g: &mut FrameGraph,
        surface: &DenoiseSurface,
        input: DirectDenoiseInput,
    ) -> Resource {
        // Commit ReSTIR DI's pre-spatial reservoir + surface history for next frame's reprojection.
        commit_reservoir_history(g, surface, input);
        let sigma_sun = match input.sun_shadow {
            Some(raw_sun) => super::sigma::denoise_sun_shadow(g, surface, raw_sun),
            // half2(1.0, 0.0) fallback when no primary directional sun is separated.
            None => g.input(
                "Inactive SIGMA sun visibility",
                0x3c00_u32.to_ne_bytes().to_vec(),
            ),
        };
        denoise_direct_relax(g, surface, input.raw, sigma_sun)
    }

    fn denoise_indirect(
        &self,
        g: &mut FrameGraph,
        surface: &DenoiseSurface,
        raw_indirect: Resource,
    ) -> Resource {
        denoise_indirect_relax(g, surface, raw_indirect)
    }
}

fn history_key(tag: &[u8; 8], base_key: u64, view_id: u32) -> u64 {
    let mut h = DefaultHasher::new();
    tag.hash(&mut h);
    base_key.hash(&mut h);
    view_id.hash(&mut h);
    h.finish()
}

pub(super) fn ping_pong_history(
    g: &mut FrameGraph,
    labels: [&'static str; 2],
    tags: [&[u8; 8]; 2],
    base_key: u64,
    surface: &DenoiseSurface,
    stride: usize,
) -> (Resource, Resource) {
    let [w, h] = g.extent;
    let bytes = 16 + w as usize * h as usize * stride;
    let hist_a = g.history_buffer(
        labels[0],
        history_key(tags[0], base_key, surface.view_id.0),
        bytes,
    );
    let hist_b = g.history_buffer(
        labels[1],
        history_key(tags[1], base_key, surface.view_id.0),
        bytes,
    );
    if (surface.frame_clock & 1) != 0 {
        (hist_b, hist_a)
    } else {
        (hist_a, hist_b)
    }
}

fn denoise_direct_relax(
    g: &mut FrameGraph,
    surface: &DenoiseSurface,
    raw_direct: Resource,
    sigma_sun: Resource,
) -> Resource {
    let (prev_history, next_history) = ping_pong_history(
        g,
        ["NRD ReLAX direct history A", "NRD ReLAX direct history B"],
        [b"RLXdir_A", b"RLXdir_B"],
        surface.direct_history_key,
        surface,
        DIRECT_HISTORY_STRIDE,
    );

    // Stage 1: Pre-pass (firefly suppression + tight geometry-stopping pre-blur).
    let pre_diff = rgba16f_image(g, "ReLAX Direct pre-pass diffuse (RGBA16F)");
    let pre_spec = rgba16f_image(g, "ReLAX Direct pre-pass specular (RGBA16F)");
    dispatch_fullscreen(
        g,
        PassPhase::Denoise,
        "ReLAX Direct: pre-pass",
        spirv!("relax_direct_prepass.comp"),
        vec![
            (surface.current, R),
            (surface.config, R),
            (surface.materials, R),
            (raw_direct, R),
            (pre_diff, IW),
            (pre_spec, IW),
        ],
        vec![],
    );

    // Stage 2: Dual-history temporal accumulation + Fast-vs-Main Anti-Lag.
    let accum_diff = rgba16f_image(g, "ReLAX Direct main diffuse + var (RGBA16F)");
    let accum_spec = rgba16f_image(g, "ReLAX Direct main specular + var (RGBA16F)");
    let fast_diff = rgba16f_image(g, "ReLAX Direct fast diffuse + age (RGBA16F)");
    let fast_spec = rgba16f_image(g, "ReLAX Direct fast specular + age (RGBA16F)");
    dispatch_fullscreen(
        g,
        PassPhase::Denoise,
        "ReLAX Direct: temporal accumulation",
        spirv!("relax_direct_temporal.comp"),
        vec![
            (surface.current, R),
            (surface.config, R),
            (surface.materials, R),
            (surface.motion, R),
            (surface.clock, R),
            (prev_history, R),
            (pre_diff, S),
            (pre_spec, S),
            (accum_diff, IW),
            (accum_spec, IW),
            (fast_diff, IW),
            (fast_spec, IW),
        ],
        vec![],
    );

    // Stage 3: Multi-radius sparse History Fix on disoccluded / young pixels (age < 4).
    let fixed_diff = rgba16f_image(g, "ReLAX Direct history-fixed diffuse (RGBA16F)");
    let fixed_spec = rgba16f_image(g, "ReLAX Direct history-fixed specular (RGBA16F)");
    dispatch_fullscreen(
        g,
        PassPhase::Denoise,
        "ReLAX Direct: history fix",
        spirv!("relax_direct_history_fix.comp"),
        vec![
            (surface.current, R),
            (surface.config, R),
            (surface.materials, R),
            (accum_diff, S),
            (accum_spec, S),
            (fast_diff, S),
            (fast_spec, S),
            (fixed_diff, IW),
            (fixed_spec, IW),
        ],
        vec![],
    );

    // Stage 4: 4-step 3x3 variance-guided À-trous wavelet filter [1, 2, 4, 8].
    let ping_diff = rgba16f_image(g, "ReLAX Direct À-trous diffuse A (RGBA16F)");
    let ping_spec = rgba16f_image(g, "ReLAX Direct À-trous specular A (RGBA16F)");
    let pong_diff = rgba16f_image(g, "ReLAX Direct À-trous diffuse B (RGBA16F)");
    let pong_spec = rgba16f_image(g, "ReLAX Direct À-trous specular B (RGBA16F)");

    let (mut src_diff, mut src_spec) = (fixed_diff, fixed_spec);
    for (i, &stride) in DIRECT_ATROUS_STEPS.iter().enumerate() {
        let (dst_diff, dst_spec) = if i % 2 == 0 {
            (ping_diff, ping_spec)
        } else {
            (pong_diff, pong_spec)
        };
        dispatch_fullscreen(
            g,
            PassPhase::Denoise,
            &format!("ReLAX Direct: À-trous step {stride}"),
            spirv!("relax_direct_atrous.comp"),
            vec![
                (surface.current, R),
                (surface.config, R),
                (surface.materials, R),
                (src_diff, S),
                (src_spec, S),
                (fast_diff, S),
                (fast_spec, S),
                (dst_diff, IW),
                (dst_spec, IW),
            ],
            stride.to_ne_bytes().to_vec(),
        );
        src_diff = dst_diff;
        src_spec = dst_spec;
    }

    // Stage 5: Neighborhood-clamped temporal stabilization + ping-pong history commit + pack.
    let final_direct = pixel_buffer(g, "NRD ReLAX denoised direct diffuse and specular", 32);
    dispatch_fullscreen(
        g,
        PassPhase::Denoise,
        "ReLAX Direct: history clamping and commit",
        spirv!("relax_direct_clamp.comp"),
        vec![
            (surface.current, R),
            (surface.config, R),
            (surface.materials, R),
            (surface.motion, R),
            (surface.clock, R),
            (surface.depth, S),
            (prev_history, R),
            (src_diff, S),
            (src_spec, S),
            (fixed_diff, S),
            (fixed_spec, S),
            (fast_diff, S),
            (fast_spec, S),
            (next_history, W),
            (final_direct, W),
            (surface.lights, R),
            (sigma_sun, R),
        ],
        vec![],
    );
    final_direct
}

fn denoise_indirect_relax(
    g: &mut FrameGraph,
    surface: &DenoiseSurface,
    raw_indirect: Resource,
) -> Resource {
    let (prev_history, next_history) = ping_pong_history(
        g,
        [
            "NRD ReLAX indirect history A",
            "NRD ReLAX indirect history B",
        ],
        [b"RLXind_A", b"RLXind_B"],
        surface.indirect_history_key,
        surface,
        INDIRECT_HISTORY_STRIDE,
    );

    // Stage 1: Gentle 3x3 pre-pass on GI-1.2 resolved indirect diffuse.
    let pre_diff = rgba16f_image(g, "ReLAX Indirect pre-pass diffuse (RGBA16F)");
    dispatch_fullscreen(
        g,
        PassPhase::Denoise,
        "ReLAX Indirect: pre-pass",
        spirv!("relax_indirect_prepass.comp"),
        vec![
            (surface.current, R),
            (surface.config, R),
            (surface.materials, R),
            (raw_indirect, R),
            (pre_diff, IW),
        ],
        vec![],
    );

    // Stage 2: Dual-history temporal accumulation + Fast-vs-Main Anti-Lag.
    let accum_diff = rgba16f_image(g, "ReLAX Indirect main diffuse + var (RGBA16F)");
    let fast_diff = rgba16f_image(g, "ReLAX Indirect fast diffuse + age (RGBA16F)");
    dispatch_fullscreen(
        g,
        PassPhase::Denoise,
        "ReLAX Indirect: temporal accumulation",
        spirv!("relax_indirect_temporal.comp"),
        vec![
            (surface.current, R),
            (surface.config, R),
            (surface.materials, R),
            (surface.motion, R),
            (surface.clock, R),
            (prev_history, R),
            (pre_diff, S),
            (accum_diff, IW),
            (fast_diff, IW),
        ],
        vec![],
    );

    // Stage 3: Multi-radius History Fix on disoccluded / young GI pixels.
    let fixed_diff = rgba16f_image(g, "ReLAX Indirect history-fixed diffuse (RGBA16F)");
    dispatch_fullscreen(
        g,
        PassPhase::Denoise,
        "ReLAX Indirect: history fix",
        spirv!("relax_indirect_history_fix.comp"),
        vec![
            (surface.current, R),
            (surface.config, R),
            (surface.materials, R),
            (accum_diff, S),
            (fast_diff, S),
            (fixed_diff, IW),
        ],
        vec![],
    );

    // Stage 4: 4-step variance-guided À-trous wavelet filter [1, 2, 4, 8].
    let ping_diff = rgba16f_image(g, "ReLAX Indirect À-trous diffuse A (RGBA16F)");
    let pong_diff = rgba16f_image(g, "ReLAX Indirect À-trous diffuse B (RGBA16F)");

    let mut src_diff = fixed_diff;
    for (i, &stride) in INDIRECT_ATROUS_STEPS.iter().enumerate() {
        let dst_diff = if i % 2 == 0 { ping_diff } else { pong_diff };
        dispatch_fullscreen(
            g,
            PassPhase::Denoise,
            &format!("ReLAX Indirect: À-trous step {stride}"),
            spirv!("relax_indirect_atrous.comp"),
            vec![
                (surface.current, R),
                (surface.config, R),
                (surface.materials, R),
                (src_diff, S),
                (fast_diff, S),
                (dst_diff, IW),
            ],
            stride.to_ne_bytes().to_vec(),
        );
        src_diff = dst_diff;
    }

    // Stage 5: Neighborhood-clamped temporal stabilization + ping-pong history commit + pack.
    let final_indirect = pixel_buffer(g, "NRD ReLAX denoised indirect diffuse", 16);
    dispatch_fullscreen(
        g,
        PassPhase::Denoise,
        "ReLAX Indirect: history clamping and commit",
        spirv!("relax_indirect_clamp.comp"),
        vec![
            (surface.current, R),
            (surface.config, R),
            (surface.materials, R),
            (surface.motion, R),
            (surface.clock, R),
            (surface.depth, S),
            (prev_history, R),
            (src_diff, S),
            (fixed_diff, S),
            (fast_diff, S),
            (next_history, W),
            (final_indirect, W),
        ],
        vec![],
    );
    final_indirect
}
