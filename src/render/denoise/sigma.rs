//! Standalone NRD SIGMA-style contact-hardening directional sun shadow denoiser.
//!
//! Operates on a dedicated scalar visibility + closest-hit occluder distance stream
//! (`float2(visibility, hitDist)`) separated from local-light ReSTIR DI so directional
//! sun shadows achieve physical contact hardening (zero light leaking under boots/pillars),
//! zero temporal ghosting on moving hard shadows, and smooth convergence on soft penumbras.

use super::{
    DenoiseSurface, dispatch_fullscreen, pixel_buffer, relax::ping_pong_history, rgba16f_image,
};
use crate::{
    rdg::{Access, PassPhase, Resource},
    render::{FrameGraph, spirv},
};
use Access::{ComputeImageWrite as IW, ComputeRead as R, ComputeSample as S, ComputeWrite as W};

/// Compact 16-byte per-pixel ping-pong SIGMA history record (`half2(vis, age), normalOct, depth, tag`).
const SIGMA_HISTORY_STRIDE: usize = 16;

/// Run the 2-pass NRD SIGMA directional sun shadow denoiser, returning a packed 4 B/px
/// buffer (`packHalf2x16(float2(denoisedVis, shadowReactive))`).
pub(super) fn denoise_sun_shadow(
    g: &mut FrameGraph,
    surface: &DenoiseSurface,
    raw_sun_shadow: Resource,
) -> Resource {
    let (prev_history, next_history) = ping_pong_history(
        g,
        ["NRD SIGMA sun history A", "NRD SIGMA sun history B"],
        [b"SGM_sn_A", b"SGM_sn_B"],
        surface.direct_history_key,
        surface,
        SIGMA_HISTORY_STRIDE,
    );

    // Pass 1: Physical contact-hardening spatial filter (penumbraPx = minHitDist * sin(angle) / pixelWorld).
    let sigma_spatial = rgba16f_image(g, "NRD SIGMA spatial sun visibility + penumbra (RGBA16F)");
    dispatch_fullscreen(
        g,
        PassPhase::Denoise,
        "NRD SIGMA: contact-hardening sun spatial",
        spirv!("sigma_spatial.comp"),
        vec![
            (surface.current, R),
            (surface.config, R),
            (surface.materials, R),
            (surface.lights, R),
            (raw_sun_shadow, R),
            (sigma_spatial, IW),
        ],
        vec![],
    );

    // Pass 2: Penumbra-adaptive temporal stabilization + exact scalar shadow reactive mask.
    let sigma_out = pixel_buffer(g, "NRD SIGMA denoised sun visibility + reactive", 4);
    dispatch_fullscreen(
        g,
        PassPhase::Denoise,
        "NRD SIGMA: temporal sun stabilization",
        spirv!("sigma_temporal.comp"),
        vec![
            (surface.current, R),
            (surface.config, R),
            (surface.materials, R),
            (surface.motion, R),
            (surface.clock, R),
            (surface.depth, S),
            (prev_history, R),
            (sigma_spatial, S),
            (next_history, W),
            (sigma_out, W),
        ],
        vec![],
    );

    sigma_out
}
