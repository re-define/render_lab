//! Standalone ReSTIR mathematical primitives:
//! - Physical flux estimation across all 7 scene light archetypes
//! - Vose O(N) Power Alias Table construction & GPU buffer packing
//! - Reference Pairwise MIS (Bitterli 2022 / NVIDIA RTXDI) math & unbiasedness tests

use crate::render::lights::RenderLight;
use crate::scene::LightKind;
use bytemuck::{Pod, Zeroable};
use std::f32::consts::PI;
use std::sync::Arc;

/// 16-byte std430 alias table entry matching `shaders/lighting/restir/restir_math.slang`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct AliasEntry {
    /// Split probability in `[0, 1]` for picking `index` vs `alias`.
    pub threshold: f32,
    /// Fallback light index selected when `u >= threshold`.
    pub alias: u32,
    /// Exact discrete proposal probability `p(i) = w_i / sum_w` for light `i`.
    pub pdf: f32,
    /// Reserved / alignment padding.
    pub pad: f32,
}

/// Vose O(N) discrete importance-sampling alias table for NVIDIA RTXDI-style light selection.
#[derive(Clone, Debug)]
pub struct AliasTable {
    entries: Vec<AliasEntry>,
    total_weight: f32,
}

impl AliasTable {
    /// Construct an exact O(N) Vose Alias Table from non-negative importance weights.
    ///
    /// If all weights are zero or negative (for example, disabled/black lights), falls back to
    /// uniform sampling across `0..weights.len()` so every light retains non-zero support.
    pub fn from_weights(weights: &[f32]) -> Self {
        let n = weights.len();
        if n == 0 {
            return Self {
                entries: Vec::new(),
                total_weight: 0.0,
            };
        }
        let mut clean = Vec::with_capacity(n);
        let mut total = 0.0f64;
        for &w in weights {
            let v = if w.is_finite() && w > 0.0 {
                f64::from(w)
            } else {
                0.0
            };
            clean.push(v);
            total += v;
        }
        if total <= 0.0 {
            let uniform_pdf = 1.0 / n as f32;
            let entries = (0..n)
                .map(|i| AliasEntry {
                    threshold: 1.0,
                    alias: i as u32,
                    pdf: uniform_pdf,
                    pad: 0.0,
                })
                .collect();
            return Self {
                entries,
                total_weight: n as f32,
            };
        }

        let inv_total = 1.0 / total;
        let scale = n as f64 * inv_total;
        let mut scaled = Vec::with_capacity(n);
        let mut small = Vec::with_capacity(n);
        let mut zero_slots = Vec::new();
        let mut large = Vec::with_capacity(n);
        let mut entries = vec![AliasEntry::default(); n];
        let mut first_nonzero = 0usize;

        for (i, &w) in clean.iter().enumerate() {
            entries[i].pdf = (w * inv_total) as f32;
            let s = w * scale;
            scaled.push(s);
            if w <= 0.0 {
                zero_slots.push(i);
            } else {
                first_nonzero = i;
                if s < 1.0 {
                    small.push(i);
                } else {
                    large.push(i);
                }
            }
        }
        // Pair zero-weight slots FIRST (popped from top of `small`) while `large` has surplus mass.
        small.extend(zero_slots);

        while !small.is_empty() && !large.is_empty() {
            let s_idx = small.pop().unwrap();
            let l_idx = large.pop().unwrap();
            entries[s_idx].threshold = scaled[s_idx].clamp(0.0, 1.0) as f32;
            entries[s_idx].alias = l_idx as u32;
            scaled[l_idx] = (scaled[l_idx] + scaled[s_idx]) - 1.0;
            if scaled[l_idx] < 1.0 {
                small.push(l_idx);
            } else {
                large.push(l_idx);
            }
        }
        for l_idx in large.into_iter().chain(small) {
            if entries[l_idx].pdf <= 0.0 {
                entries[l_idx].threshold = 0.0;
                entries[l_idx].alias = first_nonzero as u32;
            } else {
                entries[l_idx].threshold = 1.0;
                entries[l_idx].alias = l_idx as u32;
            }
        }

        Self {
            entries,
            total_weight: total as f32,
        }
    }

    /// Build a Power Alias Table from extracted CPU [`RenderLight`] entries.
    pub fn from_lights(lights: &[RenderLight]) -> Self {
        let weights: Vec<f32> = lights.iter().map(light_flux).collect();
        Self::from_weights(&weights)
    }

    /// Build a Power Alias Table directly from the packed 64-byte GPU `LightTable` buffer
    /// (first 16 B header followed by `count` × 64 B `GpuLight` records), taking the first
    /// `active_count` entries. Works identically for authored lights and synthetic light banks.
    pub fn from_gpu_light_bytes(bytes: &[u8], active_count: u32) -> Self {
        Self::from_gpu_light_bytes_excluding(bytes, active_count, None)
    }

    /// Build a Power Alias Table from packed 64-byte GPU `LightTable` bytes while optionally
    /// excluding a light index (such as the primary directional sun traced deterministically
    /// outside ReSTIR DI) so remaining lights receive 100% of the proposal probability mass.
    pub fn from_gpu_light_bytes_excluding(
        bytes: &[u8],
        active_count: u32,
        exclude: Option<u32>,
    ) -> Self {
        const HEADER: usize = 16;
        const STRIDE: usize = 64;
        if bytes.len() < HEADER || active_count == 0 {
            return Self::from_weights(&[]);
        }
        let available = (bytes.len() - HEADER) / STRIDE;
        let count = (active_count as usize).min(available);
        let mut weights = Vec::with_capacity(count);
        for i in 0..count {
            if exclude == Some(i as u32) {
                weights.push(0.0);
                continue;
            }
            let base = HEADER + i * STRIDE;
            let words: &[f32; 16] = bytemuck::from_bytes(&bytes[base..base + STRIDE]);
            weights.push(gpu_light_flux(words));
        }
        Self::from_weights(&weights)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[AliasEntry] {
        &self.entries
    }

    /// CPU reference O(1) sampler matching `rtxdiSampleAliasTable` in `restir_math.slang`.
    pub fn sample(&self, u1: f32, u2: f32) -> Option<(usize, f32)> {
        if self.entries.is_empty() {
            return None;
        }
        let n = self.entries.len();
        let idx = ((u1.clamp(0.0, 0.999_999_94)) * n as f32) as usize;
        let idx = idx.min(n - 1);
        let entry = self.entries[idx];
        let picked = if u2 < entry.threshold {
            idx
        } else {
            entry.alias as usize
        };
        Some((picked, self.entries[picked].pdf))
    }

    /// Pack `[count, 0, totalWeightBits, invTotalWeightBits]` header + `AliasEntry[]`
    /// (at least 1 dummy entry so empty tables never create zero-byte Vulkan buffers).
    pub fn gpu_bytes(&self) -> Arc<[u8]> {
        let count = self.entries.len() as u32;
        let inv_total = if self.total_weight > 0.0 {
            1.0 / self.total_weight
        } else {
            0.0
        };
        let header: [u32; 4] = [count, 0, self.total_weight.to_bits(), inv_total.to_bits()];
        let entry_count = self.entries.len().max(1);
        let mut out = Vec::with_capacity(16 + entry_count * size_of::<AliasEntry>());
        out.extend_from_slice(bytemuck::bytes_of(&header));
        if self.entries.is_empty() {
            out.extend_from_slice(bytemuck::bytes_of(&AliasEntry::default()));
        } else {
            out.extend_from_slice(bytemuck::cast_slice(&self.entries));
        }
        Arc::from(out)
    }
}

#[inline]
fn luminance(rgb: [f32; 3]) -> f32 {
    (rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722).max(0.0)
}

/// Physically motivated importance weight (radiant flux proxy) for each of the 7 light kinds.
pub fn light_flux(light: &RenderLight) -> f32 {
    let luma = luminance(light.radiance);
    match light.kind {
        LightKind::Directional => {
            // Directional lights illuminate the entire scene; weight generously relative to local lights.
            let direct = (1.0 - light.sky_fraction).clamp(0.0, 1.0);
            luma * direct * (4.0 * PI)
        }
        LightKind::Hemisphere { .. } => {
            let g_luma = luminance(light.ground_radiance);
            (luma + g_luma) * PI
        }
        LightKind::Point { .. } => luma * (4.0 * PI),
        LightKind::Spot {
            outer_cone_degrees, ..
        } => {
            let cos_outer = outer_cone_degrees.to_radians().cos().clamp(-1.0, 1.0);
            let solid_angle = (2.0 * PI * (1.0 - cos_outer)).max(0.05);
            luma * solid_angle
        }
        LightKind::RectArea {
            width,
            height,
            two_sided,
            ..
        } => {
            let sides = if two_sided { 2.0 } else { 1.0 };
            luma * PI * (width * height).max(1e-4) * sides
        }
        LightKind::DiskArea {
            radius, two_sided, ..
        } => {
            let sides = if two_sided { 2.0 } else { 1.0 };
            luma * PI * (PI * radius * radius).max(1e-4) * sides
        }
        LightKind::TubeArea { length, radius, .. } => {
            let r_eff = radius.max(0.05);
            luma * (2.0 * PI * PI) * r_eff * length.max(1e-3)
        }
    }
}

/// Select the highest-flux directional sun index in packed 64-byte GPU `LightTable` bytes
/// when at least one other active light carries positive flux.
///
/// Splitting the dominant directional sun into dedicated deterministic 1-ray evaluation removes
/// sun-vs-local-light competition variance from ReSTIR DI while keeping total direct lighting
/// strictly unbiased (`E[Sun] + E[ReSTIR(Lights \ {Sun})] == E[All Lights]`).
pub fn primary_directional_sun(bytes: &[u8], active_count: u32) -> Option<u32> {
    const HEADER: usize = 16;
    const STRIDE: usize = 64;
    if bytes.len() < HEADER || active_count < 2 {
        return None;
    }
    let available = (bytes.len() - HEADER) / STRIDE;
    let count = (active_count as usize).min(available);
    if count < 2 {
        return None;
    }
    let mut best_sun: Option<(u32, f32)> = None;
    let mut total_flux = 0.0f32;
    for i in 0..count {
        let base = HEADER + i * STRIDE;
        let words: &[f32; 16] = bytemuck::from_bytes(&bytes[base..base + STRIDE]);
        let flux = gpu_light_flux(words);
        if flux.is_finite() && flux > 0.0 {
            total_flux += flux;
            let kind = words[3].round() as u32;
            if kind == 0 && best_sun.is_none_or(|(_, best)| flux > best) {
                best_sun = Some((i as u32, flux));
            }
        }
    }
    let (sun_idx, sun_flux) = best_sun?;
    // Only split when remaining lights still carry positive flux so AliasTable stays well-defined.
    ((total_flux - sun_flux) > 1e-6).then_some(sun_idx)
}

/// Flux proxy directly from the 64-byte GPU `SceneLight` record (`4 × float4`).
fn gpu_light_flux(w: &[f32; 16]) -> f32 {
    let kind = w[3].round() as u32;
    let luma = luminance([w[8], w[9], w[10]]);
    match kind {
        0 => {
            // Directional: w[11] = sky_fraction
            let direct = (1.0 - w[11]).clamp(0.0, 1.0);
            luma * direct * (4.0 * PI)
        }
        1 => {
            // Point / Sphere
            luma * (4.0 * PI)
        }
        2 => {
            // Spot: w[13] = cos_outer
            let cos_outer = w[13].clamp(-1.0, 1.0);
            let solid_angle = (2.0 * PI * (1.0 - cos_outer)).max(0.05);
            luma * solid_angle
        }
        3 => {
            // RectArea: shape.xyz = tangent * half_w, shape.w = half_h, radiance.w = two_sided
            let half_w = (w[12] * w[12] + w[13] * w[13] + w[14] * w[14]).sqrt();
            let half_h = w[15];
            let area = (4.0 * half_w * half_h).max(1e-4);
            let sides = if w[11] > 0.5 { 2.0 } else { 1.0 };
            luma * PI * area * sides
        }
        4 => {
            // DiskArea: shape.w = radius, radiance.w = two_sided
            let r = w[15];
            let area = (PI * r * r).max(1e-4);
            let sides = if w[11] > 0.5 { 2.0 } else { 1.0 };
            luma * PI * area * sides
        }
        5 => {
            // TubeArea: shape.x = half_len, radiance.w = radius
            let len = (2.0 * w[12]).max(1e-3);
            let r_eff = w[11].max(0.05);
            luma * (2.0 * PI * PI) * r_eff * len
        }
        6 => {
            // Hemisphere: shape.xyz = ground_radiance
            let g_luma = luminance([w[12], w[13], w[14]]);
            (luma + g_luma) * PI
        }
        _ => luma,
    }
}

/// Exact Bitterli (2022) / NVIDIA RTXDI Pairwise MIS weights for canonical confidence `c_canon`
/// and neighbor confidences `c_neighbors`:
/// - `neighbor_mis(c_i, c_canon, m_other, p_i_at_i, p_c_at_i)`
/// - `canonical_pair_term(c_i, c_canon, m_other, p_c_at_c, p_i_at_c)`
///
/// Guarantees exact partition of unity:
/// `m_canon(y) + sum_i m_i(y) == 1.0` for EVERY sample `y` (even when `p_i(y) == 0`).
#[inline]
pub fn pairwise_mis_neighbor(
    c_i: f32,
    c_canon: f32,
    m_other: f32,
    p_i_at_y: f32,
    p_c_at_y: f32,
) -> f32 {
    let m_total = c_canon + m_other;
    if m_total <= 0.0 || c_i <= 0.0 {
        return 0.0;
    }
    let num = m_other * p_i_at_y;
    let denom = num + c_canon * p_c_at_y;
    if denom <= 0.0 {
        return 0.0;
    }
    (c_i / m_total) * (num / denom)
}

#[inline]
pub fn pairwise_mis_canonical_term(
    c_i: f32,
    c_canon: f32,
    m_other: f32,
    p_c_at_y: f32,
    p_i_at_y: f32,
) -> f32 {
    let m_total = c_canon + m_other;
    if m_total <= 0.0 || c_i <= 0.0 {
        return 0.0;
    }
    let num = c_canon * p_c_at_y;
    let denom = m_other * p_i_at_y + num;
    if denom <= 0.0 {
        return 0.0;
    }
    (c_i / m_total) * (num / denom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Light;
    use glam::Mat4;

    #[test]
    fn alias_table_matches_exact_discrete_distribution() {
        let weights = [1000.0f32, 1.0, 25.0, 0.0, 250.0, 4.0, 0.5, 50.0];
        let table = AliasTable::from_weights(&weights);
        assert_eq!(table.len(), weights.len());
        let pdf_sum: f32 = table.entries().iter().map(|e| e.pdf).sum();
        assert!((pdf_sum - 1.0).abs() < 1e-5, "pdf_sum={pdf_sum}");
        assert_eq!(table.entries()[3].pdf, 0.0);

        // Stratified 2D integration over [0, 1)^2 must reproduce exact theoretical probabilities.
        let mut counts = vec![0u64; weights.len()];
        let grid = 256usize;
        for iy in 0..grid {
            let u2 = (iy as f32 + 0.5) / grid as f32;
            for ix in 0..grid {
                let u1 = (ix as f32 + 0.5) / grid as f32;
                let (idx, pdf) = table.sample(u1, u2).unwrap();
                assert!((pdf - table.entries()[idx].pdf).abs() < 1e-6);
                counts[idx] += 1;
            }
        }
        let total_samples = (grid * grid) as f64;
        for (i, &c) in counts.iter().enumerate() {
            let empirical = c as f64 / total_samples;
            let expected = f64::from(table.entries()[i].pdf);
            assert!(
                (empirical - expected).abs() < 2e-3,
                "bin {i}: empirical={empirical}, expected={expected}"
            );
        }
    }

    #[test]
    fn pairwise_mis_satisfies_exact_partition_of_unity_and_zero_support_unbiasedness() {
        let c_canon = 12.0f32;
        let c_neighbors = [10.0f32, 15.0, 8.0, 20.0, 5.0];
        let m_other: f32 = c_neighbors.iter().sum();
        let m_total = c_canon + m_other;

        // Even when 4 out of 5 neighbors have ZERO support for sample y (where naive ReSTIR darkens ~5x),
        // Pairwise MIS weights MUST sum identically to 1.0!
        let p_c = 2.5f32;
        let p_neighbors = [0.0f32, 0.0, 1.2, 0.0, 0.0];
        let mut m_canon = c_canon / m_total;
        let mut m_neighbors_sum = 0.0f32;
        for (&ci, &pi) in c_neighbors.iter().zip(&p_neighbors) {
            m_canon += pairwise_mis_canonical_term(ci, c_canon, m_other, p_c, pi);
            m_neighbors_sum += pairwise_mis_neighbor(ci, c_canon, m_other, pi, p_c);
        }
        assert!(
            ((m_canon + m_neighbors_sum) - 1.0).abs() < 1e-6,
            "partition of unity violated: m_canon={m_canon}, sum_m_i={m_neighbors_sum}"
        );
        // Canonical must retain almost all weight (> 0.85) instead of collapsing to c_canon / m_total = 0.17!
        assert!(m_canon > 0.85, "m_canon={m_canon}");
    }

    #[test]
    fn all_seven_light_kinds_produce_positive_flux_and_matching_gpu_table() {
        let lights = [
            Light::directional([1., 0.9, 0.8], 2.0),
            Light::point([1., 0.7, 0.4], 12.0, 10.0),
            Light::spot([0.9, 0.95, 1.0], 20.0, 12.0, 15.0, 35.0),
            Light::rect_area([1., 1., 1.], 5.0, 2.0, 1.0, 10.0),
            Light::disk_area([0.6, 0.9, 1.0], 8.0, 0.5, 10.0),
            Light::tube_area([1.0, 0.5, 0.2], 6.0, 2.0, 0.1, 10.0),
            Light::hemisphere([0.4, 0.6, 1.0], [0.2, 0.15, 0.1], 1.0),
        ];
        let extracted: Vec<RenderLight> = lights
            .into_iter()
            .enumerate()
            .map(|(i, l)| {
                let mut w = crate::scene::World::default();
                let id = w.spawn(crate::scene::Entity {
                    local: Mat4::IDENTITY,
                    light: Some(Box::new(l)),
                    ..Default::default()
                });
                let snap = crate::render::Snapshot::new(
                    &w,
                    crate::render::Camera::default(),
                    [16, 16],
                    Default::default(),
                )
                .unwrap();
                let mut rl = snap.scene.lights()[0];
                rl.id = id + i as u64;
                rl
            })
            .collect();
        let cpu_table = AliasTable::from_lights(&extracted);
        assert_eq!(cpu_table.len(), 7);
        for (i, entry) in cpu_table.entries().iter().enumerate() {
            assert!(
                entry.pdf > 0.0 && entry.pdf.is_finite(),
                "light {i} pdf={}",
                entry.pdf
            );
        }
        assert!(cpu_table.gpu_bytes().len() == 16 + 7 * 16);
    }

    #[test]
    fn primary_sun_split_excludes_only_dominant_sun_and_never_samples_it() {
        let lights = [
            Light::directional([1.0, 0.88, 0.68], 2.15),
            Light::directional([0.52, 0.70, 1.0], 0.44),
            Light::point([1.0, 0.76, 0.36], 34.0, 26.0),
            Light::point([0.24, 0.82, 1.0], 24.0, 22.0),
        ];
        let mut w = crate::scene::World::default();
        for l in lights {
            w.spawn(crate::scene::Entity {
                local: Mat4::IDENTITY,
                light: Some(Box::new(l)),
                ..Default::default()
            });
        }
        let snap = crate::render::Snapshot::new(
            &w,
            crate::render::Camera::default(),
            [16, 16],
            Default::default(),
        )
        .unwrap();
        let bytes = snap.scene.lights.bytes();
        let count = snap.scene.lights().len() as u32;
        let sun = primary_directional_sun(bytes, count);
        assert_eq!(sun, Some(0));

        let table = AliasTable::from_gpu_light_bytes_excluding(bytes, count, sun);
        assert_eq!(table.entries()[0].pdf, 0.0);
        let pdf_sum: f32 = table.entries().iter().map(|e| e.pdf).sum();
        assert!((pdf_sum - 1.0).abs() < 1e-5, "pdf_sum={pdf_sum}");
        for iy in 0..128 {
            let u2 = (iy as f32 + 0.5) / 128.0;
            for ix in 0..128 {
                let u1 = (ix as f32 + 0.5) / 128.0;
                let (picked, pdf) = table.sample(u1, u2).unwrap();
                assert_ne!(picked, 0, "excluded primary sun must never be sampled");
                assert!(pdf > 0.0);
            }
        }
    }
}
