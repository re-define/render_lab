#pragma once
#include "common/math.slang"
#include "common/pbr_model.slang"

// Factors are linear. Metallic-roughness maps use glTF G (roughness), B (metallic).
inline bool pbrPalette(uint3 region) {
    return (region.z & 0x80000000u) != 0u;
}

inline uint pbrTag(uint3 region, float2 uv) {
    return uint(clamp(round(uv.x), 0.0, float(region.y - 1u)));
}

inline float3 pbrPaletteColor(uint3 region, float2 uv) {
    float3 c = unpackUnorm4x8(PBR_TEXELS[region.x + pbrTag(region, uv)]).rgb;
    return surfaceLinear(c);
}

inline float2 pbrFactors(float2 factors, uint3 region, float2 uv) {
    if (region.y == 0u) return factors;
    if (pbrPalette(region)) {
        return factors * unpackUnorm4x8(PBR_TEXELS[region.x + region.y + pbrTag(region, uv)]).bg;
    }
    int2 size = int2(region.yz);
    float2 coord = frac(uv) * float2(size) - 0.5;
    float2 f = frac(coord);
    int2 p = int2(floor(coord));
    float2 taps[4];
    for (int i = 0; i < 4; ++i) {
        int2 q = ((p + int2(i & 1, i >> 1)) % size + size) % size;
        taps[i] = unpackUnorm4x8(PBR_TEXELS[region.x + uint(q.y) * region.y + uint(q.x)]).bg;
    }
    return factors * lerp(lerp(taps[0], taps[1], f.x), lerp(taps[2], taps[3], f.x), f.y);
}

// Barycentric-prefiltered SurfacePalette sampling shared by both visibility resolve and ReSTIR surface build:
// - Fast 1-tap path when all 3 triangle vertices share the same palette tag (sharp close-ups).
// - Smooth decoded linear albedo + (metallic, roughness) blend across mixed-tag coarse Cluster LOD triangles,
//   eliminating ghost intermediate indices and sub-pixel Voronoi material pops under TAA jitter.
inline void samplePbrPaletteBary(
    uint3 region,
    float2 factors,
    float2 uv[3],
    float3 bary,
    out float3 paletteColor,
    out float2 paletteMr
) {
    uint t0 = pbrTag(region, uv[0]);
    uint t1 = pbrTag(region, uv[1]);
    uint t2 = pbrTag(region, uv[2]);
    if (t0 == t1 && t1 == t2) {
        paletteColor = surfaceLinear(unpackUnorm4x8(PBR_TEXELS[region.x + t0]).rgb);
        paletteMr = factors * unpackUnorm4x8(PBR_TEXELS[region.x + region.y + t0]).bg;
        return;
    }
    float3 w = max(bary, float3(0.0));
    float wSum = w.x + w.y + w.z;
    w = wSum > 1e-6 ? (w / wSum) : float3(1.0 / 3.0);
    float3 c0 = surfaceLinear(unpackUnorm4x8(PBR_TEXELS[region.x + t0]).rgb);
    float3 c1 = surfaceLinear(unpackUnorm4x8(PBR_TEXELS[region.x + t1]).rgb);
    float3 c2 = surfaceLinear(unpackUnorm4x8(PBR_TEXELS[region.x + t2]).rgb);
    float2 m0 = unpackUnorm4x8(PBR_TEXELS[region.x + region.y + t0]).bg;
    float2 m1 = unpackUnorm4x8(PBR_TEXELS[region.x + region.y + t1]).bg;
    float2 m2 = unpackUnorm4x8(PBR_TEXELS[region.x + region.y + t2]).bg;
    paletteColor = c0 * w.x + c1 * w.y + c2 * w.z;
    paletteMr = factors * (m0 * w.x + m1 * w.y + m2 * w.z);
}

// Diffuse share after the roughness-aware Schlick Fresnel term; emissive light is independent.
inline float3 pbrDiffuse(float3 base, float2 mr, float nDotV) {
    base = saturate(base);
    float3 f0 = surfaceF0(base, mr.x);
    float3 F = diffuseFresnel(f0, mr.y, nDotV);
    return base * (1.0 - mr.x) * (1.0 - F);
}
