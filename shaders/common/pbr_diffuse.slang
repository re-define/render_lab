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

// Diffuse share after the roughness-aware Schlick Fresnel term; emissive light is independent.
inline float3 pbrDiffuse(float3 base, float2 mr, float nDotV) {
    base = saturate(base);
    float3 f0 = surfaceF0(base, mr.x);
    float3 F = diffuseFresnel(f0, mr.y, nDotV);
    return base * (1.0 - mr.x) * (1.0 - F);
}
