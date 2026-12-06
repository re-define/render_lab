#pragma once
#include "common/math.slang"

// The W channels carry unmodified UVs through both mesh skinning and static BVH packing.
struct HitMaterial {
    float4 diffuse;
    float4 emission;
    uint4 tex;
    uint4 program;
    uint4 mr;
    uint4 coords;
    float4 physicalEmission;
};

[[vk::binding(GI_MATERIALS, 0)]] StructuredBuffer<uint4> hitWords;
[[vk::binding(GI_TEXELS, 0)]] StructuredBuffer<uint> hitTexels;

#define PBR_TEXELS hitTexels
#include "common/pbr_diffuse.slang"

inline float3 hitTexel(uint3 region, int2 coord) {
    int2 size = int2(region.yz);
    int2 p = (coord % size + size) % size;
    float3 c = unpackUnorm4x8(hitTexels[region.x + uint(p.y) * region.y + uint(p.x)]).rgb;
    return surfaceLinear(c);
}

inline HitMaterial hitMaterial(uint id) {
    uint base = 7u * id;
    HitMaterial m;
    m.diffuse = asfloat(hitWords[base]);
    m.emission = asfloat(hitWords[base + 1u]);
    m.tex = hitWords[base + 2u];
    m.program = hitWords[base + 3u];
    m.mr = hitWords[base + 4u];
    m.coords = hitWords[base + 5u];
    m.physicalEmission = asfloat(hitWords[base + 6u]);
    return m;
}

inline float3 sampleHitTexture(uint3 region, float2 uv) {
    float2 coord = frac(uv) * float2(region.yz) - 0.5;
    int2 p = int2(floor(coord));
    float2 f = frac(coord);
    return lerp(
        lerp(hitTexel(region, p), hitTexel(region, p + int2(1, 0)), f.x),
        lerp(hitTexel(region, p + int2(0, 1)), hitTexel(region, p + int2(1, 1)), f.x),
        f.y
    );
}

struct HitResponse {
    float3 diffuse;
    float3 emission;
};

inline HitResponse shadeGiHit(float2 uv, float2 uv2, uint tintValue, HitMaterial m, float nDotV) {
    float2 mr = pbrFactors(float2(asfloat(m.mr.w), m.emission.w), m.mr.xyz, (m.coords.x & 1u) != 0u ? uv2 : uv);
    float3 physical = m.physicalEmission.rgb;
    if (m.coords.z != 0u) physical *= sampleHitTexture(m.coords.yzw, (m.coords.x & 2u) != 0u ? uv2 : uv);
    float3 emitted = physical + m.emission.rgb;
    uint model = asuint(m.diffuse.w);
    bool palette = pbrPalette(m.mr.xyz);
    float3 base = m.diffuse.rgb * unpackUnorm4x8(tintValue).rgb * (palette ? pbrPaletteColor(m.mr.xyz, uv) : float3(1.0));
    HitResponse res;
    if (model == 1u) {
        float3 v[16];
        for (uint j = 0u; j < m.program.y; ++j) {
            uint4 op = hitWords[m.program.x + j];
            switch (op.x) {
                case 0u: v[j] = asfloat(op.yzw); break;
                case 1u: v[j] = sampleHitTexture(op.yzw, uv); break;
                case 2u: v[j] = float3(dot(v[op.y], float3(0.2126, 0.7152, 0.0722))); break;
                case 3u: v[j] = v[op.y] * v[op.z]; break;
                case 4u: v[j] = v[op.y] + v[op.z]; break;
                default: v[j] = lerp(v[op.y], v[op.z], saturate(v[op.w])); break;
            }
        }
        res.diffuse = pbrDiffuse(base * v[m.program.z], mr, nDotV);
        res.emission = emitted + v[m.program.w];
        return res;
    }
    float3 tint = palette ? base : base * sampleHitTexture(m.tex.xyz, uv);
    if (model == 2u) {
        res.diffuse = float3(0.0);
        res.emission = emitted + tint;
        return res;
    }
    res.diffuse = pbrDiffuse(tint, mr, nDotV);
    res.emission = emitted;
    return res;
}
