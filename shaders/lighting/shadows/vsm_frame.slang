#pragma once

static const uint VSM_LEVELS = 5u;
static const uint VSM_LIT = 0xffffffffu;

struct ShadowFrameData {
    float4x4 worldToSun;
    float4x4 inverseVP;
    int4 levels[5];    // absolute page origin and the width of one page in metres
    uint4 limits;      // virtual grid side, physical page side, pool capacity, update budget
    float4 viewCenter; // unsnapped light-space eye, for continuous clipmap transitions
};

[[vk::binding(VSM_FRAME, 0)]] StructuredBuffer<ShadowFrameData> shadowFrameBuf;

inline float pageWidth(uint l) {
    return asfloat(shadowFrameBuf[0].levels[l].z);
}

inline uint pageId(int2 absolute, uint l) {
    int2 p = absolute - shadowFrameBuf[0].levels[l].xy;
    uint n = shadowFrameBuf[0].limits.x;
    if (any(p < int2(0, 0)) || any(p >= int2(int(n), int(n)))) return VSM_LIT;
    return l * n * n + uint(p.y) * n + uint(p.x);
}

inline uint firstLevel(float2 xy) {
    for (uint l = 0u; l + 1u < VSM_LEVELS; ++l) {
        float2 d = abs(xy - shadowFrameBuf[0].viewCenter.xy) / pageWidth(l);
        if (max(d.x, d.y) < float(shadowFrameBuf[0].limits.x) * 0.5 - 1.0) return l;
    }
    return VSM_LEVELS - 1u;
}

inline float3 worldPoint(float2 uv, float z) {
    float4 p = mul(shadowFrameBuf[0].inverseVP, float4(uv * 2.0 - 1.0, z, 1.0));
    return p.xyz / p.w;
}

inline uint orderedDepth(float z) {
    uint bits = asuint(z);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
}

// This footprint lives inside the level's positive local coordinate system.
inline bool footprint(float2 xy, uint l, out int2 base, out float2 weight) {
    float2 texel = (xy / pageWidth(l) - float2(shadowFrameBuf[0].levels[l].xy)) * float(shadowFrameBuf[0].limits.y) - 0.5;
    base = int2(floor(texel));
    weight = frac(texel);
    int limit = int(shadowFrameBuf[0].limits.x * shadowFrameBuf[0].limits.y);
    return all(base >= int2(0, 0)) && all(base + int2(1, 1) < int2(limit, limit));
}

inline uint virtualTexel(int2 texel, uint l) {
    uint2 p = uint2(texel) / shadowFrameBuf[0].limits.y;
    uint n = shadowFrameBuf[0].limits.x;
    return (l * n + p.y) * n + p.x;
}
