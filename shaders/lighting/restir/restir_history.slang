#pragma once
#include "lighting/restir/restir_types.slang"
#include "lighting/restir/restir_math.slang"

// 96-byte (6 x uint4) spatiotemporal history per pixel for NVIDIA RTXDI + SVGF 2.0:
//   uint4[0]         = frame counter
//   uint4[1 + 6*i+0] = normal.xyz, tag
//   uint4[1 + 6*i+1] = DiReservoir words 0..3 (lightData, uvData, weightSum, targetPdf)
//   uint4[1 + 6*i+2] = DiReservoir words 4..7 (M, flags, reserved0, reserved1)
//   uint4[1 + 6*i+3] = diffuseColor (rgb, luma)
//   uint4[1 + 6*i+4] = specularColor (rgb, luma)
//   uint4[1 + 6*i+5] = momentsDepth (m1_diff, m2_diff, age, depth)
struct PreviousHistory {
    float3 normal;
    uint tag;
    DiReservoir reservoir;
    float4 diffColor;
    float4 specColor;
    float3 moments; // m1, m2, age
    float depth;
};

#ifdef WRITE_HISTORY
[[vk::binding(RESTIR_HISTORY, 0)]] RWStructuredBuffer<uint4> restirHistoryRaw;
#else
[[vk::binding(RESTIR_HISTORY, 0)]] StructuredBuffer<uint4> restirHistoryRaw;
#endif

inline uint4 restirHistoryFrame() {
    return restirHistoryRaw[0];
}

inline PreviousHistory loadPrevious(uint index) {
    uint base = 1u + 6u * index;
    uint4 w0 = restirHistoryRaw[base];
    uint4 w1 = restirHistoryRaw[base + 1u];
    uint4 w2 = restirHistoryRaw[base + 2u];
    uint4 w3 = restirHistoryRaw[base + 3u];
    uint4 w4 = restirHistoryRaw[base + 4u];
    uint4 w5 = restirHistoryRaw[base + 5u];
    PreviousHistory p;
    p.normal = asfloat(w0.xyz);
    p.tag = w0.w;
    p.reservoir.lightData = w1.x;
    p.reservoir.uvData = w1.y;
    p.reservoir.weightSum = asfloat(w1.z);
    p.reservoir.targetPdf = asfloat(w1.w);
    p.reservoir.M = asfloat(w2.x);
    p.reservoir.flags = w2.y;
    p.reservoir.reserved0 = w2.z;
    p.reservoir.reserved1 = w2.w;
    p.diffColor = asfloat(w3);
    p.specColor = asfloat(w4);
    p.moments = asfloat(w5.xyz);
    p.depth = asfloat(w5.w);
    return p;
}

#ifdef WRITE_HISTORY
inline void storeHistoryFrameX(uint value) {
    restirHistoryRaw[0].x = value;
}

inline void storePrevious(uint index, PreviousHistory p) {
    uint base = 1u + 6u * index;
    restirHistoryRaw[base] = uint4(asuint(p.normal), p.tag);
    restirHistoryRaw[base + 1u] = uint4(
        p.reservoir.lightData,
        p.reservoir.uvData,
        asuint(p.reservoir.weightSum),
        asuint(p.reservoir.targetPdf)
    );
    restirHistoryRaw[base + 2u] = uint4(
        asuint(p.reservoir.M),
        p.reservoir.flags,
        p.reservoir.reserved0,
        p.reservoir.reserved1
    );
    restirHistoryRaw[base + 3u] = asuint(p.diffColor);
    restirHistoryRaw[base + 4u] = asuint(p.specColor);
    restirHistoryRaw[base + 5u] = uint4(asuint(p.moments), asuint(p.depth));
}
#endif
