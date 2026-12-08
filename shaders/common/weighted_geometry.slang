#pragma once
#include "common/math.slang"

struct WeightedVertex {
    float4 p;
    float4 n;
    uint4 joints;
    float4 weights;
};

// UE5 Nanite Skeleton compact affine bone transform (48 bytes = 3 x float4, row-major).
// Operates in object/mesh space for BOTH articulated cluster skeletons and foliage wind rigs.
struct BonePose {
    float4 r0;
    float4 r1;
    float4 r2;
};

inline BonePose identityBonePose() {
    BonePose b;
    b.r0 = float4(1.0, 0.0, 0.0, 0.0);
    b.r1 = float4(0.0, 1.0, 0.0, 0.0);
    b.r2 = float4(0.0, 0.0, 1.0, 0.0);
    return b;
}

inline float3 mulBonePoint(BonePose b, float3 p) {
    float4 q = float4(p, 1.0);
    return float3(dot(b.r0, q), dot(b.r1, q), dot(b.r2, q));
}

inline BonePose mulBonePose(BonePose a, BonePose b) {
    float4 c0 = float4(b.r0.x, b.r1.x, b.r2.x, 0.0);
    float4 c1 = float4(b.r0.y, b.r1.y, b.r2.y, 0.0);
    float4 c2 = float4(b.r0.z, b.r1.z, b.r2.z, 0.0);
    float4 c3 = float4(b.r0.w, b.r1.w, b.r2.w, 1.0);
    BonePose o;
    o.r0 = float4(dot(a.r0, c0), dot(a.r0, c1), dot(a.r0, c2), dot(a.r0, c3));
    o.r1 = float4(dot(a.r1, c0), dot(a.r1, c1), dot(a.r1, c2), dot(a.r1, c3));
    o.r2 = float4(dot(a.r2, c0), dot(a.r2, c1), dot(a.r2, c2), dot(a.r2, c3));
    return o;
}

inline float4x4 bonePoseToMat4(BonePose b) {
    return float4x4(b.r0, b.r1, b.r2, float4(0.0, 0.0, 0.0, 1.0));
}

inline float3x3 bonePoseMat3(BonePose b) {
    return float3x3(b.r0.xyz, b.r1.xyz, b.r2.xyz);
}

// Unified object-space linear blend skinning from a BDA BonePose palette.
inline BonePose blendBonePose(WeightedVertex v, BonePose* palette, uint base) {
    float total = dot(v.weights, float4(1.0));
    if (total <= 0.0) return identityBonePose();
    BonePose b;
    b.r0 = float4(0.0);
    b.r1 = float4(0.0);
    b.r2 = float4(0.0);
    [unroll]
    for (uint j = 0u; j < 4u; ++j) {
        float w = v.weights[j];
        if (w != 0.0) {
            BonePose m = palette[base + v.joints[j]];
            b.r0 += m.r0 * w;
            b.r1 += m.r1 * w;
            b.r2 += m.r2 * w;
        }
    }
    float inv = 1.0 / total;
    b.r0 *= inv;
    b.r1 *= inv;
    b.r2 *= inv;
    return b;
}

// Unified object-space linear blend skinning from a descriptor-bound StructuredBuffer<BonePose>.
// Returns false when total weight <= 0 so callers can fall back to their unweighted model matrix.
inline bool blendBonePoseRaw(
    uint4 joints,
    float4 weights,
    StructuredBuffer<BonePose> palette,
    uint base,
    out BonePose outPose
) {
    float total = dot(weights, float4(1.0));
    if (total <= 0.0) {
        outPose = identityBonePose();
        return false;
    }
    BonePose b;
    b.r0 = float4(0.0);
    b.r1 = float4(0.0);
    b.r2 = float4(0.0);
    [unroll]
    for (uint j = 0u; j < 4u; ++j) {
        float w = weights[j];
        if (w != 0.0) {
            BonePose m = palette[base + joints[j]];
            b.r0 += m.r0 * w;
            b.r1 += m.r1 * w;
            b.r2 += m.r2 * w;
        }
    }
    float inv = 1.0 / total;
    b.r0 *= inv;
    b.r1 *= inv;
    b.r2 *= inv;
    outPose = b;
    return true;
}

inline BonePose blendBonePoseBuf(WeightedVertex v, StructuredBuffer<BonePose> palette, uint base) {
    BonePose outPose;
    blendBonePoseRaw(v.joints, v.weights, palette, base, outPose);
    return outPose;
}
