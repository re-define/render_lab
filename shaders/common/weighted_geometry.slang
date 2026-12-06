#pragma once
#include "common/math.slang"

struct WeightedVertex {
    float4 p;
    float4 n;
    uint4 joints;
    float4 weights;
};

inline float4x4 skeletalTransform(WeightedVertex v, float4x4* pose, uint base) {
    float total = dot(v.weights, float4(1.0));
    if (total <= 0.0) return pose[base + 1u];
    float4x4 blend = float4x4(0.0);
    for (uint j = 0u; j < 4u; ++j) {
        if (v.weights[j] != 0.0) {
            blend = blend + pose[base + 2u + v.joints[j]] * v.weights[j];
        }
    }
    return blend * (1.0 / total);
}
