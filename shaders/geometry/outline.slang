#pragma once
#include "common/math.slang"

struct OutlineCamera {
    float4x4 vp;
    float4 eye;
    float2 screen;
    float width;
    float depthBiasNdc;
};

[[vk::binding(0, 0)]] StructuredBuffer<float4> vertices;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> faces;
[[vk::binding(2, 0)]] StructuredBuffer<OutlineCamera> cameraBuf;
[[vk::binding(3, 0)]] StructuredBuffer<float4x4> instanceModelBuf;

inline uint groupIndex(uint3 groupID) {
    return groupID.x + groupID.y * 32768u;
}

inline float3 position(uint v) {
    return mul(instanceModelBuf[0], float4(vertices[2u * v].xyz, 1.0)).xyz;
}

inline float2 unitOrZero(float2 v) {
    return v * rsqrt(max(dot(v, v), 1e-18));
}

inline bool front(float3 a, float3 b, float3 c) {
    return dot(cross(b - a, c - a), cameraBuf[0].eye.xyz - a) > 0.0;
}

inline float4 expandPixel(float4 clip, float2 unitPixel) {
    OutlineCamera cam = cameraBuf[0];
    clip.xy += unitPixel * (2.0 * cam.width / cam.screen) * clip.w;
    clip.z -= cam.depthBiasNdc * clip.w;
    return clip;
}
