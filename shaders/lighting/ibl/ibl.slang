#pragma once
#include "common/math.slang"

struct IblControlsData {
    float4x4 inverseVP;
    float4 cameraEye;
    float4 controls; // exposure multiplier, yaw, display channel
    uint4 dimensions;
};

[[vk::binding(IBL_TABLES, 0)]] StructuredBuffer<uint> iblTable;
[[vk::binding(IBL_CONFIG, 0)]] StructuredBuffer<IblControlsData> iblControlsBuf;

inline float3 iblRotate(float3 direction) {
    float yaw = iblControlsBuf[0].controls.y;
    float c = cos(yaw);
    float s = sin(yaw);
    return float3(c * direction.x - s * direction.z, direction.y, s * direction.x + c * direction.z);
}

inline float3 iblTexel(uint offset, int w, int2 xy) {
    int x = xy.x & (w - 1);
    int y = clamp(xy.y, 0, w / 2 - 1);
    uint word = offset + 2u * uint(y * w + x);
    return float3(unpackHalf2x16(iblTable[word]), unpackHalf2x16(iblTable[word + 1u]).x);
}

inline float3 iblSample(uint header, float3 direction) {
    uint offset = iblTable[header];
    int w = int(iblTable[header + 1u]);
    float3 d = iblRotate(direction);
    // Avoid undefined atan2(0, 0) at the poles.
    float turn = abs(d.x) + abs(d.z) > 1e-7 ? atan2(d.z, d.x) * 0.159154943 : 0.0;
    float2 uv = float2(turn + 0.5, acos(clamp(d.y, -1.0, 1.0)) * 0.318309886);
    float2 coordinate = uv * float2(w, w / 2) - 0.5;
    int2 p = int2(floor(coordinate));
    float2 f = frac(coordinate);
    return lerp(
        lerp(iblTexel(offset, w, p), iblTexel(offset, w, p + int2(1, 0)), f.x),
        lerp(iblTexel(offset, w, p + int2(0, 1)), iblTexel(offset, w, p + int2(1, 1)), f.x),
        f.y
    );
}

inline float2 iblBrdf(float2 nvRoughness) {
    uint start = iblTable[2];
    int w = int(iblTable[3]);
    float2 p = clamp(nvRoughness * float(w) - 0.5, float2(0.0), float2(w - 1));
    int2 a = int2(p);
    int2 b = min(a + int2(1, 1), int2(w - 1, w - 1));
    float2 f = frac(p);
    return lerp(
        lerp(unpackHalf2x16(iblTable[start + uint(a.y * w + a.x)]), unpackHalf2x16(iblTable[start + uint(a.y * w + b.x)]), f.x),
        lerp(unpackHalf2x16(iblTable[start + uint(b.y * w + a.x)]), unpackHalf2x16(iblTable[start + uint(b.y * w + b.x)]), f.x),
        f.y
    );
}

inline float3 iblToneMap(float3 radiance) {
    float3 x = max(radiance, float3(0.0)) * iblControlsBuf[0].controls.x;
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}
