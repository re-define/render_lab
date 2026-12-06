#pragma once
#include "common/math.slang"
#include "common/pbr_model.slang"
#include "materials/surface.slang"

// Shared by opaque/masked compute resolve and sorted transparent layers.
// Expects `StructuredBuffer<uint> texels` (or `ATLAS_TEXELS` macro) in scope.
#ifndef ATLAS_TEXELS
#define ATLAS_TEXELS texels
#endif

inline float3 sampleMap(uint3 image, float2 uv, bool srgb) {
    float2 q = frac(uv) * float2(image.yz) - 0.5;
    int2 base = int2(floor(q));
    int2 size = int2(image.yz);
    float3 taps[4];
    for (int k = 0; k < 4; ++k) {
        int2 t = ((base + int2(k & 1, k >> 1)) % size + size) % size;
        float3 value = unpackUnorm4x8(ATLAS_TEXELS[image.x + uint(t.y) * image.y + uint(t.x)]).rgb;
        taps[k] = srgb ? surfaceLinear(value) : value;
    }
    return lerp(lerp(taps[0], taps[1], frac(q.x)), lerp(taps[2], taps[3], frac(q.x)), frac(q.y));
}

inline float3 surfaceResponse(
    Item item,
    uint primitive,
    float3 pos[3],
    float2 uv[3],
    float3 bary,
    inout float3 N,
    inout float2 mrUv,
    out float2 secondaryUv
) {
    SurfaceCamera cam = surfaceCameraBuf[0];
    secondaryUv = interp2(uv, bary);
    if (cam.surfaceMaps == 0xffffffffu) return float3(0.0);
    uint4* table = (uint4*)packU64(surfaceAddrs[cam.surfaceMaps]);
    uint row = item.obj.mr.w * 3u;
    uint4 normal = table[row];
    uint4 emissive = table[row + 1u];
    float3 emission = asfloat(table[row + 2u].xyz);
    float2 uv2[3] = { uv[0], uv[1], uv[2] };
    float4 tangent = float4(0.0);
    uint attr = (item.appearance.w & 0x7fffffffu) >> 5u;
    if (attr != 0u && item.refs.w == 0u) {
        uint* values = (uint*)packU64(surfaceAddrs[attr - 1u]);
        uint* index = (uint*)packU64(surfaceAddrs[item.refs.y]);
        for (uint j = 0u; j < 3u; ++j) {
            uint v = index[primitive * 4u + j] * 6u;
            uv2[j] = asfloat(uint2(values[v], values[v + 1u]));
            tangent += bary[j] * asfloat(uint4(values[v + 2u], values[v + 3u], values[v + 4u], values[v + 5u]));
        }
    }
    secondaryUv = interp2(uv2, bary);
    if ((emissive.w & 1u) != 0u) mrUv = secondaryUv;
    if (normal.y != 0u) {
        float2 coords[3] = { uv[0], uv[1], uv[2] };
        if ((emissive.w & 2u) != 0u) {
            coords[0] = uv2[0];
            coords[1] = uv2[1];
            coords[2] = uv2[2];
        }
        float2 a = coords[1] - coords[0];
        float2 b = coords[2] - coords[0];
        float det = a.x * b.y - b.x * a.y;
        float3 dp = pos[1] - pos[0];
        float3 dq = pos[2] - pos[0];
        float3 T = sign(det) * (dp * b.y - dq * a.y);
        float3 B = sign(det) * (dq * a.x - dp * a.x);
        float handed = sign(dot(cross(N, T), B));
        if (abs(tangent.w) > 0.5 && (item.appearance.w >> 31u) == 0u) {
            float3x3 m3 = mat3FromMat4(item.obj.model);
            T = mul(m3, tangent.xyz);
            handed = sign(tangent.w * determinant(m3));
        }
        T -= N * dot(N, T);
        if (dot(T, T) > 1e-12 && handed != 0.0) {
            T = normalize(T);
            float3 local = sampleMap(normal.xyz, interp2(coords, bary), false) * 2.0 - 1.0;
            local.xy *= asfloat(normal.w);
            float3 mapped = T * local.x + cross(N, T) * handed * local.y + N * local.z;
            if (dot(mapped, mapped) > 1e-12) N = normalize(mapped);
        }
    }
    if (emissive.y != 0u) {
        emission *= sampleMap(emissive.xyz, (emissive.w & 4u) != 0u ? secondaryUv : interp2(uv, bary), true);
    }
    return emission;
}
