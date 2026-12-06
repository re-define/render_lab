#pragma once

// Project the occupied box, clipping straddling edges at the Reverse-Z near plane (h.z == h.w).
inline uint4 brickScreenBounds(float4x4 clip, uint3 lo, uint3 hi, float2 pixels, out float nearest) {
    float2 low = float2(1.0, 1.0);
    float2 high = float2(-1.0, -1.0);
    float maxDepth = 0.0;
    float maxNear = -1.0;
    float maxFar = -1.0;
    bool clipped = false;
    for (uint k = 0u; k < 8u; ++k) {
        uint3 bits = (uint3(k) >> uint3(0u, 1u, 2u)) & 1u;
        float3 corner = lerp(float3(lo), float3(hi), float3(bits));
        float4 h = mul(clip, float4(corner, 1.0));
        float sNear = h.w - h.z;
        maxNear = max(maxNear, sNear);
        maxFar = max(maxFar, h.z);
        if (h.w <= 0.0 || sNear <= 0.0) {
            clipped = true;
            continue;
        }
        float3 ndc = h.xyz / h.w;
        low = min(low, ndc.xy);
        high = max(high, ndc.xy);
        maxDepth = max(maxDepth, clamp(ndc.z, 0.0, 1.0));
    }
    if (maxNear <= 0.0 || maxFar <= 0.0) {
        nearest = 0.0;
        return uint4(0u);
    }
    if (clipped) {
        // Clip the box's 12 edges against the near plane (h.w - h.z == 0). A branch crossing
        // that plane need not enqueue the entire viewport.
        for (uint axis = 0u; axis < 3u; ++axis) {
            for (uint k = 0u; k < 4u; ++k) {
                uint3 bits = uint3(0u);
                bits[(axis + 1u) % 3u] = k & 1u;
                bits[(axis + 2u) % 3u] = k >> 1u;
                float4 a = mul(clip, float4(lerp(float3(lo), float3(hi), float3(bits)), 1.0));
                bits[axis] = 1u;
                float4 b = mul(clip, float4(lerp(float3(lo), float3(hi), float3(bits)), 1.0));
                float sa = a.w - a.z;
                float sb = b.w - b.z;
                if ((sa > 0.0) == (sb > 0.0)) continue;
                float4 nearPoint = lerp(a, b, sa / (sa - sb));
                if (nearPoint.w <= 0.0) {
                    low = float2(-1.0, -1.0);
                    high = float2(1.0, 1.0);
                } else {
                    float2 p = nearPoint.xy / nearPoint.w;
                    low = min(low, p);
                    high = max(high, p);
                }
            }
        }
    }
    // Include every pixel center inside the continuous bounds. Rounding up to
    // pixel edges keeps the proxy conservative with no fractional guard band.
    float2 a = clamp(ceil((low * 0.5 + 0.5) * pixels - 0.504), float2(0.0, 0.0), pixels);
    float2 z = clamp(floor((high * 0.5 + 0.5) * pixels - 0.496) + 1.0, float2(0.0, 0.0), pixels);
    nearest = clipped ? 1.0 : min(1.0, asfloat(asuint(maxDepth) + 16u));
    return uint4(uint2(a), uint2(max(z - a, float2(0.0, 0.0))));
}
