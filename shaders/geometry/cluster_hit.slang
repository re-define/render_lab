#pragma once
#include "geometry/cluster.slang"
#include "geometry/cluster_coverage.slang"

inline uint2 hitPixel(View view) {
    float3 hit = WorldRayOrigin() + RayTCurrent() * WorldRayDirection();
    float4 clip = mul(view.vp, float4(hit, 1.0));
    float2 uv = clip.xy / max(abs(clip.w), 1e-6) * 0.5 + 0.5;
    // Signed pixel coordinates extend the same stable mask beyond the viewport.
    return uint2(int2(floor(uv * float2(view.screen.xy))));
}

inline bool coveredHit(uint2 transition, View view) {
    return coversLod(hitPixel(view), transition);
}
