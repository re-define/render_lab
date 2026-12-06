#pragma once

// World-space shading normal, ray parameter, interpolated UV and GI material slot.
struct SceneRayHit {
    float3 normal;
    float distance;
    float2 uv;
    uint material;
    float2 secondaryUv;
    uint tint;
};
