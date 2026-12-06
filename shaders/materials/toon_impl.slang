#pragma once

inline float3 shadeToon(float3 albedo, float3 N, float3 V, float3 L, float2 parameters) {
    float nl = max(dot(N, L), 0.0);
    return albedo * (nl > 0.7 ? 1.0 : nl > 0.3 ? 0.64 : 0.32);
}
