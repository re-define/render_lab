#pragma once

inline float3 shadeSceneToonDirect(float3 albedo, float3 position, float3 N, float sunShadow = 1.0) {
    float3 result = float3(0.0);
    uint count = sceneLightHeader().x;
    for (uint i = 0u; i < count; ++i) {
        SceneLight light = sceneLightAt(i);
        uint kind = sceneLightKind(light);
        result += ambientFill(light, N);
        if (kind == LIGHT_KIND_HEMISPHERE) continue;
        float3 L;
        float distanceToLight;
        float3 energy = lightAt(light, position, L, distanceToLight);
        float cosine = dot(N, L);
        float vis = kind == LIGHT_KIND_DIRECTIONAL ? sunShadow : 1.0;
        result += (energy * vis) * (cosine > 0.7 ? 0.42 : cosine > 0.3 ? 0.24 : cosine > 0.0 ? 0.08 : 0.0);
    }
    return albedo * result;
}

inline float3 shadeSceneToon(float3 albedo, float3 position, float3 N, float sunShadow = 1.0) {
    return albedo * 0.16 + shadeSceneToonDirect(albedo, position, N, sunShadow);
}
