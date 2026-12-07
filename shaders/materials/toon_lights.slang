#pragma once

inline float3 shadeSceneToon(float3 albedo, float3 position, float3 N, float sunShadow = 1.0) {
    float3 result = float3(0.16);
    uint count = sceneLightHeader().x;
    for (uint i = 0u; i < count; ++i) {
        SceneLight light = sceneLightAt(i);
        float3 L;
        float distanceToLight;
        float3 energy = lightAt(light, position, L, distanceToLight);
        result += skyEnergy(light) * (0.48 + 0.52 * max(N.y, 0.0));
        float cosine = dot(N, L);
        float vis = light.positionKind.w < 0.5 ? sunShadow : 1.0;
        result += (energy * vis) * (cosine > 0.7 ? 0.42 : cosine > 0.3 ? 0.24 : cosine > 0.0 ? 0.08 : 0.0);
    }
    return albedo * result;
}
