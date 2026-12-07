#pragma once

// Shared direct response for the visibility resolve and transparent forward shading.
inline float3 shadeScenePbr(
    float3 albedo,
    float3 position,
    float3 N,
    float3 V,
    float2 mr,
    float transmission,
    float sunShadow = 1.0
) {
    float3 result = albedo * 0.14;
    uint count = sceneLightHeader().x;
    for (uint i = 0u; i < count; ++i) {
        SceneLight light = sceneLightAt(i);
        float3 L;
        float distanceToLight;
        float3 energy = lightAt(light, position, L, distanceToLight);
        result += albedo * (1.0 - mr.x) * skyEnergy(light) * (0.48 + 0.52 * max(N.y, 0.0));
        if ((dot(N, L) > 0.0 || transmission > 0.0) && any(energy > float3(0.0))) {
            // Directional sun shadow modulates direct sun lighting only (not sky ambient or point lights).
            float vis = light.positionKind.w < 0.5 ? sunShadow : 1.0;
            result += (energy * vis) * pbrDirect(albedo, N, V, L, mr, transmission);
        }
    }
    return result;
}
