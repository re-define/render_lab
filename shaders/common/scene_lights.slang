#pragma once

struct SceneLight {
    float4 positionKind;
    float4 directionRange;
    float4 radiance;
};

// Buffer layout: float4[0] = asfloat(lightHeader), float4[1 + i*3 .. +2] = lights[i].
[[vk::binding(SCENE_LIGHT_BINDING, 0)]] StructuredBuffer<float4> sceneLightsRaw;

inline uint4 sceneLightHeader() {
    return asuint(sceneLightsRaw[0]);
}

inline SceneLight sceneLightAt(uint index) {
    uint base = 1u + index * 3u;
    SceneLight l;
    l.positionKind = sceneLightsRaw[base];
    l.directionRange = sceneLightsRaw[base + 1u];
    l.radiance = sceneLightsRaw[base + 2u];
    return l;
}

inline float3 skyEnergy(SceneLight light) {
    return light.radiance.rgb * light.radiance.w;
}

// Returns directional irradiance before the surface cosine, and points toward the source.
inline float3 lightAt(SceneLight light, float3 position, out float3 direction, out float distanceToLight) {
    if (light.positionKind.w == 0.0) {
        direction = light.directionRange.xyz;
        distanceToLight = 1e20;
        return light.radiance.rgb * (1.0 - light.radiance.w);
    }
    float3 delta = light.positionKind.xyz - position;
    float square = dot(delta, delta);
    distanceToLight = sqrt(square);
    direction = delta * rsqrt(max(square, 1e-9));
    float range = light.directionRange.w;
    float fade = 1.0;
    if (range > 0.0) {
        float q = min(distanceToLight / range, 1.0);
        fade = 1.0 - q * q * q * q;
    }
    return light.radiance.rgb * (fade * fade / max(square, 0.18));
}
