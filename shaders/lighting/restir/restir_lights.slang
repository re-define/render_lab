#pragma once
#define SCENE_LIGHT_BINDING 1
#include "common/scene_lights.slang"
#include "common/leaf_light.slang"
#include "lighting/accel/lighting_scene.slang"
#include "lighting/restir/restir_types.slang"

inline float3 surfaceResponse(Surface s, float cosine, float radius) {
    if (s.sky < 0.0) return leafResponse(cosine);
    float c = radius > 0.0 && abs(cosine) < radius
        ? (cosine + radius) * (cosine + radius) / (4.0 * radius)
        : max(cosine, 0.0);
    return float3(c);
}

inline float3 incident(Surface surface, uint light) {
    SceneLight lamp = sceneLightAt(light);
    float3 direction;
    float distanceToLight;
    float3 energy = lightAt(lamp, surface.point.xyz, direction, distanceToLight);
    // The sampling target must have support even when only the rim is above the horizon.
    float radius = lamp.positionKind.w == 0.0 ? lamp.directionRange.w : 0.0;
    float cosine = dot(direction, surfaceNormal(surface));
    return energy * surfaceResponse(surface, cosine, radius) * restirCfg.controls.z;
}

inline uint sampleLight(inout uint seed) {
    return min(uint(random(seed) * float(restirCfg.options.y)), restirCfg.options.y - 1u);
}

inline void offer(inout Reservoir r, uint chosen, float weight, uint count, float target, inout uint seed) {
    r.sum += weight;
    r.count += count;
    if (weight > 0.0 && random(seed) * r.sum < weight) {
        r.light = chosen;
        r.target = target;
    }
}

inline float normalization(Reservoir r) {
    return r.target > 0.0 ? r.sum / (float(r.count) * r.target) : 0.0;
}

inline void reuse(inout Reservoir r, Reservoir other, Surface receiver, uint limit, inout uint seed) {
    uint count = min(other.count, limit);
    if (count == 0u) return;
    float target = luma(incident(receiver, other.light));
    offer(r, other.light, target * normalization(other) * float(count), count, target, seed);
}
