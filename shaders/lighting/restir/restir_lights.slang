#pragma once
#define SCENE_LIGHT_BINDING 1
#include "common/scene_lights.slang"
#include "common/leaf_light.slang"
#include "lighting/accel/lighting_scene.slang"
#include "lighting/restir/restir_types.slang"

inline float3 surfaceResponse(Surface s, float cosine, float radius) {
    if (s.sky < 0.0) return leafResponse(cosine);
    return float3(horizonWrap(cosine, radius));
}

inline float3 incident(Surface surface, uint light) {
    SceneLight lamp = sceneLightAt(light);
    uint kind = sceneLightKind(lamp);
    float3 normal = surfaceNormal(surface);
    bool leaf = surface.sky < 0.0;
    if (kind == LIGHT_KIND_HEMISPHERE) {
        return hemisphereFill(lamp, normal) * restirCfg.controls.z;
    }
    if (kind == LIGHT_KIND_RECT) {
        float3 front = rectAreaDiffuse(lamp, surface.point.xyz, normal);
        if (leaf) {
            float3 back = rectAreaDiffuse(lamp, surface.point.xyz, -normal);
            return (front + back * 0.48) * restirCfg.controls.z;
        }
        return front * restirCfg.controls.z;
    }
    if (kind == LIGHT_KIND_DISK) {
        float3 front = diskAreaDiffuse(lamp, surface.point.xyz, normal);
        if (leaf) {
            float3 back = diskAreaDiffuse(lamp, surface.point.xyz, -normal);
            return (front + back * 0.48) * restirCfg.controls.z;
        }
        return front * restirCfg.controls.z;
    }
    if (kind == LIGHT_KIND_TUBE) {
        float3 front = tubeAreaDiffuse(lamp, surface.point.xyz, normal);
        if (leaf) {
            float3 back = tubeAreaDiffuse(lamp, surface.point.xyz, -normal);
            return (front + back * 0.48) * restirCfg.controls.z;
        }
        return front * restirCfg.controls.z;
    }
    float3 direction;
    float distanceToLight;
    float3 energy = lightAt(lamp, surface.point.xyz, direction, distanceToLight);
    // The sampling target must have support even when only the rim is above the horizon.
    float radius = 0.0;
    if (kind == LIGHT_KIND_DIRECTIONAL) {
        radius = lamp.directionRange.w;
    } else if (kind == LIGHT_KIND_POINT || kind == LIGHT_KIND_SPOT) {
        float r = lamp.radiance.w;
        if (r > 0.0) radius = clamp(r / max(distanceToLight, r + 1e-3), 0.0, 0.999);
    }
    float cosine = dot(direction, normal);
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
