#pragma once

// Directional lights store sin(angular radius) in directionRange.w. Radiance is
// integrated over the source, so changing its extent preserves the energy budget.
inline float3 visibleLight(Surface s, uint light, inout uint seed, uint diskSamples, float bias) {
    SceneLight lamp = sceneLightAt(light);
    float3 axis;
    float distanceToLight;
    lightAt(lamp, s.point.xyz, axis, distanceToLight);
    bool leaf = s.sky < 0.0;
    float3 normal = surfaceNormal(s);
    float3 origin = s.point.xyz + (leaf ? axis : normal) * bias;
    float3 energy = lightAt(lamp, origin, axis, distanceToLight);
    float radius = lamp.positionKind.w == 0.0 ? lamp.directionRange.w : 0.0;
    if (radius == 0.0) {
        float3 value = incident(s, light);
        if (luma(value) <= 0.0) return float3(0.0);
        return distanceToLight < 0.003 || !rayOccluded(origin, axis, distanceToLight - 0.002) ? value : float3(0.0);
    }
    if (!leaf && dot(axis, normal) <= -radius) return float3(0.0);
    float3 u = normalize(cross(abs(axis.y) < 0.98 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), axis));
    float3 v = cross(axis, u);
    float height = radius * radius / (1.0 + sqrt(max(0.0, 1.0 - radius * radius)));
    float rotation = random(seed);
    float radialOffset = random(seed);
    float3 sum = float3(0.0);
    for (uint j = 0u; j < diskSamples; ++j) {
        float h = height * (float(j) + radialOffset) / float(diskSamples);
        float angle = TAU * frac(rotation + float(j) * 0.61803399);
        float3 dir = axis * (1.0 - h) + sqrt(h * (2.0 - h)) * (cos(angle) * u + sin(angle) * v);
        float cosine = dot(dir, normal);
        if ((leaf || cosine > 0.0) && !rayOccluded(origin, dir, distanceToLight)) {
            sum += surfaceResponse(s, cosine, 0.0);
        }
    }
    return energy * (restirCfg.controls.z * sum / float(diskSamples));
}
