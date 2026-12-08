#pragma once

inline void makeBasis(float3 axis, out float3 u, out float3 v) {
    u = normalize(cross(abs(axis.y) < 0.98 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), axis));
    v = cross(axis, u);
}

// Evaluates direct lighting and stochastic ray-traced visibility for all 7 light archetypes:
// Directional (hard or solar-disk soft shadow), Point / Sphere, Spot (hard or aperture disk),
// RectArea, DiskArea, TubeArea, and Hemisphere (cosine-weighted sky/ground occlusion).
inline float3 visibleLight(Surface s, uint light, inout uint seed, uint diskSamples, float bias) {
    SceneLight lamp = sceneLightAt(light);
    uint kind = sceneLightKind(lamp);
    bool leaf = s.sky < 0.0;
    float3 normal = surfaceNormal(s);

    if (kind == LIGHT_KIND_HEMISPHERE) {
        float3 origin = s.point.xyz + normal * bias;
        float3 u, v;
        makeBasis(normal, u, v);
        float rot = random(seed);
        float radOff = random(seed);
        float3 sum = float3(0.0);
        for (uint j = 0u; j < diskSamples; ++j) {
            float u1 = (float(j) + radOff) / float(diskSamples);
            float angle = TAU * frac(rot + float(j) * 0.61803399);
            float r = sqrt(u1);
            float3 dir = r * (cos(angle) * u + sin(angle) * v) + sqrt(max(0.0, 1.0 - u1)) * normal;
            if (!rayOccluded(origin, dir, 1e20)) {
                sum += hemisphereFill(lamp, dir);
            }
        }
        return sum * (restirCfg.controls.z / float(diskSamples));
    }

    if (kind == LIGHT_KIND_RECT) {
        float3 pos = lamp.positionKind.xyz;
        float3 emitAxis = lamp.directionRange.xyz;
        float3 toSurf = s.point.xyz - pos;
        float side = dot(toSurf, emitAxis);
        bool twoSided = lamp.radiance.w > 0.5;
        if (!twoSided && side <= 0.0) return float3(0.0);
        float3 emitNormal = (twoSided && side < 0.0) ? -emitAxis : emitAxis;
        float3 U, V;
        float halfW, halfH;
        rectBasis(lamp, U, V, halfW, halfH);
        float area = 4.0 * halfW * halfH;
        float3 closest = pos + U * clamp(dot(toSurf, U), -halfW, halfW)
                             + V * clamp(dot(toSurf, V), -halfH, halfH);
        float fade = rangeAttenuation(length(closest - s.point.xyz), lamp.directionRange.w);
        if (fade <= 0.0) return float3(0.0);
        float3 axis = normalize(closest - s.point.xyz + float3(0.0, 1e-6, 0.0));
        float3 origin = s.point.xyz + (leaf ? axis : normal) * bias;
        float offU = random(seed);
        float offV = random(seed);
        float3 sum = float3(0.0);
        for (uint j = 0u; j < diskSamples; ++j) {
            float su = ((float(j) + offU) / float(diskSamples)) * 2.0 - 1.0;
            float sv = frac(offV + float(j) * 0.61803399) * 2.0 - 1.0;
            float3 samplePos = pos + U * (su * halfW) + V * (sv * halfH);
            float3 toSample = samplePos - origin;
            float d2 = dot(toSample, toSample);
            float dist = sqrt(max(d2, 1e-8));
            float3 dir = toSample / dist;
            float cosE = max(dot(emitNormal, -dir), 0.0);
            float cosR = dot(dir, normal);
            if (cosE > 0.0 && (leaf || cosR > 0.0) && (dist < 0.003 || !rayOccluded(origin, dir, dist - 0.002))) {
                sum += surfaceResponse(s, cosR, 0.0) * (area * cosE / max(d2, 1e-4));
            }
        }
        return lamp.radiance.rgb * (fade * restirCfg.controls.z * sum / float(diskSamples));
    }

    if (kind == LIGHT_KIND_DISK) {
        float3 pos = lamp.positionKind.xyz;
        float3 emitAxis = lamp.directionRange.xyz;
        float3 toSurf = s.point.xyz - pos;
        float side = dot(toSurf, emitAxis);
        bool twoSided = lamp.radiance.w > 0.5;
        if (!twoSided && side <= 0.0) return float3(0.0);
        float3 emitNormal = (twoSided && side < 0.0) ? -emitAxis : emitAxis;
        float radius = lamp.shape.w;
        float3 U = normalize(lamp.shape.xyz);
        float3 V = cross(U, emitAxis);
        float area = LIGHT_PI * radius * radius;
        float2 proj = float2(dot(toSurf, U), dot(toSurf, V));
        float pLen = length(proj);
        float2 clamped = pLen > radius ? proj * (radius / pLen) : proj;
        float3 closest = pos + U * clamped.x + V * clamped.y;
        float fade = rangeAttenuation(length(closest - s.point.xyz), lamp.directionRange.w);
        if (fade <= 0.0) return float3(0.0);
        float3 axis = normalize(closest - s.point.xyz + float3(0.0, 1e-6, 0.0));
        float3 origin = s.point.xyz + (leaf ? axis : normal) * bias;
        float rot = random(seed);
        float radOff = random(seed);
        float3 sum = float3(0.0);
        for (uint j = 0u; j < diskSamples; ++j) {
            float r = radius * sqrt((float(j) + radOff) / float(diskSamples));
            float angle = TAU * frac(rot + float(j) * 0.61803399);
            float3 samplePos = pos + r * (cos(angle) * U + sin(angle) * V);
            float3 toSample = samplePos - origin;
            float d2 = dot(toSample, toSample);
            float dist = sqrt(max(d2, 1e-8));
            float3 dir = toSample / dist;
            float cosE = max(dot(emitNormal, -dir), 0.0);
            float cosR = dot(dir, normal);
            if (cosE > 0.0 && (leaf || cosR > 0.0) && (dist < 0.003 || !rayOccluded(origin, dir, dist - 0.002))) {
                sum += surfaceResponse(s, cosR, 0.0) * (area * cosE / max(d2, 1e-4));
            }
        }
        return lamp.radiance.rgb * (fade * restirCfg.controls.z * sum / float(diskSamples));
    }

    if (kind == LIGHT_KIND_TUBE) {
        float3 pos = lamp.positionKind.xyz;
        float3 tubeAxis = lamp.directionRange.xyz;
        float halfLen = lamp.shape.x;
        float radius = lamp.radiance.w;
        float tClose = clamp(dot(s.point.xyz - pos, tubeAxis), -halfLen, halfLen);
        float3 closest = pos + tubeAxis * tClose;
        float fade = rangeAttenuation(length(closest - s.point.xyz), lamp.directionRange.w);
        if (fade <= 0.0) return float3(0.0);
        float3 toClosest = normalize(closest - s.point.xyz + float3(0.0, 1e-6, 0.0));
        float3 origin = s.point.xyz + (leaf ? toClosest : normal) * bias;
        float3 tU, tV;
        makeBasis(tubeAxis, tU, tV);
        float offT = random(seed);
        float offA = random(seed);
        float offR = random(seed);
        float3 sum = float3(0.0);
        for (uint j = 0u; j < diskSamples; ++j) {
            float u = ((float(j) + offT) / float(diskSamples)) * 2.0 - 1.0;
            float3 samplePos = pos + tubeAxis * (u * halfLen);
            if (radius > 0.0) {
                float angle = TAU * frac(offA + float(j) * 0.61803399);
                float rad = radius * sqrt(frac(offR + float(j) * 0.38196601));
                samplePos += rad * (cos(angle) * tU + sin(angle) * tV);
            }
            float3 toSample = samplePos - origin;
            float d2 = dot(toSample, toSample);
            float dist = sqrt(max(d2, 1e-8));
            float3 dir = toSample / dist;
            float cosR = dot(dir, normal);
            if ((leaf || cosR > 0.0) && (dist < 0.003 || !rayOccluded(origin, dir, dist - 0.002))) {
                sum += surfaceResponse(s, cosR, 0.0) * ((2.0 * halfLen) / max(d2, max(radius * radius, 0.18)));
            }
        }
        return lamp.radiance.rgb * (fade * restirCfg.controls.z * sum / float(diskSamples));
    }

    // Directional (hard or solar-disk soft shadow), Point / Sphere, and Spot (hard or aperture soft shadow).
    float3 axis;
    float distanceToLight;
    lightAt(lamp, s.point.xyz, axis, distanceToLight);
    float3 origin = s.point.xyz + (leaf ? axis : normal) * bias;
    float3 energy = lightAt(lamp, origin, axis, distanceToLight);
    float angularSin = 0.0;
    float emitterRadius = 0.0;
    if (kind == LIGHT_KIND_DIRECTIONAL) {
        angularSin = lamp.directionRange.w;
    } else if (kind == LIGHT_KIND_POINT || kind == LIGHT_KIND_SPOT) {
        emitterRadius = lamp.radiance.w;
        if (emitterRadius > 0.0) {
            angularSin = clamp(emitterRadius / max(distanceToLight, emitterRadius + 1e-3), 0.0, 0.999);
        }
    }
    if (angularSin == 0.0) {
        float3 value = incident(s, light);
        if (luma(value) <= 0.0) return float3(0.0);
        return distanceToLight < 0.003 || !rayOccluded(origin, axis, distanceToLight - 0.002) ? value : float3(0.0);
    }
    if (!leaf && dot(axis, normal) <= -angularSin) return float3(0.0);
    float3 u, v;
    makeBasis(axis, u, v);
    float height = angularSin * angularSin / (1.0 + sqrt(max(0.0, 1.0 - angularSin * angularSin)));
    float rotation = random(seed);
    float radialOffset = random(seed);
    float3 sum = float3(0.0);
    for (uint j = 0u; j < diskSamples; ++j) {
        float h = height * (float(j) + radialOffset) / float(diskSamples);
        float angle = TAU * frac(rotation + float(j) * 0.61803399);
        float3 dir = axis * (1.0 - h) + sqrt(h * (2.0 - h)) * (cos(angle) * u + sin(angle) * v);
        float cosine = dot(dir, normal);
        float traceDist = distanceToLight;
        if (emitterRadius > 0.0) {
            float3 oc = origin - lamp.positionKind.xyz;
            float b = dot(oc, dir);
            float c = dot(oc, oc) - emitterRadius * emitterRadius;
            float disc = max(b * b - c, 0.0);
            traceDist = max(-b - sqrt(disc) - 0.002, 0.0);
        }
        if ((leaf || cosine > 0.0) && (traceDist < 0.003 || !rayOccluded(origin, dir, traceDist))) {
            sum += surfaceResponse(s, cosine, 0.0);
        }
    }
    return energy * (restirCfg.controls.z * sum / float(diskSamples));
}
