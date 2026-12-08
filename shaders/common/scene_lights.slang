#pragma once

static const uint LIGHT_KIND_DIRECTIONAL = 0u;
static const uint LIGHT_KIND_POINT       = 1u;
static const uint LIGHT_KIND_SPOT        = 2u;
static const uint LIGHT_KIND_RECT        = 3u;
static const uint LIGHT_KIND_DISK        = 4u;
static const uint LIGHT_KIND_TUBE        = 5u;
static const uint LIGHT_KIND_HEMISPHERE  = 6u;

static const float LIGHT_PI = 3.14159265;

struct SceneLight {
    float4 positionKind;
    float4 directionRange;
    float4 radiance;
    float4 shape;
};

// Buffer layout: float4[0] = asfloat(lightHeader), float4[1 + i*4 .. +3] = lights[i] (64 B each).
[[vk::binding(SCENE_LIGHT_BINDING, 0)]] StructuredBuffer<float4> sceneLightsRaw;

inline uint4 sceneLightHeader() {
    return asuint(sceneLightsRaw[0]);
}

inline SceneLight sceneLightAt(uint index) {
    uint base = 1u + index * 4u;
    SceneLight l;
    l.positionKind = sceneLightsRaw[base];
    l.directionRange = sceneLightsRaw[base + 1u];
    l.radiance = sceneLightsRaw[base + 2u];
    l.shape = sceneLightsRaw[base + 3u];
    return l;
}

inline uint sceneLightKind(SceneLight light) {
    return uint(round(light.positionKind.w));
}

inline float rangeAttenuation(float distanceToLight, float range) {
    if (range <= 0.0) return 1.0;
    float q = min(distanceToLight / range, 1.0);
    float fade = 1.0 - q * q * q * q;
    return fade * fade;
}

inline float horizonWrap(float cosine, float sinSigma) {
    if (sinSigma > 0.0 && abs(cosine) < sinSigma) {
        float s = cosine + sinSigma;
        return s * s / (4.0 * sinSigma);
    }
    return max(cosine, 0.0);
}

inline float spotConeAttenuation(SceneLight light, float3 lightToPointDir) {
    float cosTheta = dot(lightToPointDir, light.directionRange.xyz);
    float t = saturate((cosTheta - light.shape.y) / max(light.shape.x - light.shape.y, 1e-4));
    return t * t;
}

inline float3 skyEnergy(SceneLight light) {
    return sceneLightKind(light) == LIGHT_KIND_DIRECTIONAL
        ? light.radiance.rgb * light.radiance.w
        : float3(0.0);
}

inline float3 hemisphereFill(SceneLight light, float3 N) {
    if (sceneLightKind(light) != LIGHT_KIND_HEMISPHERE) return float3(0.0);
    float factor = 0.5 + 0.5 * dot(N, light.directionRange.xyz);
    return lerp(light.shape.rgb, light.radiance.rgb, saturate(factor));
}

inline float3 ambientFill(SceneLight light, float3 N) {
    return skyEnergy(light) * (0.48 + 0.52 * max(N.y, 0.0)) + hemisphereFill(light, N);
}

// Arvo / Baum edge vector irradiance helper.
inline float3 edgeFormFactor(float3 v1, float3 v2) {
    float c = clamp(dot(v1, v2), -0.999999, 0.999999);
    float3 axis = cross(v1, v2);
    float len = length(axis);
    if (len < 1e-7) return float3(0.0);
    return axis * (acos(c) / len);
}

inline void rectBasis(SceneLight light, out float3 U, out float3 V, out float halfW, out float halfH) {
    halfW = max(length(light.shape.xyz), 1e-6);
    U = light.shape.xyz / halfW;
    V = cross(U, light.directionRange.xyz);
    halfH = light.shape.w;
}

// Exact analytical horizon-clipped polygonal solid-angle irradiance (before albedo / PI).
inline float3 rectAreaDiffuse(SceneLight light, float3 P, float3 N) {
    float3 pos = light.positionKind.xyz;
    float3 normal = light.directionRange.xyz;
    float3 toSurf = P - pos;
    float side = dot(toSurf, normal);
    bool twoSided = light.radiance.w > 0.5;
    if (!twoSided && side <= 0.0) return float3(0.0);

    float3 U, V;
    float halfW, halfH;
    rectBasis(light, U, V, halfW, halfH);

    float3 closest = pos + U * clamp(dot(toSurf, U), -halfW, halfW)
                         + V * clamp(dot(toSurf, V), -halfH, halfH);
    float fade = rangeAttenuation(length(closest - P), light.directionRange.w);
    if (fade <= 0.0) return float3(0.0);

    float3 q[4];
    q[0] = (pos - U * halfW - V * halfH) - P;
    q[1] = (pos + U * halfW - V * halfH) - P;
    q[2] = (pos + U * halfW + V * halfH) - P;
    q[3] = (pos - U * halfW + V * halfH) - P;

    float3 clipped[5];
    uint n = 0u;
    for (uint i = 0u; i < 4u; ++i) {
        uint next = (i + 1u) & 3u;
        float d0 = dot(N, q[i]);
        float d1 = dot(N, q[next]);
        if (d0 >= 0.0) {
            clipped[n++] = q[i];
        }
        if ((d0 >= 0.0) != (d1 >= 0.0)) {
            float t = d0 / (d0 - d1);
            clipped[n++] = lerp(q[i], q[next], t);
        }
    }
    if (n < 3u) return float3(0.0);
    for (uint k = 0u; k < n; ++k) {
        clipped[k] = clipped[k] * rsqrt(max(dot(clipped[k], clipped[k]), 1e-12));
    }
    float3 F = float3(0.0);
    for (uint k = 0u; k < n; ++k) {
        F += edgeFormFactor(clipped[k], clipped[(k + 1u) % n]);
    }
    return light.radiance.rgb * (0.5 * abs(dot(F, N)) * fade);
}

// Analytical horizon-aware disk area irradiance (Lagarde & de Rousiers / Frostbite).
inline float3 diskAreaDiffuse(SceneLight light, float3 P, float3 N) {
    float3 pos = light.positionKind.xyz;
    float3 normal = light.directionRange.xyz;
    float3 toSurf = P - pos;
    float side = dot(toSurf, normal);
    bool twoSided = light.radiance.w > 0.5;
    if (!twoSided && side <= 0.0) return float3(0.0);

    float radius = light.shape.w;
    float3 U = normalize(light.shape.xyz);
    float3 V = cross(U, normal);
    float2 proj = float2(dot(toSurf, U), dot(toSurf, V));
    float projLen = length(proj);
    float2 clamped = projLen > radius ? proj * (radius / projLen) : proj;
    float3 closest = pos + U * clamped.x + V * clamped.y;
    float fade = rangeAttenuation(length(closest - P), light.directionRange.w);
    if (fade <= 0.0) return float3(0.0);

    float3 delta = pos - P;
    float d2 = dot(delta, delta);
    float d = sqrt(max(d2, 1e-6));
    float3 L = delta / d;
    float3 emitNormal = (twoSided && side < 0.0) ? -normal : normal;
    float cosE = max(dot(emitNormal, -L), 0.0);
    float r2 = radius * radius;
    float sinSigma = radius * rsqrt(d2 + r2);
    float cosR = horizonWrap(dot(N, L), sinSigma);
    float formFactor = LIGHT_PI * cosE * cosR / (d2 / max(r2, 1e-6) + 1.0);
    return light.radiance.rgb * (formFactor * fade);
}

// Analytical linear / capsule tube area irradiance (Picott closed-form segment integral).
inline float3 tubeAreaDiffuse(SceneLight light, float3 P, float3 N) {
    float3 pos = light.positionKind.xyz;
    float3 axis = light.directionRange.xyz;
    float halfLen = light.shape.x;
    float radius = light.radiance.w;
    float tClose = clamp(dot(P - pos, axis), -halfLen, halfLen);
    float3 closest = pos + axis * tClose;
    float fade = rangeAttenuation(length(closest - P), light.directionRange.w);
    if (fade <= 0.0) return float3(0.0);

    float3 L0 = (pos - axis * halfLen) - P;
    float3 L1 = (pos + axis * halfLen) - P;
    float d0 = max(length(L0), 1e-4);
    float d1 = max(length(L1), 1e-4);
    float sin0 = radius > 0.0 ? clamp(radius / max(d0, radius), 0.0, 0.999) : 0.0;
    float sin1 = radius > 0.0 ? clamp(radius / max(d1, radius), 0.0, 0.999) : 0.0;
    float nl0 = horizonWrap(dot(N, L0 / d0), sin0);
    float nl1 = horizonWrap(dot(N, L1 / d1), sin1);
    float denom = max(d0 * d1 + dot(L0, L1), max(radius * radius, 0.18));
    float seg = (2.0 * halfLen) * (nl0 + nl1) / denom;
    return light.radiance.rgb * (seg * fade);
}

// Karis representative-point specular helpers (return L_spec, effective distance, and effective radius).
inline float3 sphereSpecRep(float3 delta, float radius, float3 R, out float distEff) {
    float3 centerToRay = dot(delta, R) * R - delta;
    float cLen2 = dot(centerToRay, centerToRay);
    float3 closest = delta + centerToRay * saturate(radius * rsqrt(max(cLen2, 1e-9)));
    distEff = max(length(closest), 1e-4);
    return closest / distEff;
}

inline float3 rectSpecRep(SceneLight light, float3 P, float3 R, out float distEff, out float radiusEff) {
    float3 pos = light.positionKind.xyz;
    float3 normal = light.directionRange.xyz;
    float3 U, V;
    float halfW, halfH;
    rectBasis(light, U, V, halfW, halfH);

    float3 toPos = pos - P;
    float denom = dot(R, normal);
    float3 hit = pos;
    if (abs(denom) > 1e-5) {
        float t = dot(toPos, normal) / denom;
        if (t > 0.0) {
            hit = P + R * t;
        } else {
            // Reflection points away from plane: fall back to closest point on rect toward R.
            hit = pos + R * max(dot(R, -toPos), 0.0);
        }
    }
    float3 rel = hit - pos;
    float3 clamped = pos + U * clamp(dot(rel, U), -halfW, halfW)
                         + V * clamp(dot(rel, V), -halfH, halfH);
    float3 toClamped = clamped - P;
    distEff = max(length(toClamped), 1e-4);
    radiusEff = sqrt(max(halfW * halfH, 1e-6));
    return toClamped / distEff;
}

inline float3 diskSpecRep(SceneLight light, float3 P, float3 R, out float distEff, out float radiusEff) {
    float3 pos = light.positionKind.xyz;
    float3 normal = light.directionRange.xyz;
    float radius = light.shape.w;
    float3 U = normalize(light.shape.xyz);
    float3 V = cross(U, normal);

    float3 toPos = pos - P;
    float denom = dot(R, normal);
    float3 hit = pos;
    if (abs(denom) > 1e-5) {
        float t = dot(toPos, normal) / denom;
        if (t > 0.0) {
            hit = P + R * t;
        } else {
            hit = pos + R * max(dot(R, -toPos), 0.0);
        }
    }
    float3 rel = hit - pos;
    float2 proj = float2(dot(rel, U), dot(rel, V));
    float pLen = length(proj);
    float2 clamped = pLen > radius ? proj * (radius / pLen) : proj;
    float3 target = pos + U * clamped.x + V * clamped.y;
    float3 toTarget = target - P;
    distEff = max(length(toTarget), 1e-4);
    radiusEff = radius;
    return toTarget / distEff;
}

inline float3 tubeSpecRep(SceneLight light, float3 P, float3 R, out float distEff, out float radiusEff) {
    float3 pos = light.positionKind.xyz;
    float3 axis = light.directionRange.xyz;
    float halfLen = light.shape.x;
    float radius = light.radiance.w;
    float3 L0 = (pos - axis * halfLen) - P;
    float3 Ld = axis * (2.0 * halfLen);
    float rDotLd = dot(R, Ld);
    float rDotL0 = dot(R, L0);
    float l0DotLd = dot(L0, Ld);
    float ld2 = dot(Ld, Ld);
    float t = saturate((rDotL0 * rDotLd - l0DotLd) / max(ld2 - rDotLd * rDotLd, 1e-6));
    float3 segPoint = L0 + Ld * t;
    radiusEff = max(radius, 0.02);
    if (radius > 0.0) {
        return sphereSpecRep(segPoint, radius, R, distEff);
    }
    distEff = max(length(segPoint), 1e-4);
    return segPoint / distEff;
}

// Returns directional irradiance before the surface cosine, and points toward the source.
// Hemisphere lights contribute via ambientFill() and return 0 here.
inline float3 lightAt(SceneLight light, float3 position, out float3 direction, out float distanceToLight) {
    uint kind = sceneLightKind(light);
    if (kind == LIGHT_KIND_DIRECTIONAL) {
        direction = light.directionRange.xyz;
        distanceToLight = 1e20;
        return light.radiance.rgb * (1.0 - light.radiance.w);
    }
    if (kind == LIGHT_KIND_HEMISPHERE) {
        direction = light.directionRange.xyz;
        distanceToLight = 1e20;
        return float3(0.0);
    }
    if (kind == LIGHT_KIND_POINT) {
        float3 delta = light.positionKind.xyz - position;
        float square = dot(delta, delta);
        distanceToLight = sqrt(square);
        direction = delta * rsqrt(max(square, 1e-9));
        float fade = rangeAttenuation(distanceToLight, light.directionRange.w);
        float radius = light.radiance.w;
        return light.radiance.rgb * (fade / max(square, max(radius * radius, 0.18)));
    }
    if (kind == LIGHT_KIND_SPOT) {
        float3 delta = light.positionKind.xyz - position;
        float square = dot(delta, delta);
        distanceToLight = sqrt(square);
        direction = delta * rsqrt(max(square, 1e-9));
        float fade = rangeAttenuation(distanceToLight, light.directionRange.w);
        float cone = spotConeAttenuation(light, -direction);
        float radius = light.radiance.w;
        return light.radiance.rgb * (fade * cone / max(square, max(radius * radius, 0.18)));
    }
    if (kind == LIGHT_KIND_RECT) {
        float3 pos = light.positionKind.xyz;
        float3 normal = light.directionRange.xyz;
        float3 toSurf = position - pos;
        float side = dot(toSurf, normal);
        bool twoSided = light.radiance.w > 0.5;
        if (!twoSided && side <= 0.0) {
            direction = normal;
            distanceToLight = 1e20;
            return float3(0.0);
        }
        float3 U, V;
        float halfW, halfH;
        rectBasis(light, U, V, halfW, halfH);
        float3 closest = pos + U * clamp(dot(toSurf, U), -halfW, halfW)
                             + V * clamp(dot(toSurf, V), -halfH, halfH);
        float3 delta = pos - position;
        float square = dot(delta, delta);
        distanceToLight = sqrt(square);
        direction = delta * rsqrt(max(square, 1e-9));
        float3 emitNormal = (twoSided && side < 0.0) ? -normal : normal;
        float cosE = max(dot(emitNormal, -direction), 0.0);
        float area = 4.0 * halfW * halfH;
        float fade = rangeAttenuation(length(closest - position), light.directionRange.w);
        return light.radiance.rgb * (area * cosE * fade / max(square, max(area * 0.25, 0.18)));
    }
    if (kind == LIGHT_KIND_DISK) {
        float3 pos = light.positionKind.xyz;
        float3 normal = light.directionRange.xyz;
        float3 toSurf = position - pos;
        float side = dot(toSurf, normal);
        bool twoSided = light.radiance.w > 0.5;
        if (!twoSided && side <= 0.0) {
            direction = normal;
            distanceToLight = 1e20;
            return float3(0.0);
        }
        float radius = light.shape.w;
        float3 U = normalize(light.shape.xyz);
        float3 V = cross(U, normal);
        float2 proj = float2(dot(toSurf, U), dot(toSurf, V));
        float projLen = length(proj);
        float2 clamped = projLen > radius ? proj * (radius / projLen) : proj;
        float3 closest = pos + U * clamped.x + V * clamped.y;
        float3 delta = pos - position;
        float square = dot(delta, delta);
        distanceToLight = sqrt(square);
        direction = delta * rsqrt(max(square, 1e-9));
        float3 emitNormal = (twoSided && side < 0.0) ? -normal : normal;
        float cosE = max(dot(emitNormal, -direction), 0.0);
        float area = LIGHT_PI * radius * radius;
        float fade = rangeAttenuation(length(closest - position), light.directionRange.w);
        return light.radiance.rgb * (area * cosE * fade / max(square + radius * radius, 0.18));
    }
    // LIGHT_KIND_TUBE
    float3 pos = light.positionKind.xyz;
    float3 axis = light.directionRange.xyz;
    float halfLen = light.shape.x;
    float radius = light.radiance.w;
    float tClose = clamp(dot(position - pos, axis), -halfLen, halfLen);
    float3 closest = pos + axis * tClose;
    float3 delta = closest - position;
    float square = dot(delta, delta);
    distanceToLight = sqrt(square);
    direction = delta * rsqrt(max(square, 1e-9));
    float fade = rangeAttenuation(distanceToLight, light.directionRange.w);
    return light.radiance.rgb * ((2.0 * halfLen) * fade / max(square, max(radius * radius, 0.18)));
}
