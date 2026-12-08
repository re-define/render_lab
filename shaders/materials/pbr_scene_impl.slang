#pragma once

// Shared direct response for the visibility resolve and transparent forward shading (no ambient floor).
inline float3 shadeScenePbrDirect(
    float3 albedo,
    float3 position,
    float3 N,
    float3 V,
    float2 mr,
    float transmission,
    float sunShadow = 1.0
) {
    float3 result = float3(0.0);
    float nv = max(dot(N, V), 0.001);
    float3 R = reflect(-V, N);
    uint count = sceneLightHeader().x;
    for (uint i = 0u; i < count; ++i) {
        SceneLight light = sceneLightAt(i);
        uint kind = sceneLightKind(light);
        result += albedo * (1.0 - mr.x) * ambientFill(light, N);
        if (kind == LIGHT_KIND_HEMISPHERE) {
            continue;
        }
        if (kind == LIGHT_KIND_RECT || kind == LIGHT_KIND_DISK || kind == LIGHT_KIND_TUBE) {
            float3 diffIrr = float3(0.0);
            float3 backIrr = float3(0.0);
            float3 Lspec = N;
            float distEff = 1.0;
            float radiusEff = 0.05;
            if (kind == LIGHT_KIND_RECT) {
                diffIrr = rectAreaDiffuse(light, position, N);
                if (transmission > 0.0) backIrr = rectAreaDiffuse(light, position, -N);
                Lspec = rectSpecRep(light, position, R, distEff, radiusEff);
            } else if (kind == LIGHT_KIND_DISK) {
                diffIrr = diskAreaDiffuse(light, position, N);
                if (transmission > 0.0) backIrr = diskAreaDiffuse(light, position, -N);
                Lspec = diskSpecRep(light, position, R, distEff, radiusEff);
            } else {
                diffIrr = tubeAreaDiffuse(light, position, N);
                if (transmission > 0.0) backIrr = tubeAreaDiffuse(light, position, -N);
                Lspec = tubeSpecRep(light, position, R, distEff, radiusEff);
            }
            float3 diffTerm = lerp(diffIrr, backIrr, transmission);
            float3 diffWeight = pbrAreaDiffuseWeight(albedo, mr, nv);
            result += diffTerm * diffWeight;

            float3 Lcenter;
            float distCenter;
            float3 specEnergy = lightAt(light, position, Lcenter, distCenter);
            if (any(specEnergy > float3(0.0))) {
                result += specEnergy * pbrAreaSpecular(albedo, N, V, Lspec, mr, radiusEff, distEff);
            }
            continue;
        }
        float3 L;
        float distanceToLight;
        float3 energy = lightAt(light, position, L, distanceToLight);
        if (!any(energy > float3(0.0))) continue;
        float radius = (kind == LIGHT_KIND_POINT || kind == LIGHT_KIND_SPOT) ? light.radiance.w : 0.0;
        if (radius > 0.0) {
            float sinSigma = clamp(radius / max(distanceToLight, radius + 1e-3), 0.0, 0.999);
            float diffCos = lerp(horizonWrap(dot(N, L), sinSigma), horizonWrap(-dot(N, L), sinSigma), transmission);
            result += (energy * diffCos) * pbrAreaDiffuseWeight(albedo, mr, nv);
            float distEff;
            float3 Lspec = sphereSpecRep(light.positionKind.xyz - position, radius, R, distEff);
            result += energy * pbrAreaSpecular(albedo, N, V, Lspec, mr, radius, distEff);
            continue;
        }
        if (dot(N, L) > 0.0 || transmission > 0.0) {
            // Directional sun shadow modulates direct sun lighting only (not sky ambient or local lights).
            float vis = kind == LIGHT_KIND_DIRECTIONAL ? sunShadow : 1.0;
            result += (energy * vis) * pbrDirect(albedo, N, V, L, mr, transmission);
        }
    }
    return result;
}

inline float3 shadeScenePbr(
    float3 albedo,
    float3 position,
    float3 N,
    float3 V,
    float2 mr,
    float transmission,
    float sunShadow = 1.0
) {
    return albedo * (1.0 - mr.x) * 0.14
        + shadeScenePbrDirect(albedo, position, N, V, mr, transmission, sunShadow);
}
