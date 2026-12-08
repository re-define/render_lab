#pragma once
#include "common/pbr_model.slang"
#include "common/leaf_light.slang"
#include "lighting/restir/restir_types.slang"
#include "lighting/restir/restir_math.slang"

// ============================================================================
// NVIDIA RTXDI-Style Dual-Lobe 7-Light PBR Evaluator
//   - Unified sample point generation from exact (lightIdx, sampleUv)
//   - Physical height-correlated Smith-GGX specular + demodulated diffuse (with 1/PI & 1-F)
//   - Consistent geometry/solid-angle PDFs across all 7 light archetypes
// ============================================================================

struct RtxdiLightEval {
    float3 rayOrigin;
    float3 rayDir;
    float rayDist;
    float3 diffuse;  // demodulated diffuse irradiance (already divided by PI for PBR; leafResponse for foliage)
    float3 specular; // direct GGX specular radiance (pre-multiplied by Fresnel F)
    float targetPdf; // full diffuse+specular luminance target PDF p_hat(x, y)
    bool valid;
};

inline float rtxdiSmithGgxCorrelated(float nv, float nl, float a2) {
    float ggxV = nl * sqrt(nv * nv * (1.0 - a2) + a2);
    float ggxL = nv * sqrt(nl * nl * (1.0 - a2) + a2);
    return 0.5 / max(ggxV + ggxL, 1e-5);
}

inline void rtxdiEvalBrdfLobes(
    float3 N,
    float3 V,
    float3 L,
    float3 albedo,
    float metallic,
    float roughness,
    float transmission,
    bool leaf,
    float3 liOverPdf,
    out float3 outDiffuse,
    out float3 outSpecular,
    out float outTargetPdf
) {
    float nlRaw = dot(N, L);
    if (leaf) {
        outDiffuse = leafResponse(nlRaw) * liOverPdf;
        outSpecular = float3(0.0);
        outTargetPdf = luma(albedo * outDiffuse);
        return;
    }
    float nl = max(nlRaw, 0.0);
    float backNl = max(-nlRaw, 0.0);
    if (nl <= 0.0 && (transmission <= 0.0 || backNl <= 0.0)) {
        outDiffuse = float3(0.0);
        outSpecular = float3(0.0);
        outTargetPdf = 0.0;
        return;
    }
    float nv = max(dot(N, V), 0.001);
    float3 F0 = surfaceF0(albedo, metallic);

    outDiffuse = float3(0.0);
    outSpecular = float3(0.0);

    if (nl > 0.0) {
        float3 H = normalize(V + L);
        float nh = max(dot(N, H), 0.0);
        float vh = max(dot(V, H), 0.0);
        float3 F = F0 + (1.0 - F0) * schlickWeight(vh);
        float rough = clamp(roughness, 0.06, 1.0);
        float a2 = pow(rough, 4.0);
        float d = nh * nh * (a2 - 1.0) + 1.0;
        float D = a2 / (RTXDI_PI * d * d);
        float Vis = rtxdiSmithGgxCorrelated(nv, nl, a2);
        // Demodulated diffuse irradiance (albedo * (1 - metallic) * (1 - transmission) applied in resolve):
        outDiffuse = ((1.0 - F) * (nl * RTXDI_INV_PI)) * liOverPdf;
        outSpecular = (F * (D * Vis * nl)) * liOverPdf;
    }
    if (transmission > 0.0 && backNl > 0.0) {
        // Backlit thin-surface transmission scatter (kept in diffuse slot, weighted by transmission):
        float transWeight = transmission / max(1.0 - transmission, 0.05);
        outDiffuse += ((backNl * RTXDI_INV_PI) * min(transWeight, 4.0)) * liOverPdf;
    }

    float3 combined = albedo * ((1.0 - metallic) * (1.0 - transmission)) * outDiffuse + outSpecular;
    outTargetPdf = luma(combined);
}

// Evaluate an exact concrete sample (lightIdx, sampleUv) on any of the 7 light archetypes.
inline RtxdiLightEval rtxdiEvaluateSample(
    Surface s,
    SurfaceMaterial mat,
    uint lightIndex,
    float2 sampleUv,
    float3 cameraEye,
    float rayBias
) {
    RtxdiLightEval res;
    res.rayOrigin = s.point.xyz;
    res.rayDir = float3(0.0, 1.0, 0.0);
    res.rayDist = 0.0;
    res.diffuse = float3(0.0);
    res.specular = float3(0.0);
    res.targetPdf = 0.0;
    res.valid = false;

    if (s.id == 0u) return res;

    float3 albedo;
    float metallic, roughness, transmission;
    bool leaf;
    unpackSurfaceMaterial(mat, albedo, metallic, roughness, transmission, leaf);
    leaf = leaf || (s.sky < 0.0);

    float3 N = surfaceNormal(s);
    float3 V = normalize(cameraEye - s.point.xyz);
    SceneLight lamp = sceneLightAt(lightIndex);
    uint kind = sceneLightKind(lamp);
    float normScale = restirCfg.controls.z;

    if (kind == LIGHT_KIND_HEMISPHERE) {
        float3 u, v;
        rtxdiMakeBasis(N, u, v);
        float3 local = rtxdiCosineHemisphere(sampleUv);
        float3 dir = normalize(local.x * u + local.y * v + local.z * N);
        res.rayOrigin = s.point.xyz + N * rayBias;
        res.rayDir = dir;
        res.rayDist = 1e20;
        // Cosine-weighted hemisphere PDF = cos(theta)/PI cancels cos(theta)/PI in Lambertian BRDF!
        float3 hemiRad = hemisphereFill(lamp, dir) * normScale;
        if (leaf) {
            res.diffuse = hemiRad;
            res.targetPdf = luma(albedo * res.diffuse);
        } else {
            float3 F0 = surfaceF0(albedo, metallic);
            float3 F = diffuseFresnel(F0, roughness, max(dot(N, V), 0.001));
            res.diffuse = (1.0 - F) * hemiRad;
            res.specular = float3(0.0);
            res.targetPdf = luma(albedo * ((1.0 - metallic) * (1.0 - transmission)) * res.diffuse);
        }
        res.valid = res.targetPdf > 0.0;
        return res;
    }

    if (kind == LIGHT_KIND_RECT) {
        float3 pos = lamp.positionKind.xyz;
        float3 emitAxis = lamp.directionRange.xyz;
        float3 toSurf = s.point.xyz - pos;
        float side = dot(toSurf, emitAxis);
        bool twoSided = lamp.radiance.w > 0.5;
        if (!twoSided && side <= 0.0) return res;
        float3 emitNormal = (twoSided && side < 0.0) ? -emitAxis : emitAxis;
        float3 U, T;
        float halfW, halfH;
        rectBasis(lamp, U, T, halfW, halfH);
        float area = 4.0 * halfW * halfH;
        float3 closest = pos + U * clamp(dot(toSurf, U), -halfW, halfW)
                             + T * clamp(dot(toSurf, T), -halfH, halfH);
        float fade = rangeAttenuation(length(closest - s.point.xyz), lamp.directionRange.w);
        if (fade <= 0.0) return res;

        float3 samplePos = pos + U * ((sampleUv.x * 2.0 - 1.0) * halfW)
                               + T * ((sampleUv.y * 2.0 - 1.0) * halfH);
        float3 toSampleRaw = samplePos - s.point.xyz;
        float rawLen = length(toSampleRaw);
        float3 rawDir = rawLen > 1e-6 ? (toSampleRaw / rawLen) : emitNormal;
        res.rayOrigin = s.point.xyz + (leaf ? rawDir : N) * rayBias;
        float3 toSample = samplePos - res.rayOrigin;
        float d2 = dot(toSample, toSample);
        float dist = sqrt(max(d2, 1e-8));
        float3 dir = toSample / dist;
        float cosE = max(dot(emitNormal, -dir), 0.0);
        if (cosE <= 0.0) return res;

        res.rayDir = dir;
        res.rayDist = max(dist - 0.002, 0.0);
        float3 liOverPdf = lamp.radiance.rgb * (area * cosE * fade * normScale / max(d2, 1e-4));
        rtxdiEvalBrdfLobes(N, V, dir, albedo, metallic, roughness, transmission, leaf, liOverPdf,
                           res.diffuse, res.specular, res.targetPdf);
        res.valid = res.targetPdf > 0.0;
        return res;
    }

    if (kind == LIGHT_KIND_DISK) {
        float3 pos = lamp.positionKind.xyz;
        float3 emitAxis = lamp.directionRange.xyz;
        float3 toSurf = s.point.xyz - pos;
        float side = dot(toSurf, emitAxis);
        bool twoSided = lamp.radiance.w > 0.5;
        if (!twoSided && side <= 0.0) return res;
        float3 emitNormal = (twoSided && side < 0.0) ? -emitAxis : emitAxis;
        float radius = lamp.shape.w;
        float3 U = normalize(lamp.shape.xyz);
        float3 T = cross(U, emitAxis);
        float area = RTXDI_PI * radius * radius;
        float2 proj = float2(dot(toSurf, U), dot(toSurf, T));
        float pLen = length(proj);
        float2 clamped = pLen > radius ? proj * (radius / pLen) : proj;
        float3 closest = pos + U * clamped.x + T * clamped.y;
        float fade = rangeAttenuation(length(closest - s.point.xyz), lamp.directionRange.w);
        if (fade <= 0.0) return res;

        float2 diskPt = rtxdiConcentricDisk(sampleUv) * radius;
        float3 samplePos = pos + U * diskPt.x + T * diskPt.y;
        float3 toSampleRaw = samplePos - s.point.xyz;
        float rawLen = length(toSampleRaw);
        float3 rawDir = rawLen > 1e-6 ? (toSampleRaw / rawLen) : emitNormal;
        res.rayOrigin = s.point.xyz + (leaf ? rawDir : N) * rayBias;
        float3 toSample = samplePos - res.rayOrigin;
        float d2 = dot(toSample, toSample);
        float dist = sqrt(max(d2, 1e-8));
        float3 dir = toSample / dist;
        float cosE = max(dot(emitNormal, -dir), 0.0);
        if (cosE <= 0.0) return res;

        res.rayDir = dir;
        res.rayDist = max(dist - 0.002, 0.0);
        float3 liOverPdf = lamp.radiance.rgb * (area * cosE * fade * normScale / max(d2, 1e-4));
        rtxdiEvalBrdfLobes(N, V, dir, albedo, metallic, roughness, transmission, leaf, liOverPdf,
                           res.diffuse, res.specular, res.targetPdf);
        res.valid = res.targetPdf > 0.0;
        return res;
    }

    if (kind == LIGHT_KIND_TUBE) {
        float3 pos = lamp.positionKind.xyz;
        float3 tubeAxis = lamp.directionRange.xyz;
        float halfLen = lamp.shape.x;
        float radius = lamp.radiance.w;
        float tClose = clamp(dot(s.point.xyz - pos, tubeAxis), -halfLen, halfLen);
        float3 closest = pos + tubeAxis * tClose;
        float fade = rangeAttenuation(length(closest - s.point.xyz), lamp.directionRange.w);
        if (fade <= 0.0) return res;

        // Sample the facing half of the cylinder surface (not interior volume disk!).
        float3 axisPos = pos + tubeAxis * ((sampleUv.x * 2.0 - 1.0) * halfLen);
        float3 toSurf = s.point.xyz - axisPos;
        float3 radial = toSurf - tubeAxis * dot(toSurf, tubeAxis);
        float radLen = length(radial);
        float3 nFace, bFace;
        if (radLen > 1e-5) {
            nFace = radial / radLen;
            bFace = cross(tubeAxis, nFace);
        } else {
            rtxdiMakeBasis(tubeAxis, nFace, bFace);
        }
        float3 samplePos = axisPos;
        float cylFactor = 1.0;
        if (radius > 0.0) {
            float phi = (sampleUv.y - 0.5) * RTXDI_PI;
            float3 cylNormal = cos(phi) * nFace + sin(phi) * bFace;
            samplePos = axisPos + radius * cylNormal;
            cylFactor = max(cos(phi), 0.15);
        }
        float3 toSampleRaw = samplePos - s.point.xyz;
        float rawLen = length(toSampleRaw);
        float3 rawDir = rawLen > 1e-6 ? (toSampleRaw / rawLen) : -nFace;
        res.rayOrigin = s.point.xyz + (leaf ? rawDir : N) * rayBias;
        float3 toSample = samplePos - res.rayOrigin;
        float d2 = dot(toSample, toSample);
        float dist = sqrt(max(d2, 1e-8));
        float3 dir = toSample / dist;

        res.rayDir = dir;
        res.rayDist = max(dist - 0.002, 0.0);
        float3 liOverPdf = lamp.radiance.rgb * ((2.0 * halfLen) * fade * normScale * cylFactor / max(d2, max(radius * radius, 0.04)));
        rtxdiEvalBrdfLobes(N, V, dir, albedo, metallic, roughness, transmission, leaf, liOverPdf,
                           res.diffuse, res.specular, res.targetPdf);
        res.valid = res.targetPdf > 0.0;
        return res;
    }

    if (kind == LIGHT_KIND_DIRECTIONAL) {
        float3 axis = lamp.directionRange.xyz;
        float angularSin = lamp.directionRange.w;
        float3 dir = angularSin > 0.0 ? rtxdiSphericalCap(sampleUv, angularSin, axis) : axis;
        res.rayOrigin = s.point.xyz + (leaf ? dir : N) * rayBias;
        res.rayDir = dir;
        res.rayDist = 1e20;
        float3 liOverPdf = lamp.radiance.rgb * ((1.0 - lamp.radiance.w) * normScale);
        rtxdiEvalBrdfLobes(N, V, dir, albedo, metallic, roughness, transmission, leaf, liOverPdf,
                           res.diffuse, res.specular, res.targetPdf);
        res.valid = res.targetPdf > 0.0;
        return res;
    }

    // Point / Sphere and Spot lights:
    float3 delta = lamp.positionKind.xyz - s.point.xyz;
    float d2Center = dot(delta, delta);
    float distCenter = sqrt(max(d2Center, 1e-9));
    float3 axis = delta / distCenter;
    float fade = rangeAttenuation(distCenter, lamp.directionRange.w);
    if (fade <= 0.0) return res;

    float radius = lamp.radiance.w;
    res.rayOrigin = s.point.xyz + (leaf ? axis : N) * rayBias;
    float3 dir = axis;
    float traceDist = max(distCenter - 0.002, 0.0);

    if (radius > 0.0 && distCenter > radius + 1e-3) {
        float sinMax = clamp(radius / distCenter, 0.0, 0.999);
        dir = rtxdiSphericalCap(sampleUv, sinMax, axis);
        float3 oc = res.rayOrigin - lamp.positionKind.xyz;
        float b = dot(oc, dir);
        float c = dot(oc, oc) - radius * radius;
        float disc = max(b * b - c, 0.0);
        traceDist = max(-b - sqrt(disc) - 0.002, 0.0);
    }

    float cone = kind == LIGHT_KIND_SPOT ? spotConeAttenuation(lamp, -dir) : 1.0;
    if (cone <= 0.0) return res;

    // Keep legacy 0.18 floor only for unbounded synthetic benchmark point lights (range == 0 && radius == 0);
    // authored physical lights use true radius^2 / 0.01 inverse-square attenuation.
    float minD2 = (lamp.directionRange.w <= 0.0 && radius <= 0.0) ? 0.18 : max(radius * radius, 0.01);
    float3 liOverPdf = lamp.radiance.rgb * (fade * cone * normScale / max(d2Center, minD2));
    res.rayDir = dir;
    res.rayDist = traceDist;
    rtxdiEvalBrdfLobes(N, V, dir, albedo, metallic, roughness, transmission, leaf, liOverPdf,
                       res.diffuse, res.specular, res.targetPdf);
    res.valid = res.targetPdf > 0.0;
    return res;
}
