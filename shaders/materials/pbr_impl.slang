#pragma once
#include "common/pbr_model.slang"

// Height-correlated Smith-GGX visibility term V = G2 / (4 * nl * nv) (Heitz 2014).
inline float smithGgxCorrelated(float nv, float nl, float a2) {
    float ggxV = nl * sqrt(nv * nv * (1.0 - a2) + a2);
    float ggxL = nv * sqrt(nl * nl * (1.0 - a2) + a2);
    return 0.5 / max(ggxV + ggxL, 1e-5);
}

inline float3 pbrDirect(float3 albedo, float3 N, float3 V, float3 L, float2 parameters, float transmission) {
    float nl = max(dot(N, L), 0.0);
    float3 H = normalize(V + L);
    float nv = max(dot(N, V), 0.001);
    float nh = max(dot(N, H), 0.0);
    float rough = clamp(parameters.y, 0.06, 1.0);
    float a2 = pow(rough, 4.0);
    float d = nh * nh * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * d * d);
    float Vis = smithGgxCorrelated(nv, nl, a2);
    float3 F0 = surfaceF0(albedo, parameters.x);
    float3 F = F0 + (1.0 - F0) * schlickWeight(dot(V, H));
    float diffuseCosine = lerp(nl, max(-dot(N, L), 0.0), transmission);
    return diffuseCosine * (1.0 - F) * (1.0 - parameters.x) * albedo / 3.14159265
        + nl * F * D * Vis;
}

// Energy-preserving representative-point GGX specular for finite-extent area / sphere / tube lights.
inline float3 pbrAreaSpecular(
    float3 albedo,
    float3 N,
    float3 V,
    float3 L,
    float2 parameters,
    float radiusEff,
    float distEff
) {
    float nl = max(dot(N, L), 0.0);
    if (nl <= 0.0) return float3(0.0);
    float3 H = normalize(V + L);
    float nv = max(dot(N, V), 0.001);
    float nh = max(dot(N, H), 0.0);
    float rough = clamp(parameters.y, 0.06, 1.0);
    float alpha = rough * rough;
    float alphaPrime = saturate(alpha + radiusEff / (2.0 * max(distEff, radiusEff)));
    float specNorm = alpha / max(alphaPrime, 1e-4);
    specNorm *= specNorm;
    float a2 = alphaPrime * alphaPrime;
    float d = nh * nh * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * d * d);
    float Vis = smithGgxCorrelated(nv, nl, a2);
    float3 F0 = surfaceF0(albedo, parameters.x);
    float3 F = F0 + (1.0 - F0) * schlickWeight(dot(V, H));
    return (nl * specNorm) * F * D * Vis;
}

inline float3 pbrAreaDiffuseWeight(float3 albedo, float2 parameters, float nv) {
    float3 F0 = surfaceF0(albedo, parameters.x);
    float3 F = F0 + (1.0 - F0) * schlickWeight(nv);
    return (1.0 - F) * (1.0 - parameters.x) * albedo / 3.14159265;
}

inline float3 shadeMaterial(float3 albedo, float3 N, float3 V, float3 L, float2 parameters, float transmission) {
    return albedo * 0.14 + 3.0 * pbrDirect(albedo, N, V, L, parameters, transmission);
}

inline float3 shadeMaterial(float3 albedo, float3 N, float3 V, float3 L, float2 parameters) {
    return shadeMaterial(albedo, N, V, L, parameters, 0.0);
}
