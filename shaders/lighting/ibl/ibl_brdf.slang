#pragma once
#include "common/pbr_model.slang"
#include "lighting/ibl/ibl.slang"

// Analytical split-sum Smith-GGX DFG approximation (Lazarov / Karis / UE5)
// paired with Fdez-Aguera (2019) multi-scattering energy conservation.
inline float2 envBrdfDfg(float nv, float roughness) {
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return saturate(float2(-1.04, 1.04) * a004 + r.zw);
}

inline float3 environmentLighting(
    float3 albedo,
    float3 n,
    float3 v,
    float2 params,
    float transmission,
    bool includeDiffuse = true
) {
    float metal = saturate(params.x);
    float roughness = saturate(params.y);
    float nv = clamp(dot(n, v), 0.001, 1.0);
    float3 f0 = surfaceF0(albedo, metal);

    // Multi-scattering energy compensation (Fdez-Aguera 2019): recovers ~40% lost energy on rough metals.
    float2 dfg = envBrdfDfg(nv, roughness);
    float ess = max(dfg.x + dfg.y, 1e-4);
    float ems = 1.0 - ess;
    float3 fAvg = f0 + (1.0 - f0) / 21.0;
    float3 fSs = f0 * dfg.x + dfg.y;
    float3 fMs = fSs * fAvg * ems / max(float3(1.0) - fAvg * ems, float3(1e-4));
    float3 kS = fSs + fMs;
    float3 kD = max(float3(1.0) - kS, float3(0.0)) * (1.0 - metal);

    float channel = iblControlsBuf[0].controls.z;
    bool evalDiffuse = includeDiffuse || channel == 1.0;
    float3 diffuse = float3(0.0);
    if (evalDiffuse) {
        float3 irradiance = iblIrradiance(n);
        if (transmission > 0.0) irradiance = lerp(irradiance, iblIrradiance(-n), transmission);
        diffuse = irradiance * albedo * kD;
    }

    float3 reflection = reflect(-v, n);
    float maxMip = max(iblControlsBuf[0].controls.w, 1.0);
    float3 filtered = iblPrefilter(reflection, roughness * maxMip);
    float3 specular = filtered * kS;

    if (channel == 1.0) return diffuse;
    if (channel == 2.0) return specular;
    return diffuse + specular;
}
