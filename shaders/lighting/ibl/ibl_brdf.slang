#pragma once
#include "common/pbr_model.slang"
#include "lighting/ibl/ibl.slang"

inline float3 environmentLighting(float3 albedo, float3 n, float3 v, float2 params, float transmission) {
    float metal = saturate(params.x);
    float roughness = saturate(params.y);
    float nv = clamp(dot(n, v), 0.001, 1.0);
    float3 f0 = surfaceF0(albedo, metal);
    float3 f = diffuseFresnel(f0, roughness, nv);
    float3 irradiance = iblSample(0u, n);
    if (transmission > 0.0) irradiance = lerp(irradiance, iblSample(0u, -n), transmission);
    float3 diffuse = irradiance * albedo * (1.0 - f) * (1.0 - metal);
    float3 reflection = reflect(-v, n);
    float level = roughness * 6.0;
    uint lo = uint(level);
    uint hi = min(lo + 1u, 6u);
    float3 filtered = lerp(iblSample(4u + 2u * lo, reflection), iblSample(4u + 2u * hi, reflection), frac(level));
    float2 brdf = iblBrdf(float2(nv, roughness));
    float3 specular = filtered * (f0 * brdf.x + brdf.y);
    float channel = iblControlsBuf[0].controls.z;
    if (channel == 1.0) return diffuse;
    if (channel == 2.0) return specular;
    return diffuse + specular;
}
