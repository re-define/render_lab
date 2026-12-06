#pragma once
#define RESTIR_CONFIG 8
#include "lighting/restir/restir_controls.slang"

[[vk::binding(9, 0)]] StructuredBuffer<float4> diffuseBounce;

inline float3 diffuseIrradiance(uint pixel) {
    return restirCfg.controls.w > 0.0 ? diffuseBounce[pixel].rgb : float3(0.0);
}
