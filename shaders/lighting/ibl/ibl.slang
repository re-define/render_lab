#pragma once
#include "common/math.slang"

struct IblControlsData {
    float4x4 inverseVP;
    float4 cameraEye;
    float4 controls; // exposure multiplier, yaw, display channel (0=combined, 1=diffuse, 2=specular), maxMip
    uint4 dimensions;
    float4 sh[9];    // pre-convolved L2 spherical harmonics irradiance / PI
};

[[vk::binding(IBL_TABLES, 0)]] TextureCube<float4> iblCube;
[[vk::binding(IBL_CONFIG, 0)]] StructuredBuffer<IblControlsData> iblControlsBuf;
[[vk::binding(0, 1)]] SamplerState iblLinearSampler;

inline float3 iblRotate(float3 direction) {
    float yaw = iblControlsBuf[0].controls.y;
    float c = cos(yaw);
    float s = sin(yaw);
    return float3(c * direction.x - s * direction.z, direction.y, s * direction.x + c * direction.z);
}

inline float3 iblPrefilter(float3 direction, float mip) {
    return max(iblCube.SampleLevel(iblLinearSampler, iblRotate(direction), mip).rgb, float3(0.0));
}

inline float3 iblIrradiance(float3 normal) {
    float3 n = iblRotate(normal);
    IblControlsData cfg = iblControlsBuf[0];
    float3 e = cfg.sh[0].rgb
        + cfg.sh[1].rgb * n.y
        + cfg.sh[2].rgb * n.z
        + cfg.sh[3].rgb * n.x
        + cfg.sh[4].rgb * (n.x * n.y)
        + cfg.sh[5].rgb * (n.y * n.z)
        + cfg.sh[6].rgb * (3.0 * n.z * n.z - 1.0)
        + cfg.sh[7].rgb * (n.x * n.z)
        + cfg.sh[8].rgb * (n.x * n.x - n.y * n.y);
    return max(e, float3(0.0));
}

inline float3 iblToneMap(float3 radiance) {
    float3 x = max(radiance, float3(0.0)) * iblControlsBuf[0].controls.x;
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}
