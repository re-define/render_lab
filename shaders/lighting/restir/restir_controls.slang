#pragma once

static const uint RESTIR_FLAG_HAS_UNBOUNDED      = 1u << 0u;
static const uint RESTIR_FLAG_SEPARATE_SUN_SIGMA = 1u << 1u;

struct RestirConfigData {
    float4 reprojection;     // .xy: previous minus current jitter in render pixels; .z: screen pre-trace max distance (m); .w: bitcast secondary split directional index+1 (0 = disabled)
    uint4 options;           // sampling mode, point lights, initial candidates, reference samples
    uint4 viewport;
    float4 controls;         // exposure, denoiser, light normalization, indirect estimator
    float4 canopySky;        // .rgb: summed diffuse sky irradiance of active scene lights; .w: >0.5 when pre-shade VSM sunShadowMask is bound
    float4x4 viewProjection; // current camera view-projection for short-range screen-space ray march
    int4 worldVoxelOrigin;   // .xyz: wrapped (region_origin * 200) for GI-1.2 cells; .w: split primary sun index (-1 = disabled)
    float4 rebaseShift;      // floating-origin offset added to prior-frame world anchors on rebase frames
    float4 cameraEye;        // current camera world position for view-dependent GGX ReSTIR DI
    float4 gridOriginCell;   // .xyz: world-snapped 3D light grid min corner; .w: cell size in metres (0 = grid disabled)
    uint4 gridDims;          // .xyz: grid dimensions (32, 16, 32); .w: RESTIR_FLAG_* bitmask
    float4 projParams;       // .x: invFocalPx = 2 / (h * proj[1][1]); .yzw: camera forward unit vector
};

[[vk::binding(RESTIR_CONFIG, 0)]] StructuredBuffer<RestirConfigData> restirConfigBuf;

#define restirCfg (restirConfigBuf[0])
#define screenSize (restirConfigBuf[0].viewport.xy)

inline int restirPrimarySunIndex() {
    return restirCfg.worldVoxelOrigin.w;
}

inline int restirSecondaryDirIndex() {
    uint encoded = asuint(restirCfg.reprojection.w);
    return encoded > 0u ? int(encoded - 1u) : -1;
}

inline bool restirIsSplitLight(uint lightIdx) {
    int idx = int(lightIdx);
    return idx == restirPrimarySunIndex() || idx == restirSecondaryDirIndex();
}

inline bool restirHasSunShadowMask() {
    return restirCfg.canopySky.w > 0.5;
}

inline bool restirHasLocalGrid() {
    return restirCfg.gridOriginCell.w > 0.0 && restirCfg.gridDims.x > 0u && restirCfg.gridDims.y > 0u && restirCfg.gridDims.z > 0u;
}

inline bool restirHasUnboundedLights() {
    return (restirCfg.gridDims.w & RESTIR_FLAG_HAS_UNBOUNDED) != 0u;
}

inline bool restirSeparateSunSigma() {
    return (restirCfg.gridDims.w & RESTIR_FLAG_SEPARATE_SUN_SIGMA) != 0u && restirPrimarySunIndex() >= 0;
}

inline float restirInvFocalPx() {
    return restirCfg.projParams.x > 0.0 ? restirCfg.projParams.x : (1.0 / max(float(screenSize.y), 1.0));
}

inline float3 restirCameraForward() {
    float3 f = restirCfg.projParams.yzw;
    return dot(f, f) > 0.25 ? f : float3(0.0, 0.0, -1.0);
}

inline float restirLinearViewZ(float3 worldPos) {
    return max(dot(worldPos - restirCfg.cameraEye.xyz, restirCameraForward()), 1e-3);
}

inline uint indexAt(uint2 xy) {
    return xy.y * screenSize.x + xy.x;
}

inline bool inScreen(int2 xy) {
    return all(xy >= int2(0, 0)) && all(xy < int2(screenSize));
}
