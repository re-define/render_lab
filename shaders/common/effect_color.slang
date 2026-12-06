#pragma once

[[vk::binding(SCENE_COLOR_BINDING, 0)]] RWStructuredBuffer<float4> sceneColorPixels;

inline float3 loadSceneColor(uint index) {
    return sceneColorPixels[index].rgb;
}

inline void storeSceneColor(uint index, float3 rgb) {
    sceneColorPixels[index] = float4(rgb, 1.0);
}

inline float3 authoredColor(float3 srgb) {
    return pow(max(srgb, float3(0.0)), float3(2.2));
}
