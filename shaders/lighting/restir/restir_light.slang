#include "lighting/accel/lighting_scene.slang"
#include "lighting/accel/ray_bindings.slang"
#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG RAY_SHADOW_CONFIG_BINDING
#define RESTIR_HISTORY RAY_SHADOW_HISTORY_BINDING
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"
#define SCENE_LIGHT_BINDING RAY_SHADOW_LIGHTS_BINDING
#include "common/scene_lights.slang"
#include "lighting/restir/restir_rtxdi.slang"
#define LIGHTING_NODES RAY_SHADOW_SW_NODES_BINDING
#define LIGHTING_TRIANGLES RAY_SHADOW_SW_TRIANGLES_BINDING
#define SKINNED_SHADOWS
#define SCENE_HAS_DEFORMED (restirCfg.viewport.z != 0u)
#include "lighting/accel/scene_ray_query.slang"

[[vk::binding(RAY_SHADOW_SURFACES_BINDING, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(RAY_SHADOW_SELECTED_BINDING, 0)]] StructuredBuffer<DiReservoir> selected;
#ifdef INITIAL_VISIBILITY
[[vk::binding(RAY_SHADOW_SW_RAW_BINDING, 0)]] RWStructuredBuffer<DiReservoir> verifiedOut;
#else
[[vk::binding(RAY_SHADOW_SW_RAW_BINDING, 0)]] RWStructuredBuffer<Radiance> raw;
#endif
[[vk::binding(RAY_SHADOW_SW_MATERIALS_BINDING, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;
#ifndef INITIAL_VISIBILITY
[[vk::binding(RAY_SHADOW_SW_SUN_MASK_BINDING, 0)]] StructuredBuffer<float> sunShadowMask;
[[vk::binding(RAY_SHADOW_SW_SUN_OUT_BINDING, 0)]] RWStructuredBuffer<float2> rawSunShadow;
#endif

#include "lighting/restir/restir_shadow_eval.slang"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
#ifdef INITIAL_VISIBILITY
    evaluateInitialVisibility(xy);
#else
    evaluateShadow(xy);
#endif
}
