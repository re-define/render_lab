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

[[vk::binding(RAY_SHADOW_SURFACES_BINDING, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(RAY_SHADOW_SELECTED_BINDING, 0)]] StructuredBuffer<DiReservoir> selected;
#ifdef INITIAL_VISIBILITY
[[vk::binding(RAY_SHADOW_HW_RAW_BINDING, 0)]] RWStructuredBuffer<DiReservoir> verifiedOut;
#else
[[vk::binding(RAY_SHADOW_HW_RAW_BINDING, 0)]] RWStructuredBuffer<Radiance> raw;
#endif
[[vk::binding(RAY_SHADOW_HW_MATERIALS_BINDING, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;

#ifdef INITIAL_VISIBILITY
#ifdef PROXY_SHADOWS
#define TLAS_OFFSET RAY_TLAS_PUSH_OFFSET(RAY_SHADOW_PROXY_BINDING_COUNT)
#else
#define TLAS_OFFSET RAY_TLAS_PUSH_OFFSET(RAY_SHADOW_MEGA_BINDING_COUNT)
#endif
#else
#ifdef PROXY_SHADOWS
[[vk::binding(RAY_SHADOW_HW_PROXY_SUN_MASK_BINDING, 0)]] StructuredBuffer<float> sunShadowMask;
[[vk::binding(RAY_SHADOW_HW_PROXY_SUN_OUT_BINDING, 0)]] RWStructuredBuffer<float2> rawSunShadow;
#define TLAS_OFFSET RAY_TLAS_PUSH_OFFSET(RAY_SHADOW_PROXY_FINAL_BINDING_COUNT)
#else
[[vk::binding(RAY_SHADOW_HW_MEGA_SUN_MASK_BINDING, 0)]] StructuredBuffer<float> sunShadowMask;
[[vk::binding(RAY_SHADOW_HW_MEGA_SUN_OUT_BINDING, 0)]] RWStructuredBuffer<float2> rawSunShadow;
#define TLAS_OFFSET RAY_TLAS_PUSH_OFFSET(RAY_SHADOW_MEGA_FINAL_BINDING_COUNT)
#endif
#endif
#define SCENE_RAY_HARDWARE
#include "lighting/accel/scene_ray_query.slang"
#include "lighting/restir/restir_shadow_eval.slang"

#ifdef SCENE_RAY_INLINE
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (all(xy < screenSize)) {
#ifdef INITIAL_VISIBILITY
        evaluateInitialVisibility(xy);
#else
        evaluateShadow(xy);
#endif
    }
}
#else
[shader("raygeneration")]
void main() {
#ifdef INITIAL_VISIBILITY
    evaluateInitialVisibility(DispatchRaysIndex().xy);
#else
    evaluateShadow(DispatchRaysIndex().xy);
#endif
}
#endif
