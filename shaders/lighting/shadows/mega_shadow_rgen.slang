#include "lighting/accel/lighting_scene.slang"
#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 2
#define RESTIR_HISTORY 3
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"
#define SCENE_LIGHT_BINDING 1
#include "common/scene_lights.slang"
#include "lighting/restir/restir_rtxdi.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(4, 0)]] StructuredBuffer<DiReservoir> selected;
[[vk::binding(5, 0)]] RWStructuredBuffer<Radiance> raw;
[[vk::binding(6, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;

#ifdef PROXY_SHADOWS
#define TLAS_OFFSET 32
#else
#define TLAS_OFFSET 40
#endif
#define SCENE_RAY_HARDWARE
#include "lighting/accel/scene_ray_query.slang"
#include "lighting/restir/restir_shadow_eval.slang"

#ifdef SCENE_RAY_INLINE
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (all(xy < screenSize)) evaluateShadow(xy);
}
#else
[shader("raygeneration")]
void main() {
    evaluateShadow(DispatchRaysIndex().xy);
}
#endif
