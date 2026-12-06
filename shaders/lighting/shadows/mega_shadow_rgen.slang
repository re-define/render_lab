#include "lighting/accel/lighting_scene.slang"
#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 2
#define RESTIR_HISTORY 3
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"
#include "lighting/restir/restir_lights.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(4, 0)]] StructuredBuffer<Reservoir> selected;
[[vk::binding(5, 0)]] RWStructuredBuffer<Radiance> raw;

#ifdef PROXY_SHADOWS
#define TLAS_OFFSET 24
#else
#define TLAS_OFFSET 32
#endif
#define SCENE_RAY_HARDWARE
#include "lighting/accel/scene_ray_query.slang"
#include "lighting/restir/restir_visibility.slang"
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
