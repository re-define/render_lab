#include "lighting/accel/lighting_scene.slang"
#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 2
#define RESTIR_HISTORY 3
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"
#define SCENE_LIGHT_BINDING 1
#include "common/scene_lights.slang"
#include "lighting/restir/restir_rtxdi.slang"
#define LIGHTING_NODES 5
#define LIGHTING_TRIANGLES 6
#define SKINNED_SHADOWS
#define SCENE_HAS_DEFORMED (restirCfg.viewport.z != 0u)
#include "lighting/accel/scene_ray_query.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(4, 0)]] StructuredBuffer<DiReservoir> selected;
[[vk::binding(7, 0)]] RWStructuredBuffer<Radiance> raw;
[[vk::binding(10, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;

#include "lighting/restir/restir_shadow_eval.slang"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    evaluateShadow(xy);
}
