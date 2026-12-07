#include "materials/pbr_impl.slang"
#define LIGHTING_MATERIAL
#ifdef SCENE_LIGHTING
#define SCENE_LIGHT_BINDING 8
#include "common/scene_lights.slang"
[[vk::binding(9, 0)]] StructuredBuffer<float> shadowMask;
#define RESOLVE_BINDING_BYTES 40
#endif
#include "materials/resolve.slang"

#ifdef SCENE_LIGHTING
#include "materials/pbr_scene_impl.slang"
float3 shadeLighting(uint pixel, float3 albedo, float3 position, float3 N, float3 V, Instance obj) {
    uint maskCount, maskStride;
    shadowMask.GetDimensions(maskCount, maskStride);
    float sunVis = (maskCount > 4u && pixel < maskCount) ? shadowMask[pixel] : shadowMask[0];
    return shadeScenePbr(albedo, position, N, V, obj.params.xy, obj.params.w, sunVis);
}
#else
float3 shadeLighting(uint pixel, float3 albedo, float3 position, float3 N, float3 V, Instance obj) {
    return shadeMaterial(albedo, N, V, normalize(float3(-0.45, 0.8, 0.65)), obj.params.xy, obj.params.w);
}
#endif
