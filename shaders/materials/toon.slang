#include "materials/toon_impl.slang"
#ifdef SCENE_LIGHTING
#define SCENE_LIGHT_BINDING 8
#include "common/scene_lights.slang"
#include "materials/toon_lights.slang"
#define LIGHTING_MATERIAL
#define RESOLVE_BINDING_BYTES 36
#else
inline float3 shadeMaterial(float3 albedo, float3 N, float3 V, float3 L, float2 parameters) {
    return shadeToon(albedo, N, V, L, parameters);
}
#endif
#include "materials/resolve.slang"

#ifdef SCENE_LIGHTING
float3 shadeLighting(uint pixel, float3 albedo, float3 position, float3 N, float3 V, Instance obj) {
    return shadeSceneToon(albedo, position, N);
}
#endif
