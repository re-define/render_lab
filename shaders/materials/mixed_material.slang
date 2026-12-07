#define LIGHTING_MATERIAL
#define RESOLVE_BINDING_BYTES 60
#include "materials/resolve.slang"
#include "lighting/restir/restir_types.slang"
#define IBL_TABLES 8
#define IBL_CONFIG 9
#include "lighting/ibl/ibl.slang"
#include "lighting/ibl/ibl_brdf.slang"

struct PointLightControlsData {
    float4 directReprojection;
    uint4 directOptions;
    uint4 directViewport;
    float4 directControls;
};

[[vk::binding(10, 0)]] StructuredBuffer<Radiance> direct;
[[vk::binding(11, 0)]] StructuredBuffer<PointLightControlsData> pointLightControlsBuf;
[[vk::binding(12, 0)]] StructuredBuffer<float4> indirectLight;
#define SCENE_LIGHT_BINDING 13
#include "common/scene_lights.slang"
[[vk::binding(14, 0)]] StructuredBuffer<float> shadowMask;

float3 shadeLighting(uint pixel, float3 albedo, float3 position, float3 n, float3 v, Instance obj) {
    if ((obj.tex.w & LIGHT_EMITTER) != 0u) return albedo * 4.0;
    uint indirectCount;
    uint indirectStride;
    indirectLight.GetDimensions(indirectCount, indirectStride);
    uint maskCount;
    uint maskStride;
    shadowMask.GetDimensions(maskCount, maskStride);
    float sunVis = (maskCount > 4u && pixel < maskCount) ? shadowMask[pixel] : shadowMask[0];
    float directScale = pointLightControlsBuf[0].directControls.x;
    float3 bounce = pixel < indirectCount
        ? indirectLight[pixel].rgb * (directScale > 0.0 ? directScale : 1.0)
        : float3(0.0);
    float3 lighting = directScale > 0.0 ? direct[pixel].color.rgb * (directScale * sunVis) : float3(0.0);
    float transmission = 0.0;
#ifdef CEL
    float energy = luma(lighting);
    float band = energy < 0.18 ? 0.07 : energy < 0.65 ? 0.40 : 0.84;
    lighting *= band / max(0.04, energy);
#else
    transmission = obj.params.w;
    lighting *= (1.0 - obj.params.x) * (1.0 - transmission);
    if (transmission > 0.0) {
        float3 scatter = float3(0.0);
        uint count = sceneLightHeader().x;
        for (uint i = 0u; i < count; ++i) {
            float3 L;
            float distanceToLight;
            float3 irradiance = lightAt(sceneLightAt(i), position, L, distanceToLight);
            scatter += irradiance * max(-dot(n, L), 0.0);
        }
        lighting += scatter * (transmission * (1.0 - obj.params.x) / 3.14159265);
    }
#endif
    float iblExposure = iblControlsBuf[0].controls.x;
    float3 environment = iblExposure > 0.0
        ? environmentLighting(albedo, n, v, obj.params.xy, transmission) * iblExposure
        : float3(0.0);
    return albedo * lighting + pbrDiffuse(albedo, obj.params.xy, dot(n, v)) * bounce + environment;
}
