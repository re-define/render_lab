#include "materials/pbr_impl.slang"
#define LIGHTING_MATERIAL
#include "materials/resolve.slang"
#include "materials/pbr_scene_impl.slang"

float3 shadeLighting(uint pixel, float3 albedo, float3 position, float3 N, float3 V, Instance obj) {
    float sunVis = sampleSunShadowMask(pixel);
    if (hasDeferredStack()) {
        if ((obj.tex.w & LIGHT_EMITTER) != 0u) return albedo * 4.0;
        float directScale = hasDirectSignal() ? restirCfg.controls.x : 0.0;
        float3 bounce = hasIndirectSignal()
            ? indirectLight[pixel].rgb * (directScale > 0.0 ? directScale : 1.0)
            : float3(0.0);
        float3 lighting = directScale > 0.0
            ? directLight[pixel].color.rgb * (directScale * sunVis)
            : float3(0.0);
        float transmission = obj.params.w;
        lighting *= (1.0 - obj.params.x) * (1.0 - transmission);
        if (transmission > 0.0) {
            float3 scatter = float3(0.0);
            uint count = sceneLightHeader().x;
            for (uint i = 0u; i < count; ++i) {
                float3 L;
                float distanceToLight;
                float3 irradiance = lightAt(sceneLightAt(i), position, L, distanceToLight);
                scatter += irradiance * max(-dot(N, L), 0.0);
            }
            lighting += scatter * (transmission * (1.0 - obj.params.x) / 3.14159265);
        }
        float iblExposure = hasEnvSignal() ? iblControlsBuf[0].controls.x : 0.0;
        float3 environment = iblExposure > 0.0
            ? environmentLighting(albedo, N, V, obj.params.xy, transmission) * iblExposure
            : float3(0.0);
        return albedo * lighting + pbrDiffuse(albedo, obj.params.xy, dot(N, V)) * bounce + environment;
    }
    if (hasSceneLights()) {
        return shadeScenePbr(albedo, position, N, V, obj.params.xy, obj.params.w, sunVis);
    }
    return albedo * 0.14
        + (3.0 * sunVis) * pbrDirect(albedo, N, V, normalize(float3(-0.45, 0.8, 0.65)), obj.params.xy, obj.params.w);
}
