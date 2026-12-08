#include "materials/pbr_impl.slang"
#define LIGHTING_MATERIAL
#include "materials/resolve.slang"
#include "materials/pbr_scene_impl.slang"

float3 shadeLighting(uint pixel, float3 albedo, float3 position, float3 N, float3 V, Instance obj) {
    float sunVis = sampleSunShadowMask(pixel);
    if (hasDeferredStack() || hasSceneLights()) {
        if ((obj.tex.w & LIGHT_EMITTER) != 0u) return albedo * 4.0;
        float transmission = obj.params.w;
        float directScale = hasDirectSignal() ? restirCfg.controls.x : 0.0;
        float3 direct = float3(0.0);
        if (hasDirectSignal()) {
            // ReSTIR DI already traces shadow rays for all lights; do not double-shadow with VSM sunVis.
            float3 lighting = directScale > 0.0
                ? directLight[pixel].color.rgb * directScale
                : float3(0.0);
            lighting *= (1.0 - obj.params.x) * (1.0 - transmission);
            if (transmission > 0.0 && hasSceneLights()) {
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
            direct = albedo * lighting;
        } else if (hasSceneLights()) {
            direct = shadeScenePbrDirect(albedo, position, N, V, obj.params.xy, transmission, sunVis);
            if (!hasDeferredStack() && !hasEnvSignal() && !hasIndirectSignal()) {
                direct += albedo * (1.0 - obj.params.x) * 0.14;
            }
        }
        float3 bounce = hasIndirectSignal()
            ? pbrDiffuse(albedo, obj.params.xy, dot(N, V))
                * indirectLight[pixel].rgb
                * (directScale > 0.0 ? directScale : 1.0)
            : float3(0.0);
        float iblExposure = hasEnvSignal() ? iblControlsBuf[0].controls.x : 0.0;
        float3 environment = iblExposure > 0.0
            ? environmentLighting(albedo, N, V, obj.params.xy, transmission) * iblExposure
            : float3(0.0);
        return direct + bounce + environment;
    }
    return albedo * (1.0 - obj.params.x) * 0.14
        + (3.0 * sunVis) * pbrDirect(albedo, N, V, normalize(float3(-0.45, 0.8, 0.65)), obj.params.xy, obj.params.w);
}
