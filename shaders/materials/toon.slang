#define LIGHTING_MATERIAL
#include "materials/resolve.slang"
#include "materials/toon_lights.slang"

float3 shadeLighting(uint pixel, float3 albedo, float3 position, float3 N, float3 V, Instance obj) {
    float sunVis = sampleSunShadowMask(pixel);
    if (hasDeferredStack() || hasSceneLights()) {
        if ((obj.tex.w & LIGHT_EMITTER) != 0u) return albedo * 4.0;
        float directScale = hasDirectSignal() ? restirCfg.controls.x : 0.0;
        float3 direct = float3(0.0);
        if (hasDirectSignal()) {
            float3 lighting = directScale > 0.0
                ? directLight[pixel].color.rgb * directScale
                : float3(0.0);
            float energy = luma(lighting);
            float band = energy < 0.18 ? 0.07 : energy < 0.65 ? 0.40 : 0.84;
            lighting *= band / max(0.04, energy);
            direct = albedo * lighting;
        } else if (hasSceneLights()) {
            direct = shadeSceneToonDirect(albedo, position, N, sunVis);
            if (!hasDeferredStack() && !hasEnvSignal() && !hasIndirectSignal()) {
                direct += albedo * 0.16;
            }
        }
        float3 bounce = hasIndirectSignal()
            ? pbrDiffuse(albedo, obj.params.xy, dot(N, V))
                * indirectLight[pixel].rgb
                * (directScale > 0.0 ? directScale : 1.0)
            : float3(0.0);
        float iblExposure = hasEnvSignal() ? iblControlsBuf[0].controls.x : 0.0;
        float3 environment = iblExposure > 0.0
            ? environmentLighting(albedo, N, V, obj.params.xy, 0.0) * iblExposure
            : float3(0.0);
        return direct + bounce + environment;
    }
    float3 L = normalize(float3(-0.45, 0.8, 0.65));
    float nl = max(dot(N, L), 0.0) * sunVis;
    return albedo * (nl > 0.7 ? 1.0 : nl > 0.3 ? 0.64 : 0.32);
}
