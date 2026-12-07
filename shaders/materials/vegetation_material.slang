#ifdef SCENE_LIGHTING
#define SCENE_LIGHT_BINDING 8
#include "common/scene_lights.slang"
[[vk::binding(9, 0)]] StructuredBuffer<float> shadowMask;
#define RESOLVE_BINDING_BYTES 40
#endif
#ifdef RIVER_GROUND
#define FILTERED_BASE_COLOR
#endif
#ifdef GI_STUDY
#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 9
#include "lighting/restir/restir_controls.slang"
[[vk::binding(8, 0)]] StructuredBuffer<Radiance> directLight;
[[vk::binding(10, 0)]] StructuredBuffer<float4> indirectLight;
#define RESOLVE_BINDING_BYTES 44
#define PIXEL_POSITION_MATERIAL
#elif defined(SCENE_LIGHTING)
#define PIXEL_POSITION_MATERIAL
#else
#define POSITION_MATERIAL
#endif
#include "materials/resolve.slang"
#include "common/leaf_light.slang"

#if defined(BARK) || defined(GROUND)
inline float hash2(float2 p) {
    float3 q = frac(float3(p.x, p.y, p.x) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return frac((q.x + q.y) * q.z);
}

inline float noise2(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    return lerp(
        lerp(hash2(i), hash2(i + float2(1.0, 0.0)), f.x),
        lerp(hash2(i + float2(0.0, 1.0)), hash2(i + float2(1.0, 1.0)), f.x),
        f.y
    );
}
#endif

#if defined(LIMESTONE) || defined(KARST_SOIL)
#include "materials/karst_material.slang"
#endif

inline float3 lightFoliage(float3 normal, float3 L) {
    float facing = dot(normal, L);
#if defined(BARK) || defined(GROUND)
    return float3(0.45 * max(0.0, facing));
#else
    return 0.52 * leafResponse(facing);
#endif
}

float3 shadePosition(
#if defined(GI_STUDY) || defined(SCENE_LIGHTING)
    uint pixel,
#endif
    float3 albedo,
    float3 position,
    float3 normal,
    float3 V,
    float2 uv,
    Instance obj
) {
    float skyWeight = 0.48 + 0.52 * max(normal.y, 0.0);
#ifdef GROUND
    float groundVariation = noise2(position.xz * 0.29 + float2(4.2, 1.6));
    float detail = noise2(position.xz * 5.7) - 0.5;
    float dry = noise2(position.xz * 0.91 + float2(5.0));
#if defined(LIMESTONE) || defined(KARST_SOIL)
    albedo = obj.color.rgb * karstAlbedo(position, normal, obj.tex.xyz);
#elif defined(RIVER_GROUND)
    float stones = noise2(position.xz * 25.0 + noise2(position.xz * 4.0) * 1.8);
    float sod = noise2(position.xz * 3.7 + 2.0 * groundVariation);
    albedo *= (0.78 + groundVariation * 0.21 + sod * 0.21 + detail * 0.20);
    albedo += float3(0.036, 0.031, 0.020) * smoothstep(0.65, 0.91, stones) / (1.0 + length(surfaceCameraBuf[0].eye.xyz - position) * 0.10);
#else
    float trail = 1.9 * sin(position.z * 0.055) + 0.75 * sin(position.z * 0.029);
    float track = 1.0 - smoothstep(0.70, 1.48, abs(position.x - trail) + (dry - 0.5) * 0.67);
    float3 meadow = lerp(float3(0.064, 0.132, 0.024), float3(0.167, 0.217, 0.052), groundVariation);
    float3 earth = lerp(float3(0.139, 0.093, 0.042), float3(0.267, 0.193, 0.103), dry);
    albedo *= lerp(meadow, earth, track * 0.86) * (0.86 + dry * 0.30 + detail * 0.23 / (1.0 + length(surfaceCameraBuf[0].eye.xyz - position) * 0.018));
#endif
#elif defined(BARK)
    // UV height is measured on the undeformed branch, keeping the grain attached in wind.
    float2 grain = float2(uv.x * 22.0, uv.y * 1.48);
    float ridges = noise2(grain + float2(noise2(grain * 0.23) * 3.2, 0.0));
    float detail = noise2(float2(uv.x * 15.0, uv.y * 9.0));
    if (uv.x > 1.5) {
        float lenticels = smoothstep(0.60, 0.78, noise2(float2(uv.x * 8.0, uv.y * 24.0)));
        albedo *= lerp(float3(0.93, 0.96, 1.0), float3(0.27, 0.24, 0.21), lenticels) * (0.85 + 0.22 * detail);
    } else {
        float fissures = smoothstep(0.24, 0.65, ridges);
        albedo *= lerp(float3(0.33, 0.38, 0.42), float3(1.06, 0.98, 0.85), fissures) * (0.77 + 0.34 * detail);
    }
#else
    float tip = clamp(uv.y, 0.0, 1.0);
    float4 modelCol3 = matCol(obj.model, 3);
    if (uv.x > 1.5) {
        float sky = clamp(uv.x - 2.0, 0.0, 1.0);
        float exposed = smoothstep(0.18, 0.97, sky);
        float grove = 0.5 + 0.5 * sin(dot(modelCol3.xz, float2(0.19, 0.11)) + 1.8 * sin(modelCol3.z * 0.12));
        albedo *= lerp(float3(0.69, 0.79, 0.78), float3(1.13, 1.12, 0.99), exposed);
        albedo *= lerp(float3(0.84, 0.94, 1.03), float3(1.14, 1.04, 0.86), 0.62 * grove + 0.38 * tip);
        skyWeight = lerp(0.22, 1.0, sky);
    } else if (uv.x < 0.0) {
        float patchTone = 0.5 + 0.5 * sin(dot(modelCol3.xz, float2(0.19, 0.27)) + 1.7 * sin(modelCol3.z * 0.15));
        if (uv.x < -2.7) {
            albedo = lerp(float3(0.24, 0.19, 0.074), float3(0.49, 0.40, 0.19), patchTone) * clamp(albedo.g / 0.24, 0.4, 1.1);
        } else {
            float mature = clamp(-1.0 - uv.x, 0.0, 1.0);
            albedo *= lerp(float3(0.33, 0.40, 0.28), float3(1.24, 1.12, 0.74), smoothstep(0.0, 0.79, tip));
            albedo *= lerp(float3(0.86, 0.97, 1.05), float3(1.26, 1.09, 0.79), 0.55 * patchTone + 0.45 * mature);
        }
        normal = normalize(normal * 0.66 + float3(0.0, 0.46, 0.0));
    } else {
        float tone = frac(uv.x);
        albedo *= lerp(float3(0.63, 0.85, 1.06), float3(1.13, 1.10, 0.67), tone * 0.80 + tip * 0.19);
        albedo *= 0.78 + 0.22 * tip;
    }
#endif
#ifdef GI_STUDY
    float3 direct = albedo * directLight[pixel].color.rgb;
    float3 bounce = restirCfg.controls.w > 0.0
        ? pbrDiffuse(albedo, obj.params.xy, dot(normal, V)) * indirectLight[pixel].rgb
        : float3(0.0);
    return (direct + bounce) * restirCfg.controls.x;
#else
    float3 illumination = lerp(float3(0.20, 0.24, 0.26), float3(0.38, 0.41, 0.43), max(normal.y, 0.0)) * skyWeight;
#ifdef SCENE_LIGHTING
    uint maskCount = 0u;
    uint maskStride = 0u;
    shadowMask.GetDimensions(maskCount, maskStride);
    float sunVis = (maskCount > 4u && pixel < maskCount) ? shadowMask[pixel] : shadowMask[0];
    uint count = sceneLightHeader().x;
    for (uint i = 0u; i < count; ++i) {
        SceneLight light = sceneLightAt(i);
        float3 L;
        float distanceToLight;
        float3 energy = lightAt(light, position, L, distanceToLight);
        illumination += skyEnergy(light) * skyWeight;
        float vis = light.positionKind.w < 0.5 ? sunVis : 1.0;
        illumination += energy * vis * lightFoliage(normal, L);
    }
#else
    illumination += float3(1.35, 1.16, 0.87) * lightFoliage(normal, normalize(float3(-0.42, 0.73, 0.55)));
#endif
    return albedo * illumination;
#endif
}
