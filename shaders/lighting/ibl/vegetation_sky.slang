#include "common/visibility_image.slang"

[[vk::binding(1, 0)]] Texture2D<float> sceneDepth;

#define SCENE_COLOR_BINDING 2
#include "common/effect_color.slang"

struct ViewData {
    float4x4 inverseVP;
    float4 eye;
    float4 sun;
    uint4 params;
    float4x4 vp;
    float4 haze;
};
[[vk::binding(3, 0)]] StructuredBuffer<ViewData> viewBuf;

// Contact shadows resolve thin nearby blades against the bank and neighbouring leaves.
inline float contact(ViewData v, float3 world, float eyeDistance) {
    if (v.params.w != 1u || v.sun.w <= 0.0 || eyeDistance > 42.0) return 0.0;
    float shadow = 0.0;
    for (int i = 0; i < 7; ++i) {
        float stepLength = 0.07 * pow(1.75, float(i));
        float3 samplePos = world + v.sun.xyz * stepLength;
        float4 clip = mul(v.vp, float4(samplePos, 1.0));
        if (clip.w <= 0.0) break;
        float2 uv = clip.xy / clip.w * 0.5 + 0.5;
        if (any(uv < float2(0.0)) || any(uv >= float2(1.0))) break;
        int2 xy = int2(uv * float2(v.params.xy));
        float z = sceneDepth.Load(int3(xy, 0));
        if (z <= 0.0) continue;
        float4 hit = mul(v.inverseVP, float4((float2(xy) + 0.5) * 2.0 / float2(v.params.xy) - 1.0, z, 1.0));
        float gap = length(samplePos - v.eye.xyz) - length(hit.xyz / hit.w - v.eye.xyz);
        float bias = 0.024 + 0.0013 * eyeDistance;
        float thickness = bias + 0.14 + 0.15 * stepLength;
        shadow = max(shadow, smoothstep(bias, bias + 0.045, gap) * (1.0 - smoothstep(thickness, thickness + 0.12, gap)));
    }
    return shadow * (1.0 - smoothstep(21.0, 42.0, eyeDistance)) * v.sun.w;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    ViewData v = viewBuf[0];
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= v.params.xy)) return;
    uint index = xy.y * v.params.x + xy.x;
    float2 ndc = (float2(xy) + 0.5) * 2.0 / float2(v.params.xy) - 1.0;
    float depth = sceneDepth.Load(int3(int2(xy), 0));
    float4 p = mul(v.inverseVP, float4(ndc, max(depth, 0.00001), 1.0));
    float3 delta = p.xyz / p.w - v.eye.xyz;
    float3 ray = normalize(delta);
    float high = pow(max(0.0, ray.y), 0.52);
    bool valley = v.params.w == 2u;
    float3 horizon = valley ? float3(0.55, 0.67, 0.71) : float3(0.765, 0.842, 0.851);
    float3 sky = lerp(horizon, float3(0.32, 0.54, 0.73), clamp(high, 0.0, 1.0));
    float glow = pow(max(0.0, dot(ray, v.sun.xyz)), 18.0) * v.sun.w;
    sky += float3(0.18, 0.116, 0.039) * glow;
    if (visibilityAt(xy).x == 0u) {
        if ((v.params.z & 2u) == 0u) storeSceneColor(index, authoredColor(sky));
    } else if ((v.params.z & 1u) == 0u) {
        float3 color = loadSceneColor(index);
        // Never apply post-shade contact darkening when deferred lighting/GI is active (bit 2),
        // because multiplying post-shade HDR radiance falsely darkens GI, point lights, and emissives.
        if ((v.params.z & 4u) == 0u) {
            color *= lerp(float3(1.0), float3(0.67, 0.74, 0.82), contact(v, p.xyz / p.w, length(delta)));
        }
        float distanceM = length(delta);
        float mist = v.haze.w > 0.0
            ? v.haze.z * smoothstep(v.haze.x, v.haze.y, distanceM)
            : 0.65 * (1.0 - exp(-(valley ? 0.0029 : 0.0045) * max(0.0, distanceM - 12.0)));
        storeSceneColor(index, lerp(color, authoredColor(horizon + float3(0.035, 0.018, 0.0) * glow), mist));
    }
}
