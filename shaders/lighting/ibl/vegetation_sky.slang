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

inline float skyHash31(float3 p) {
    float3 q = frac(p * float3(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return frac((q.x + q.y) * q.z);
}

inline float3 evalStarfield(float3 ray, float nightWeight) {
    if (nightWeight <= 0.01 || ray.y <= 0.02) return float3(0.0);
    float3 grid = ray * 175.0;
    float3 cell = floor(grid);
    float3 f = frac(grid) - 0.5;
    float h = skyHash31(cell);
    if (h < 0.989) return float3(0.0);
    float3 jitter = float3(
        skyHash31(cell + 17.1) - 0.5,
        skyHash31(cell + 31.7) - 0.5,
        skyHash31(cell + 59.3) - 0.5
    ) * 0.60;
    float d2 = dot(f - jitter, f - jitter);
    float star = exp(-d2 * 34.0) * smoothstep(0.989, 0.9992, h);
    float horizonFade = smoothstep(0.03, 0.26, ray.y);
    float temp = skyHash31(cell + 97.4);
    float3 tint = lerp(float3(0.76, 0.86, 1.0), float3(1.0, 0.92, 0.78), temp);
    return tint * (star * horizonFade * nightWeight * 1.95);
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
    bool dynamicCycle = (v.params.z & 8u) != 0u;

    float3 horizon;
    float3 sky;
    float3 mistTint;

    if (dynamicCycle) {
        float3 sunDir = normalize(v.sun.xyz);
        float sunElev = sunDir.y;
        float dayT = smoothstep(-0.06, 0.28, sunElev);
        float twilightT = exp(-pow((sunElev - 0.035) / 0.135, 2.0));
        float nightT = 1.0 - smoothstep(-0.14, 0.06, sunElev);

        float2 rayH = normalize(ray.xz + float2(1e-6, 0.0));
        float2 sunH = normalize(sunDir.xz + float2(1e-6, 0.0));
        float sunSide = 0.5 + 0.5 * dot(rayH, sunH);

        float3 dayZenith = float3(0.20, 0.44, 0.76);
        float3 dayHorizon = float3(0.48, 0.64, 0.75);
        float3 twiZenith = float3(0.13, 0.17, 0.36);
        float3 twiHorizon = lerp(float3(0.36, 0.30, 0.48), float3(0.92, 0.44, 0.20), pow(sunSide, 1.35));
        float3 nightZenith = float3(0.030, 0.048, 0.112);
        float3 nightHorizon = float3(0.082, 0.118, 0.215);

        float3 baseZenith = lerp(nightZenith, dayZenith, dayT);
        float3 baseHorizon = lerp(nightHorizon, dayHorizon, dayT);
        float3 zenith = lerp(baseZenith, twiZenith, twilightT * 0.65);
        horizon = lerp(baseHorizon, twiHorizon, twilightT * 0.85);

        float grad = clamp(pow(max(0.0, ray.y), lerp(0.45, 0.58, dayT)), 0.0, 1.0);
        sky = lerp(horizon, zenith, grad);

        // Solar disc, Mie aureole, and warm sunset horizon band.
        float sunDot = max(0.0, dot(ray, sunDir));
        float sunVis = smoothstep(-0.045, 0.03, sunElev);
        float sunAureole = pow(sunDot, 16.0) * (0.24 + 0.42 * twilightT) * sunVis;
        float sunGlowWide = pow(sunDot, 4.0) * 0.24 * twilightT * (1.0 - grad * 0.7);
        float sunDisc = smoothstep(0.99945, 0.99985, sunDot) * sunVis;
        float3 sunHue = lerp(float3(1.0, 0.42, 0.14), float3(1.0, 0.92, 0.76), smoothstep(0.02, 0.35, sunElev));
        sky += sunHue * (sunAureole + sunGlowWide) + sunHue * (sunDisc * 2.8);

        // Opposite silver-blue Moon disc + lunar halo + procedural Astral starfield at night.
        float3 moonDir = normalize(-sunDir);
        float moonVis = smoothstep(-0.02, 0.08, moonDir.y) * nightT;
        float moonDot = max(0.0, dot(ray, moonDir));
        float moonHalo = pow(moonDot, 42.0) * 0.18 * moonVis;
        float moonDisc = smoothstep(0.99925, 0.99972, moonDot) * moonVis;
        sky += float3(0.55, 0.70, 1.0) * moonHalo + float3(0.85, 0.92, 1.0) * (moonDisc * 1.4);
        sky += evalStarfield(ray, nightT);

        mistTint = horizon + sunHue * (0.045 * pow(sunDot, 8.0) * sunVis);
    } else {
        horizon = valley ? float3(0.55, 0.67, 0.71) : float3(0.765, 0.842, 0.851);
        sky = lerp(horizon, float3(0.32, 0.54, 0.73), clamp(high, 0.0, 1.0));
        float glow = pow(max(0.0, dot(ray, v.sun.xyz)), 18.0) * v.sun.w;
        sky += float3(0.18, 0.116, 0.039) * glow;
        mistTint = horizon + float3(0.035, 0.018, 0.0) * glow;
    }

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
        storeSceneColor(index, lerp(color, authoredColor(mistTint), mist));
    }
}
