#pragma once

// Seven horizontal tiles contain signed distances at 30-degree light intervals.
inline float faceDistance(uint base, uint size, uint tile, float2 uv) {
    float2 p = clamp(uv * float(size) - 0.5, float2(0.0), float2(size - 1u));
    uint2 lo = uint2(p);
    uint2 hi = min(lo + 1u, uint2(size - 1u));
    uint stride = 7u * size;
    uint origin = base + tile * size;
    float2 f = frac(p);
    float2 top = float2(
        float(texels[origin + lo.y * stride + lo.x] & 255u),
        float(texels[origin + lo.y * stride + hi.x] & 255u)
    );
    float2 bottom = float2(
        float(texels[origin + hi.y * stride + lo.x] & 255u),
        float(texels[origin + hi.y * stride + hi.x] & 255u)
    );
    return lerp(lerp(top.x, top.y, f.x), lerp(bottom.x, bottom.y, f.x), f.y) / 255.0 - 0.5;
}

inline float3 shadeSurface(uint pixel, float3 albedo, float3 normal, float3 V, float2 uv, Instance obj) {
    float3 keyDir = normalize(float3(sin(obj.params.z), 0.45, cos(obj.params.z)));
    float3 keyColor = float3(1.0);
    if (hasSceneLights()) {
        uint count = sceneLightHeader().x;
        float bestPower = 0.0;
        for (uint i = 0u; i < count; ++i) {
            SceneLight light = sceneLightAt(i);
            if (sceneLightKind(light) == LIGHT_KIND_DIRECTIONAL && light.radiance.w < 0.5) {
                float power = luma(light.radiance.rgb);
                if (power > bestPower) {
                    bestPower = power;
                    keyDir = normalize(light.directionRange.xyz);
                    float peak = max(max(light.radiance.r, light.radiance.g), max(light.radiance.b, 1e-3));
                    keyColor = lerp(float3(1.0), light.radiance.rgb / peak, 0.45);
                }
            }
        }
    }
    float lit = step(obj.params.w, dot(normal, keyDir));
    // The head material also contains eye and mouth islands outside the face chart.
    if (obj.routing.w != 0u && uv.y > 0.235 && uv.y < 0.89 && uv.x > 0.025 && uv.x < 0.975) {
        float angle = asfloat(obj.routing.z);
        if (angle < 0.0) uv.x = 1.0 - uv.x;
        float phase = clamp(abs(angle), 0.0, 1.0) * 6.0;
        uint tile = uint(phase);
        float a = faceDistance(obj.routing.y, obj.routing.w, tile, uv);
        float b = faceDistance(obj.routing.y, obj.routing.w, min(tile + 1u, 6u), uv);
        lit = smoothstep(-0.009, 0.009, lerp(a, b, frac(phase)));
    }
    lit *= sampleSunShadowMask(pixel);
    float3 cel = albedo * lerp(float3(0.54, 0.43, 0.55), keyColor, lit);
    float3 bounce = pbrDiffuse(albedo, obj.params.xy, dot(normal, V)) * diffuseIrradiance(pixel);
    float iblExposure = hasEnvSignal() ? iblControlsBuf[0].controls.x : 0.0;
    float3 env = iblExposure > 0.0
        ? environmentLighting(albedo, normal, V, obj.params.xy, 0.0, !hasIndirectSignal()) * (iblExposure * 0.35)
        : float3(0.0);
    return cel + bounce + env;
}
