#define PIXEL_POSITION_MATERIAL
#include "materials/resolve.slang"

inline float mineralHash(float3 p) {
    p = frac(p * float3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return frac((p.x + p.y) * p.z);
}

inline float mineralNoise(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    return lerp(
        lerp(
            lerp(mineralHash(i), mineralHash(i + float3(1.0, 0.0, 0.0)), f.x),
            lerp(mineralHash(i + float3(0.0, 1.0, 0.0)), mineralHash(i + float3(1.0, 1.0, 0.0)), f.x),
            f.y
        ),
        lerp(
            lerp(mineralHash(i + float3(0.0, 0.0, 1.0)), mineralHash(i + float3(1.0, 0.0, 1.0)), f.x),
            lerp(mineralHash(i + float3(0.0, 1.0, 1.0)), mineralHash(i + float3(1.0, 1.0, 1.0)), f.x),
            f.y
        ),
        f.z
    );
}

float3 shadePosition(uint pixel, float3 base, float3 position, float3 N, float3 V, float2 uv, Instance obj) {
    float sunVis = sampleSunShadowMask(pixel);
    float3 diffuseLight = float3(0.0);
    float3 specLight = float3(0.0);
    float3 ambientLight = float3(0.0);
    float3 R = reflect(-V, N);
    float iblExposure = hasEnvSignal() ? iblControlsBuf[0].controls.x : 0.0;
    if (hasSceneLights()) {
        uint count = sceneLightHeader().x;
        for (uint i = 0u; i < count; ++i) {
            SceneLight light = sceneLightAt(i);
            uint kind = sceneLightKind(light);
            ambientLight += ambientFill(light, N);
            if (kind == LIGHT_KIND_HEMISPHERE) continue;
            float3 L;
            float distanceToLight;
            float3 energy = lightAt(light, position, L, distanceToLight);
            float vis = kind == LIGHT_KIND_DIRECTIONAL ? sunVis : 1.0;
            float nl = max(dot(N, L), 0.0);
            diffuseLight += energy * (nl * vis);
            specLight += energy * (vis * pow(max(dot(reflect(-L, N), V), 0.0), 42.0));
        }
    } else if (!hasEnvSignal() && !hasDirectSignal()) {
        // Standalone preview fallback when no scene lights or IBL are authored.
        float3 L = normalize(float3(-0.37, 0.82, 0.44));
        diffuseLight = float3(max(0.0, dot(N, L)) * sunVis);
        specLight = float3(0.77, 0.90, 0.94) * (sunVis * pow(max(dot(reflect(-L, N), V), 0.0), 42.0));
        ambientLight = float3(0.49);
    }
    if (hasDirectSignal()) {
        float directScale = restirCfg.controls.x;
        if (directScale > 0.0) diffuseLight = directLight[pixel].color.rgb * directScale;
    }
    float3 bounce = diffuseIrradiance(pixel);
    if (iblExposure > 0.0 && !hasIndirectSignal()) {
        ambientLight += iblIrradiance(N) * iblExposure;
    }
#ifdef WATER
    float fresnel = 0.055 + 0.71 * pow(1.0 - max(dot(N, V), 0.0), 3.0);
    float3 sky = iblExposure > 0.0
        ? iblPrefilter(R, 0.08 * max(iblControlsBuf[0].controls.w, 1.0)) * iblExposure
        : (hasSceneLights()
            ? max(ambientLight, float3(0.08, 0.14, 0.18))
            : lerp(float3(0.23, 0.44, 0.49), float3(0.68, 0.86, 0.95), smoothstep(-0.12, 0.78, R.y)));
    float ribbons = pow(0.5 + 0.5 * sin(uv.y * 125.0 + position.z * 4.0 + 5.0 * N.x), 7.0);
    float foam = smoothstep(0.14, 0.92, uv.x) * (0.73 + 0.27 * ribbons);
    float3 waterLit = base * (ambientLight + 0.73 * diffuseLight + bounce);
    float3 liquid = lerp(waterLit, sky, fresnel);
    liquid += 0.46 * specLight + float3(0.77, 0.90, 0.94) * (0.028 * ribbons);
    float3 foamTint = max(ambientLight + 0.65 * diffuseLight + bounce, float3(0.25));
    return lerp(liquid, float3(0.78, 0.93, 0.92) * min(foamTint, float3(1.5)), foam);
#else
    float grain = mineralNoise(position * 17.0);
    float mottling = mineralNoise(position * 2.1);
    float2 tile = position.xz / float2(1.12, 0.89);
    float tileRow = floor(tile.y);
    tile.x += 0.5 * (tileRow - 2.0 * floor(tileRow * 0.5));
    float2 edge = abs(frac(tile) - 0.5);
    float seam = smoothstep(0.468, 0.495, max(edge.x, edge.y)) * smoothstep(0.8, 0.97, N.y);
    float3 stone = base * (ambientLight + 0.66 * diffuseLight + bounce)
        * (0.80 + 0.24 * mottling + 0.105 * grain) * (1.0 - 0.28 * seam);
    if (!hasSceneLights() && !hasEnvSignal()) {
        float3 haze = pow(float3(32.0, 44.0, 56.0) / 255.0, float3(2.2));
        return lerp(stone, haze, smoothstep(10.0, 21.0, length(position.xz)));
    }
    return stone;
#endif
}
