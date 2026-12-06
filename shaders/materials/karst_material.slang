#pragma once
#include "common/math.slang"

inline float3 rockScan(float2 uv, uint3 image) {
    uint2 size = image.yz;
    float2 p = frac(uv) * float2(size) - 0.5;
    uint2 lo = uint2(int2(floor(p)) + int2(size)) % size;
    uint2 hi = (lo + 1u) % size;
    float2 f = frac(p);
    float3 a = lerp(
        unpackUnorm4x8(texels[image.x + lo.y * size.x + lo.x]).rgb,
        unpackUnorm4x8(texels[image.x + lo.y * size.x + hi.x]).rgb,
        f.x
    );
    float3 b = lerp(
        unpackUnorm4x8(texels[image.x + hi.y * size.x + lo.x]).rgb,
        unpackUnorm4x8(texels[image.x + hi.y * size.x + hi.x]).rgb,
        f.x
    );
    return pow(lerp(a, b, f.y), float3(2.2));
}

inline float3 karstAlbedo(float3 position, float3 normal, uint3 image) {
#ifdef LIMESTONE
    // All planes are anchored in world space; blend across changes of face orientation.
    float3 weights = pow(abs(normal), float3(3.0));
    weights /= max(dot(weights, float3(1.0)), 0.0001);
    float2 bed = float2(dot(position.xz, float2(0.76, 0.65)), position.y);
    float broad = noise2(bed * 0.24) * 0.50 + noise2(position.zy * 0.48) * 0.30 + noise2(position.xy * 1.20) * 0.20;
    float grain = dot(weights, float3(noise2(position.yz * 4.2), noise2(position.zx * 4.2), noise2(position.xy * 4.2)));
    float3 scan = weights.x * rockScan(position.zy / 5.6, image)
                + weights.y * rockScan(position.xz / 5.6, image)
                + weights.z * rockScan(position.xy / 5.6, image);
    float runoff = noise2(float2(bed.x * 1.7 + broad, position.y * 0.14));
    float value = dot(scan, float3(0.2126, 0.7152, 0.0722));
    float3 stone = lerp(float3(value), scan, 0.45) * float3(1.78, 1.73, 1.60) * (0.78 + 0.34 * broad + 0.15 * runoff);
    float moss = smoothstep(0.41, 0.91, normal.y + (broad - 0.54) * 1.35 + 0.38 * (grain - 0.5));
    return lerp(stone, stone * float3(0.52, 0.72, 0.39), moss * 0.83);
#else
    float2 p = position.xz;
    float cover = noise2(p * 0.065 + noise2(p * 0.17));
    float2 rotated = mul(mat2FromCols(float2(0.8, 0.6), float2(-0.6, 0.8)), p);
    float3 scan = lerp(
        rockScan(p / 46.0, image),
        rockScan(rotated / 32.0 + float2(0.61, 0.27), image),
        smoothstep(0.25, 0.75, cover)
    );
    float value = dot(scan, float3(0.2126, 0.7152, 0.0722));
    float3 earth = lerp(float3(value), scan, 0.36) * float3(2.35, 2.39, 2.30);
    float moss = 1.0 - smoothstep(0.34, 0.72, cover + 0.18 * (noise2(p * 1.7) - 0.5));
    return lerp(earth, earth * float3(0.65, 1.08, 0.66), moss);
#endif
}
