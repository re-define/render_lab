#pragma once
#include "common/math.slang"
#include "materials/surface.slang"

// Cooked RGBA tiles use the same 64 KiB file/physical pages as geometry.
static const uint textureTile = 256u;

inline uint4 textureHeader(uint handle) {
    SurfaceCamera cam = surfaceCameraBuf[0];
    return ((uint4*)packU64(surfaceAddrs[cam.virtualTable]))[handle - 1u];
}

inline uint2 mipSize(uint4 header, uint mip) {
    return max(uint2(1u, 1u), header.yz >> mip);
}

inline uint textureUnit(uint4 header, uint mip, uint2 texel) {
    uint unit = header.x;
    for (uint i = 0u; i < mip; ++i) {
        uint2 tiles = (mipSize(header, i) + textureTile - 1u) / textureTile;
        unit += tiles.x * tiles.y;
    }
    return unit + (texel.y / textureTile) * ((mipSize(header, mip).x + textureTile - 1u) / textureTile) + texel.x / textureTile;
}

inline uint textureMip(uint4 header, float4 clip[3], float2 uv[3], float2 ndc, float2 coord) {
    SurfaceCamera cam = surfaceCameraBuf[0];
    float2 stepNdc = 2.0 / float2(cam.screen);
    float2 dx = (interp2(uv, barycentric(clip, ndc + float2(stepNdc.x, 0.0))) - coord) * float2(header.yz);
    float2 dy = (interp2(uv, barycentric(clip, ndc + float2(0.0, stepNdc.y))) - coord) * float2(header.yz);
    return uint(clamp(floor(log2(max(1.0, max(length(dx), length(dy))))), 0.0, float(findMSB(max(header.y, header.z)))));
}

#ifndef TEXTURE_FEEDBACK
#include "common/pbr_model.slang"
#ifndef ATLAS_TEXELS
#define ATLAS_TEXELS texels
#endif

inline float4 unpackVirtual(uint word) {
    float4 v = unpackUnorm4x8(word);
    return float4(surfaceLinear(v.rgb), v.a);
}

inline float4 virtualTexel(uint4 header, uint mip, int2 texel, uint3 tail) {
    SurfaceCamera cam = surfaceCameraBuf[0];
    uint2 size = mipSize(header, mip);
    uint2 xy = uint2((texel % int2(size) + int2(size)) % int2(size));
    uint4* table = (uint4*)packU64(surfaceAddrs[cam.virtualTable]);
    for (; mip < header.w; ++mip) {
        uint index = table[textureUnit(header, mip, xy)].x;
        if (index != 0u) {
            uint2 tile = xy / textureTile;
            uint2 local = xy % textureTile;
            uint word = local.y * min(textureTile, size.x - tile.x * textureTile) + local.x;
            uint* pageWords = (uint*)packU64(surfaceAddrs[index - 1u + word / 16384u]);
            return unpackVirtual(pageWords[word % 16384u]);
        }
        size = mipSize(header, mip + 1u);
        xy = min(xy / 2u, size - 1u);
    }
    uint offset = tail.x;
    for (uint level = header.w; level < mip; ++level) {
        uint2 prior = mipSize(header, level);
        offset += prior.x * prior.y;
    }
    return unpackVirtual(ATLAS_TEXELS[offset + xy.y * size.x + xy.x]);
}

inline float4 sampleVirtual(Instance obj, float4 clip[3], float2 uv[3], float2 ndc, float2 coord) {
    uint4 h = textureHeader(obj.tex.w >> 17u);
    uint mip = textureMip(h, clip, uv, ndc, coord);
    float2 q = frac(coord) * float2(mipSize(h, mip)) - 0.5;
    int2 lo = int2(floor(q));
    float2 f = frac(q);
    return lerp(
        lerp(virtualTexel(h, mip, lo, obj.tex.xyz), virtualTexel(h, mip, lo + int2(1, 0), obj.tex.xyz), f.x),
        lerp(virtualTexel(h, mip, lo + int2(0, 1), obj.tex.xyz), virtualTexel(h, mip, lo + int2(1, 1), obj.tex.xyz), f.x),
        f.y
    );
}
#endif
