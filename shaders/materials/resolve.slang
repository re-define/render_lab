#pragma once
#include "common/math.slang"
#include "materials/surface.slang"

[[vk::binding(2, 0)]] StructuredBuffer<uint> work;
[[vk::binding(5, 0)]] StructuredBuffer<uint> texels;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> pixels;
[[vk::binding(7, 0)]] StructuredBuffer<uint4> bins;

#define PBR_TEXELS texels
#include "common/pbr_diffuse.slang"
#include "materials/lighting_abi.slang"

struct ResolveParams {
    [[vk::offset(60)]] uint materialBin;
    uint lightingFlags;
};
[[vk::push_constant]] ResolveParams p;

inline bool hasSceneLights() {
    return (p.lightingFlags & LIGHTING_FLAG_SCENE_LIGHTS) != 0u;
}
inline bool hasShadowMask() {
    return (p.lightingFlags & LIGHTING_FLAG_SHADOW_MASK) != 0u;
}
inline bool hasDeferredStack() {
    return (p.lightingFlags & LIGHTING_FLAG_DEFERRED_STACK) != 0u;
}
inline bool hasDirectSignal() {
    return (p.lightingFlags & LIGHTING_FLAG_HAS_DIRECT) != 0u;
}
inline bool hasIndirectSignal() {
    return (p.lightingFlags & LIGHTING_FLAG_HAS_INDIRECT) != 0u;
}
inline bool hasEnvSignal() {
    return (p.lightingFlags & LIGHTING_FLAG_HAS_ENV) != 0u;
}
inline float sampleSunShadowMask(uint pixel) {
    return hasShadowMask() ? shadowMask[pixel] : 1.0;
}
inline float3 diffuseIrradiance(uint pixel) {
    return hasIndirectSignal() ? indirectLight[pixel].rgb : float3(0.0);
}

static const float3 resolvePalette[10] = {
    float3(57.0, 212.0, 155.0),
    float3(78.0, 165.0, 255.0),
    float3(255.0, 206.0, 75.0),
    float3(250.0, 118.0, 69.0),
    float3(204.0, 111.0, 246.0),
    float3(32.0, 207.0, 217.0),
    float3(244.0, 110.0, 165.0),
    float3(138.0, 210.0, 74.0),
    float3(170.0, 145.0, 250.0),
    float3(249.0, 238.0, 213.0)
};

inline void storeColor(uint pixel, float3 linear, float lightingReactive = 0.0) {
    pixels[pixel] = float4(max(linear, float3(0.0)), 1.0 - saturate(lightingReactive));
}

#include "materials/virtual_material.slang"
#include "materials/physical_surface.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 localID : SV_GroupThreadID) {
    uint idx = (groupID.x + 32768u * groupID.y) * 64u + localID.x;
    uint4 bin = bins[p.materialBin];
    if (idx >= bin.x) return;
    SurfaceCamera cam = surfaceCameraBuf[0];
    uint pixel = work[bin.y + idx];
    uint2 vis = visibilityAtIndex(pixel, cam.screen);
    Item item = objectItems[vis.x - 1u];
    Instance obj = item.obj;
    if ((obj.tex.w & GEOMETRY_VIEW) != 0u) {
        bool voxel = item.refs.w != 0u && (((Cluster*)packU64(surfaceAddrs[item.refs.z]))[vis.y >> 6u].meta.w & VOXEL_CLUSTER) != 0u;
        float3 pathColor = voxel ? float3(0.08, 0.57, 0.83) : float3(0.83, 0.36, 0.075);
        storeColor(pixel, pathColor);
        return;
    }
    if (item.refs.w != 0u && (obj.tex.w & 32u) != 0u) {
        Cluster c = ((Cluster*)packU64(surfaceAddrs[item.refs.z]))[vis.y >> 6u];
        float3 color = resolvePalette[min(c.meta.z & 0xffu, 9u)] / 255.0;
        storeColor(pixel, pow(color, float3(2.2)));
        return;
    }
    float4 clip[3];
    float3 pos[3];
    float3 norms[3];
    float2 uv[3];
    uint mask;
    uint2 pixelCoord = uint2(pixel % cam.screen.x, pixel / cam.screen.x);
    surfaceTriangle(item, vis.y, clip, pos, norms, uv, mask);
    float2 xy = float2(pixelCoord) + 0.5;
    float2 stepNdc = 2.0 / float2(cam.screen);
    float2 ndc = xy * stepNdc - 1.0;
    float3 b = barycentric(clip, ndc);
    float2 surfaceUv = interp2(uv, b);
    float3 n = interp3(norms, b);
    if (dot(n, n) < 1e-12) n = cross(pos[1] - pos[0], pos[2] - pos[0]);
    float3 N = normalize(n);
    float3 worldPos = interp3(pos, b);
    float3 V = normalize(cam.eye.xyz - worldPos);
    float3 L = normalize(float3(-0.45, 0.8, 0.65));
    if (dot(N, V) < 0.0) N = -N;
    uint2 tex = min(uint2(frac(surfaceUv) * float2(obj.tex.yz)), obj.tex.yz - 1u);
    float3 encodedColor = unpackUnorm4x8(texels[obj.tex.x + tex.y * obj.tex.y + tex.x]).rgb;
#ifdef FILTERED_BASE_COLOR
    float2 coord = clamp(surfaceUv * float2(obj.tex.yz) - 0.5, float2(0.0), float2(obj.tex.yz - 1u));
    uint2 lo = uint2(coord);
    uint2 hi = min(lo + 1u, obj.tex.yz - 1u);
    float2 f = frac(coord);
    float3 x0 = lerp(
        unpackUnorm4x8(texels[obj.tex.x + lo.y * obj.tex.y + lo.x]).rgb,
        unpackUnorm4x8(texels[obj.tex.x + lo.y * obj.tex.y + hi.x]).rgb,
        f.x
    );
    float3 x1 = lerp(
        unpackUnorm4x8(texels[obj.tex.x + hi.y * obj.tex.y + lo.x]).rgb,
        unpackUnorm4x8(texels[obj.tex.x + hi.y * obj.tex.y + hi.x]).rgb,
        f.x
    );
    encodedColor = lerp(x0, x1, f.y);
#endif
    float3 linearBase = (obj.tex.w >> 17u) != 0u
        ? sampleVirtual(obj, clip, uv, ndc, surfaceUv).rgb
        : surfaceLinear(encodedColor);
    float2 physicalUv = surfaceUv;
    float2 secondaryUv;
    float3 emission = surfaceResponse(item, vis.y, pos, uv, b, N, physicalUv, secondaryUv);
    float3 albedo;
    if (pbrPalette(obj.mr.xyz)) {
        float3 paletteColor;
        float2 paletteMr;
        samplePbrPaletteBary(obj.mr.xyz, obj.params.xy, uv, b, paletteColor, paletteMr);
        albedo = obj.color.rgb * paletteColor;
        obj.params.xy = paletteMr;
    } else {
        obj.params.xy = pbrFactors(obj.params.xy, obj.mr.xyz, physicalUv);
        albedo = obj.color.rgb * linearBase;
    }
    obj.params.y = geometricSpecularAaRoughness(obj.params.y, clip, norms, ndc, stepNdc, b);
#ifdef PIXEL_POSITION_MATERIAL
    float3 light = shadePosition(pixel, albedo, worldPos, N, V, surfaceUv, obj);
#elif defined(SURFACE_MATERIAL)
    float3 light = shadeSurface(pixel, albedo, N, V, surfaceUv, obj);
#else
    float3 light = shadeLighting(pixel, albedo, worldPos, N, V, obj);
#endif
    if ((obj.tex.w & 1u) != 0u) {
        float3 w = float3(clip[0].w, clip[1].w, clip[2].w);
        float3 a = b * w / dot(b, w);
        float3 bx = barycentric(clip, ndc + float2(stepNdc.x, 0.0));
        float3 by = barycentric(clip, ndc + float2(0.0, stepNdc.y));
        float3 fw = abs(bx * w / dot(bx, w) - a) + abs(by * w / dot(by, w) - a);
        float3 dist = a / max(fw, float3(0.00001));
        for (uint j = 0u; j < 3u; ++j) if ((mask & (1u << j)) == 0u) dist[j] = 1e5;
        light *= lerp(0.16, 1.0, smoothstep(0.55, 1.5, min(dist.x, min(dist.y, dist.z))));
    }
    // Forward NRD ReLAX direct-lighting transition mask (encoded in `directLight.moments.w`
    // when Denoise::Relax == 3 is active) via HDR alpha (`1 - reactive`) into TAA.
    float lightingReactive = (hasDirectSignal() && restirCfg.controls.y > 2.5)
        ? saturate(directLight[pixel].moments.w)
        : 0.0;
    storeColor(pixel, light + emission, lightingReactive);
}
