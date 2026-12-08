#define TRANSPARENT_SURFACE
#include "common/math.slang"
#include "materials/surface.slang"
#include "materials/blend_triangles.slang"
#include "materials/pbr_impl.slang"
#include "materials/toon_impl.slang"
#define SCENE_LIGHT_BINDING 8
#include "common/scene_lights.slang"
#include "materials/toon_lights.slang"
#include "materials/pbr_scene_impl.slang"

[[vk::binding(0, 0)]] Texture2D<float> opaqueDepth;
[[vk::binding(2, 0)]] StructuredBuffer<uint> counts;
[[vk::binding(5, 0)]] StructuredBuffer<uint> entries;
[[vk::binding(6, 0)]] StructuredBuffer<ProjectedTriangle> triangles;
[[vk::binding(7, 0)]] StructuredBuffer<uint> texels;

#define PBR_TEXELS texels
#include "common/pbr_diffuse.slang"
#include "materials/virtual_material.slang"
#include "materials/physical_surface.slang"

[[vk::binding(9, 0)]] RWStructuredBuffer<float4> pixels;
#ifdef MOTION_OUTPUT
#include "common/motion.slang"
[[vk::binding(10, 0)]] RWStructuredBuffer<MotionSample> samples;
#define USER_OFFSET 44
#else
#define USER_OFFSET 40
#endif

struct BlendResolveParams {
    [[vk::offset(USER_OFFSET)]] uint total;
    [[vk::offset(USER_OFFSET + 4)]] uint capacity;
    [[vk::offset(USER_OFFSET + 8)]] uint sceneLit;
};
[[vk::push_constant]] BlendResolveParams p;

// Homogeneous edge functions also cover near-plane intersections. An infinitesimal
// common sample displacement breaks shared-edge ties, so adjacent faces blend once.
inline bool covers(ProjectedTriangle t, float2 ndc, out float z) {
    z = 0.0;
    float3 w = float3(t.clip[0].w, t.clip[1].w, t.clip[2].w);
    float3 x = float3(t.clip[0].x, t.clip[1].x, t.clip[2].x) - ndc.x * w;
    float3 y = float3(t.clip[0].y, t.clip[1].y, t.clip[2].y) - ndc.y * w;
    // Adjacent triangles must compute opposite signed edge functions exactly.
    // A contracted multiply-subtract can round both evaluations outside at a shared diagonal.
    float3 lx = x.yzx;
    float3 ly = y.zxy;
    float3 rx = x.zxy;
    float3 ry = y.yzx;
    float3 e = spirv_asm {
        %left = OpFMul $$float3 $lx $ly;
        OpDecorate %left NoContraction;
        %right = OpFMul $$float3 $rx $ry;
        OpDecorate %right NoContraction;
        %diff = OpFSub $$float3 %left %right;
        OpDecorate %diff NoContraction;
        result = OpCopyObject $$float3 %diff;
    };
    float det = e.x + e.y + e.z;
    if (det == 0.0) return false;
    float3 b = e / det;
    if (any(b < float3(0.0))) return false;
    float3 dx = cross(-w, y) * sign(det);
    float3 dy = cross(x, -w) * sign(det);
    for (int i = 0; i < 3; ++i) {
        if (e[i] == 0.0 && (dx[i] < 0.0 || (dx[i] == 0.0 && dy[i] <= 0.0))) return false;
    }
    float cw = dot(b, w);
    if (cw <= 0.0) return false;
    z = dot(b, float3(t.clip[0].z, t.clip[1].z, t.clip[2].z)) / cw;
    return z >= 0.0 && z <= 1.0;
}

inline float4 shadeLayer(uint index, float2 ndc) {
    uint2 src = triangles[index].source.xy;
    Item item = objectItems[src.x];
    Instance obj = item.obj;
    float4 clip[3];
    float3 pos[3];
    float3 normals[3];
    float2 uv[3];
    uint mask;
    surfaceTriangle(item, src.y, clip, pos, normals, uv, mask);
    float3 b = barycentric(clip, ndc);
    float2 coord = interp2(uv, b);
    uint2 tex = min(uint2(frac(coord) * float2(obj.tex.yz)), obj.tex.yz - 1u);
    float4 sampleValue = unpackUnorm4x8(texels[obj.tex.x + tex.y * obj.tex.y + tex.x]);
    sampleValue.rgb = surfaceLinear(sampleValue.rgb);
    if ((obj.tex.w >> 17u) != 0u) sampleValue = sampleVirtual(obj, clip, uv, ndc, coord);
    float3 albedo = obj.color.rgb * (pbrPalette(obj.mr.xyz) ? pbrPaletteColor(obj.mr.xyz, coord) : sampleValue.rgb);
    float alpha = clamp(obj.color.a * sampleValue.a, 0.0, 1.0);
    float3 position = interp3(pos, b);
    float3 V = normalize(surfaceCameraBuf[0].eye.xyz - position);
    float3 normal = interp3(normals, b);
    if (dot(normal, normal) < 1e-12) normal = cross(pos[1] - pos[0], pos[2] - pos[0]);
    float3 N = normalize(normal);
    if (dot(N, V) < 0.0) N = -N;
    float2 secondaryUv;
    float3 emission = surfaceResponse(item, src.y, pos, uv, b, N, coord, secondaryUv);
    float2 mr = pbrFactors(obj.params.xy, obj.mr.xyz, coord);
    float transmission = obj.routing.x == 0u ? obj.params.w : 0.0;
    float3 radiance = p.sceneLit != 0u
        ? shadeScenePbr(albedo, position, N, V, mr, transmission)
        : shadeMaterial(albedo, N, V, normalize(float3(-0.45, 0.8, 0.65)), mr, transmission);
    if (obj.routing.x == 1u) {
        radiance = shadeToon(albedo, N, V, normalize(float3(-0.45, 0.8, 0.65)), mr);
        if (p.sceneLit != 0u) radiance = shadeSceneToon(albedo, position, N);
    }
    return float4(radiance + emission, alpha);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    SurfaceCamera cam = surfaceCameraBuf[0];
    uint2 pixel = dispatchThreadID.xy;
    if (any(pixel >= cam.screen)) return;
    uint tile = tileIndex(pixel, cam.screen.x);
    uint count = counts[tile];
    if (count == 0u) return;
    bool overflow = count > p.capacity;
    uint candidates = overflow ? p.total : count;
    float2 ndc = (float2(pixel) + 0.5) * 2.0 / float2(cam.screen) - 1.0;
    float opaque = opaqueDepth.Load(int3(int2(pixel), 0)).x;
    // Gather the closest eight remaining fragments. Repeat for deep overlap without
    // truncating geometry; ties use the stable triangle index, independent of tile insertion.
    static const int Batch = 8;
    float through = 1.0;
    float lastZ = 2.0;
    uint lastIndex = 0u;
    float3 radiance = float3(0.0);
    for (;;) {
        float depths[Batch] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        uint indices[Batch] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        int found = 0;
        for (uint i = 0u; i < candidates; ++i) {
            uint index = overflow ? i : entries[tile * p.capacity + i];
            ProjectedTriangle t = triangles[index];
            float z;
            if (t.source.z == 0u || !covers(t, ndc, z) || z < opaque
                || z > lastZ || (z == lastZ && index <= lastIndex)) {
                continue;
            }
            int at = found;
            while (at > 0 && (depths[at - 1] < z || (depths[at - 1] == z && indices[at - 1] > index))) {
                if (at < Batch) {
                    depths[at] = depths[at - 1];
                    indices[at] = indices[at - 1];
                }
                --at;
            }
            if (at < Batch) {
                depths[at] = z;
                indices[at] = index;
                found = min(found + 1, Batch);
            }
        }
        for (int j = 0; j < found && through > 0.0; ++j) {
            float4 layer = shadeLayer(indices[j], ndc);
            radiance += through * layer.a * layer.rgb;
            through *= 1.0 - layer.a;
        }
        if (found < Batch || through == 0.0) break;
        lastZ = depths[found - 1];
        lastIndex = indices[found - 1];
    }
    if (through == 1.0) return;
    uint destination = pixel.y * cam.screen.x + pixel.x;
#ifdef MOTION_OUTPUT
    // Preserve background velocity under translucent layers while flagging continuous temporal
    // reactivity; only invalidate background correspondence once opacity dominates (>= 0.85).
    float coverage = 1.0 - through;
    if (coverage >= 0.85) {
        // Tag 1 is reserved: entity tokens begin at 4, and sky uses 0.
        MotionSample ms;
        ms.offset = float2(0.0);
        ms.previousDepth = -1.0;
        ms.previousTag = 0u;
        ms.currentTag = 1u;
        ms.flags = packMotionReactive(MOTION_REACTIVE, coverage);
        samples[destination] = ms;
    } else if (coverage > 0.01) {
        MotionSample ms = samples[destination];
        ms.flags = packMotionReactive(ms.flags, coverage);
        samples[destination] = ms;
    }
#endif
    pixels[destination] = float4(radiance + through * pixels[destination].rgb, 1.0);
}
