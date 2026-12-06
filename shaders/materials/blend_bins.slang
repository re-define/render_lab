#define TRANSPARENT_SURFACE
#include "common/math.slang"
#include "materials/surface.slang"
#include "materials/blend_triangles.slang"

[[vk::binding(0, 0)]] RWStructuredBuffer<ProjectedTriangle> triangles;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> counts;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> entries;
[[vk::binding(6, 0)]] StructuredBuffer<uint4> draws;

struct BlendBinsParams {
    [[vk::offset(28)]] uint surfaces;
    [[vk::offset(32)]] uint capacity;
};
[[vk::push_constant]] BlendBinsParams p;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 localID : SV_GroupThreadID) {
    uint index = (groupID.x + 32768u * groupID.y) * 64u + localID.x;
    uint lo = 0u;
    uint hi = p.surfaces;
    while (lo < hi) {
        uint mid = (lo + hi) / 2u;
        if (index < draws[mid].x) hi = mid; else lo = mid + 1u;
    }
    if (lo == p.surfaces) return;
    SurfaceCamera cam = surfaceCameraBuf[0];
    uint item = draws[lo].y;
    uint primitive = index - (lo == 0u ? 0u : draws[lo - 1u].x);
    float4 clip[3];
    float3 pos[3];
    float3 normals[3];
    float2 uv[3];
    uint mask;
    surfaceTriangle(objectItems[item], primitive, clip, pos, normals, uv, mask);
    triangles[index].source = uint4(item, primitive, 0u, 0u);
    bool front = dot(cross(pos[1] - pos[0], pos[2] - pos[0]), cam.eye.xyz - pos[0]) > 0.0;
    if ((draws[lo].z & 1u) == 0u && front == ((draws[lo].z & 2u) != 0u)) return;
    float3 w = float3(clip[0].w, clip[1].w, clip[2].w);
    if (all(w <= float3(0.0))) return;
    uint2 first = uint2(0u);
    uint2 last = (cam.screen - 1u) / 16u;
    if (all(w > float3(0.0))) {
        float2 a = clip[0].xy / w.x;
        float2 b = clip[1].xy / w.y;
        float2 c = clip[2].xy / w.z;
        float2 lower = min(min(a, b), c);
        float2 upper = max(max(a, b), c);
        if (any(lower > float2(1.0)) || any(upper < float2(-1.0))) return;
        first = min(last, uint2(clamp(lower * 0.5 + 0.5, float2(0.0), float2(1.0)) * float2(cam.screen)) / 16u);
        last = min(last, uint2(clamp(upper * 0.5 + 0.5, float2(0.0), float2(1.0)) * float2(cam.screen)) / 16u);
    }
    for (int j = 0; j < 3; ++j) triangles[index].clip[j] = clip[j];
    triangles[index].source.z = 1u;
    for (uint y = first.y; y <= last.y; ++y) {
        for (uint x = first.x; x <= last.x; ++x) {
            uint tile = y * ((cam.screen.x + 15u) / 16u) + x;
            uint slot;
            InterlockedAdd(counts[tile], 1u, slot);
            if (slot < p.capacity) entries[tile * p.capacity + slot] = index;
        }
    }
}
