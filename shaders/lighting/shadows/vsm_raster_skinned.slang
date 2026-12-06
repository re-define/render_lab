#include "common/math.slang"
#define VSM_FRAME 0
#include "lighting/shadows/vsm_frame.slang"

[[vk::binding(1, 0)]] StructuredBuffer<uint2> dirty;
[[vk::binding(2, 0)]] StructuredBuffer<uint2> vertPtrs;
[[vk::binding(3, 0)]] StructuredBuffer<uint2> facePtrs;
[[vk::binding(4, 0)]] StructuredBuffer<uint4> surfaces;
[[vk::binding(5, 0)]] StructuredBuffer<uint2> jobs;
[[vk::binding(6, 0)]] StructuredBuffer<uint> jobCountBuf;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> depths;

inline float cross2(float2 a, float2 b) {
    return a.x * b.y - a.y * b.x;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint groupIndex : SV_GroupIndex) {
    uint jobIdx = groupID.y * 64u + groupID.x;
    uint limit = min(jobCountBuf[0], surfaces[0].y);
    if (jobIdx >= limit) return;

    uint2 spec = jobs[jobIdx];
    uint dirtyIdx = spec.x & 0xffu;
    uint surfIdx = spec.x >> 8u;
    uint triIdx = spec.y + groupIndex;
    if (triIdx >= surfaces[1u + surfIdx].y) return;

    ShadowFrameData light = shadowFrameBuf[0];
    uint2 pageJob = dirty[dirtyIdx];
    uint n = light.limits.x;
    uint side = light.limits.y;
    uint l = pageJob.x / (n * n);
    float2 origin = float2(light.levels[l].xy + int2(int(pageJob.x % n), int((pageJob.x / n) % n)));
    float width = pageWidth(l);

    uint4* faces = (uint4*)packU64(facePtrs[surfIdx]);
    float4* verts = (float4*)packU64(vertPtrs[surfIdx]);
    uint3 f = faces[triIdx].xyz;
    float3 p0 = verts[2u * f.x].xyz;
    float3 p1 = verts[2u * f.y].xyz;
    float3 p2 = verts[2u * f.z].xyz;

    float3 a = mul(light.worldToSun, float4(p0, 1.0)).xyz;
    float3 b = mul(light.worldToSun, float4(p1, 1.0)).xyz;
    float3 c = mul(light.worldToSun, float4(p2, 1.0)).xyz;

    float scale = float(side);
    a.xy = (a.xy / width - origin) * scale;
    b.xy = (b.xy / width - origin) * scale;
    c.xy = (c.xy / width - origin) * scale;

    int2 lo = max(int2(0, 0), int2(ceil(min(a.xy, min(b.xy, c.xy)) - 0.5)));
    int2 hi = min(int2(int(side) - 1, int(side) - 1), int2(floor(max(a.xy, max(b.xy, c.xy)) - 0.5)));
    if (any(lo > hi)) return;

    float3 ab = b - a;
    float3 ac = c - a;
    float det = cross2(ab.xy, ac.xy);
    if (abs(det) < 1e-9) return;
    float invDet = 1.0 / det;

    for (int py = lo.y; py <= hi.y; ++py) {
        for (int px = lo.x; px <= hi.x; ++px) {
            float2 d = float2(float(px) + 0.5, float(py) + 0.5) - a.xy;
            float u = cross2(d, ac.xy) * invDet;
            float v = cross2(ab.xy, d) * invDet;
            if (u >= 0.0 && v >= 0.0 && u + v <= 1.0) {
                uint at = (pageJob.y * side + uint(py)) * side + uint(px);
                InterlockedMax(depths[at], orderedDepth(a.z + u * ab.z + v * ac.z));
            }
        }
    }
}
