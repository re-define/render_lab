#include "common/paged_table.slang"
#define VSM_FRAME 0
#include "lighting/shadows/vsm_frame.slang"

[[vk::binding(1, 0)]] StructuredBuffer<uint2> dirty;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> bins;
[[vk::binding(3, 0)]] StructuredBuffer<uint> casters;
PAGED_TABLE(4, float4, VertexPage, VertexRoot, positionAt, 12)
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> depths;

struct Caster {
    float4x4 toSun;
    uint4 range;
};
[[vk::binding(6, 0)]] StructuredBuffer<Caster> instances;

inline float cross2(float2 a, float2 b) {
    return a.x * b.y - a.y * b.x;
}

inline void rasterTriangle(uint2 job, float3 a, float3 b, float3 c, uint groupIndex) {
    ShadowFrameData light = shadowFrameBuf[0];
    uint n = light.limits.x;
    uint side = light.limits.y;
    uint l = job.x / (n * n);
    float2 origin = float2(light.levels[l].xy + int2(int(job.x % n), int((job.x / n) % n)));
    float width = pageWidth(l);
    a.xy = (a.xy / width - origin) * float(side);
    b.xy = (b.xy / width - origin) * float(side);
    c.xy = (c.xy / width - origin) * float(side);

    int2 lo = max(int2(0, 0), int2(ceil(min(a.xy, min(b.xy, c.xy)) - 0.5)));
    int2 hi = min(int2(int(side) - 1, int(side) - 1), int2(floor(max(a.xy, max(b.xy, c.xy)) - 0.5)));
    if (any(lo > hi)) return;

    float3 ab = b - a;
    float3 ac = c - a;
    float det = cross2(ab.xy, ac.xy);
    if (abs(det) < 1e-9) return;

    int stride = hi.x - lo.x + 1;
    int count = stride * (hi.y - lo.y + 1);
    for (int i = int(groupIndex % 8u); i < count; i += 8) {
        int2 p = lo + int2(i % stride, i / stride);
        float2 d = float2(p) + 0.5 - a.xy;
        float u = cross2(d, ac.xy) / det;
        float v = cross2(ab.xy, d) / det;
        if (u >= 0.0 && v >= 0.0 && u + v <= 1.0) {
            uint at = (job.y * side + uint(p.y)) * side + uint(p.x);
            InterlockedMax(depths[at], orderedDepth(a.z + u * ab.z + v * ac.z));
        }
    }
}

inline void rasterCaster(uint2 job, uint index, uint groupIndex) {
    Caster inst = instances[casters[index]];
    for (uint tri = groupIndex / 8u; tri < inst.range.y; tri += 8u) {
        uint v = inst.range.x + tri * 3u;
        float4 a = positionAt(v);
        float4 b = positionAt(v + 1u);
        float4 c = positionAt(v + 2u);
        rasterTriangle(job, mul(inst.toSun, a).xyz, mul(inst.toSun, b).xyz, mul(inst.toSun, c).xyz, groupIndex);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint groupIndex : SV_GroupIndex) {
    uint2 job = dirty[groupID.y];
    uint4 bin = bins[job.x];
    uint numGroupsX = WorkgroupCount().x;
    for (uint i = groupID.x; i < bin.y; i += numGroupsX) {
        rasterCaster(job, bin.x + i, groupIndex);
    }
}
