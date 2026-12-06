#include "common/math.slang"
#ifdef DISTRICT_HLOD
#include "common/regional_handoff.slang"
#endif

[[vk::binding(0, 0)]] StructuredBuffer<float4> data;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> faces;
#ifdef PARTIAL_COVERAGE
[[vk::binding(2, 0)]] StructuredBuffer<int2> cells;
#endif

struct Params {
    [[vk::offset(16)]] float4x4 vp;
    uint object;
    uint triangles;
    uint vertexOffset;
#ifdef DISTRICT_HLOD
    float eyeX;
    float eyeZ;
    float radius;
#ifdef PARTIAL_COVERAGE
    int2 anchor;
    uint missingCount;
#endif
    float band;
    uint originSeed;
#endif
};
[[vk::push_constant]] Params p;

struct VertOut {
    float4 position : SV_Position;
#ifdef ALPHA_MASK
    float2 uv : TEXCOORD0;
#endif
};

struct PrimOut {
    [[vk::location(0)]] nointerpolation uint2 id : PRIMITIVE_ID_OUT;
#ifdef DISTRICT_HLOD
    [[vk::location(1)]] nointerpolation uint2 transition : TRANSITION_OUT;
    bool cull : SV_CullPrimitive;
#endif
};

#ifdef PARTIAL_COVERAGE
inline bool needsFallback(int2 cell) {
    uint lo = 0u;
    uint hi = p.missingCount;
    while (lo < hi) {
        uint mid = lo + (hi - lo) / 2u;
        int2 v = cells[mid];
        if (v.x < cell.x || (v.x == cell.x && v.y < cell.y)) lo = mid + 1u;
        else hi = mid;
    }
    return lo < p.missingCount && all(cells[lo] == cell);
}
#endif

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(32, 1, 1)]
void main(
    uint3 groupID : SV_GroupID,
    uint3 groupThreadID : SV_GroupThreadID,
    out primitives PrimOut prims[32],
    out vertices VertOut verts[96],
    out indices uint3 tris[32]
) {
    uint group = groupID.x + groupID.y * 32768u;
    uint first = group * 32u;
    uint count = min(p.triangles - min(first, p.triangles), 32u);
    SetMeshOutputCounts(3u * count, count);
    uint lane = groupThreadID.x;
    if (lane >= count) return;
    uint tri = first + lane;
#ifdef DISTRICT_HLOD
    // Each silhouette primitive carries its packed 2D cell offset in vertex uv.y.
    // Cull cells already inside the streamed region radius independently of triangle span.
    uint k0 = 2u * (p.vertexOffset + faces[tri].x);
    int packed = int(data[k0 + 1u].w);
    int2 cell = int2((packed >> 12) - 2048, (packed & 4095) - 2048);
    float2 lo = 32.0 * float2(cell);
    float2 eye = float2(p.eyeX, p.eyeZ);
    float2 delta = max(max(lo - eye, eye - lo - 32.0), float2(0.0, 0.0));
    bool covered = p.radius >= 0.0 && dot(delta, delta) <= p.radius * p.radius;
#ifdef PARTIAL_COVERAGE
    if (covered) covered = !needsFallback(p.anchor + cell);
#endif
    float weight = covered ? (p.band > 0.0 ? nearCellWeight(lo, eye, p.radius, p.band) : 1.0) : 0.0;
    uint threshold = uint(round(weight * 65535.0));
    prims[lane].cull = threshold == 65535u;
    prims[lane].transition = uint2(0xffff0000u | threshold, cellPattern(cell, p.originSeed));
#endif
    uint4 face = faces[tri];
    for (uint j = 0u; j < 3u; ++j) {
        uint k = 2u * (p.vertexOffset + face[j]);
        float3 position = data[k].xyz;
        verts[3u * lane + j].position = mul(p.vp, float4(position, 1.0));
#ifdef ALPHA_MASK
        verts[3u * lane + j].uv = float2(data[k].w, data[k + 1u].w);
#endif
    }
    tris[lane] = uint3(3u * lane, 3u * lane + 1u, 3u * lane + 2u);
    prims[lane].id = uint2(p.object + 1u, tri);
}
