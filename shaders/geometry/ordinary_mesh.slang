#include "geometry/ordinary_draw.slang"

[[vk::binding(2, 0)]] StructuredBuffer<uint2> faces;
[[vk::binding(3, 0)]] StructuredBuffer<uint> ends;

struct Params {
    [[vk::offset(16)]] uint surfaces;
};
[[vk::push_constant]] Params p;

struct VertOut {
    float4 position : SV_Position;
};

struct PrimOut {
    [[vk::location(0)]] nointerpolation uint2 id : PRIMITIVE_ID_OUT;
};

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(32, 1, 1)]
void main(
    uint3 groupID : SV_GroupID,
    uint3 groupThreadID : SV_GroupThreadID,
    out vertices VertOut verts[96],
    out indices uint3 tris[32],
    out primitives PrimOut prims[32]
) {
    uint group = groupID.x;
    uint lo = 0u;
    uint hi = p.surfaces;
    while (lo < hi) {
        uint mid = (lo + hi) / 2u;
        if (ends[mid] <= group) lo = mid + 1u;
        else hi = mid;
    }
    uint slot = lo;
    DrawRecord draw = draws[slot];
    uint first = (group - (slot == 0u ? 0u : ends[slot - 1u])) * 32u;
    uint count = min(draw.info.y - first, 32u);
    SetMeshOutputCounts(3u * count, count);
    uint lane = groupThreadID.x;
    if (lane >= count) return;
    uint tri = first + lane;
    uint4* fptr = (uint4*)packU64(faces[slot]);
    float4* vptr = ordinaryVertices(slot);
    uint3 indices = fptr[tri].xyz;
    for (uint j = 0u; j < 3u; ++j) {
        float3 position = vptr[2u * indices[j]].xyz;
        verts[3u * lane + j].position = mul(draw.clipFromVertex, float4(position, 1.0));
    }
    tris[lane] = uint3(3u * lane, 3u * lane + 1u, 3u * lane + 2u);
    prims[lane].id = uint2(draw.info.x + 1u, tri);
}
