#include "geometry/cluster.slang"
#include "common/weighted_geometry.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Instance> objs;
#ifdef DETAIL
[[vk::binding(1, 0)]] StructuredBuffer<uint> corners;
[[vk::binding(7, 0)]] StructuredBuffer<WeightedVertex> source;
#else
[[vk::binding(1, 0)]] StructuredBuffer<float4> points;
#endif
[[vk::binding(2, 0)]] StructuredBuffer<BonePose> bones;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> vertices;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint4> faces;
[[vk::binding(5, 0)]] StructuredBuffer<uint4> slots;
#ifdef INDEXED
[[vk::binding(6, 0)]] StructuredBuffer<uint> instanceOrder;
#ifdef DETAIL
#define PARAM_OFFSET 32
#else
#define PARAM_OFFSET 28
#endif
#else
#define PARAM_OFFSET 24
#endif

struct Params {
    [[vk::offset(PARAM_OFFSET)]] uint first;
    uint count;
    uint facesPerInstance;
#ifdef INDEXED
    uint start;
#endif
};
[[vk::push_constant]] Params p;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID) {
    uint i = dispatchThreadID.x + groupID.y * 32768u * 64u;
    if (i >= p.count * p.facesPerInstance) return;
    uint local = i / p.facesPerInstance;
#ifdef INDEXED
    local = instanceOrder[p.start + local];
#endif
    uint slot = p.first + local;
    Instance obj = objs[slot];
    if ((obj.tex.w & LIGHT_EMITTER) != 0u) {
        // Emitter fixture shells do not cast shadows onto their own lights.
        for (uint j = 0u; j < 3u; ++j) {
            vertices[6u * i + 2u * j] = float4(0.0, 0.0, 0.0, 0.0);
            vertices[6u * i + 2u * j + 1u] = float4(0.0, 1.0, 0.0, 0.0);
        }
        faces[i] = uint4(3u * i, 3u * i, 3u * i, obj.mr.w);
        return;
    }
    bool deform = (obj.tex.w & SKELETAL_POSE) != 0u;
    float2 uv[3];
    float3 world[3];
    for (uint j = 0u; j < 3u; ++j) {
        uint corner = 3u * (i % p.facesPerInstance) + j;
#ifdef DETAIL
        WeightedVertex v = source[corners[corner]];
        float3 localP = v.p.xyz;
        if (deform) {
            localP = mulBonePoint(blendBonePoseBuf(v, bones, obj.routing.w), localP);
        }
        uv[j] = float2(v.p.w, v.n.w);
#elif defined(SKELETAL_PROXY)
        WeightedVertex v;
        v.p = float4(points[4u * corner].xyz, points[4u * corner + 1u].x);
        v.n = float4(0.0, 0.0, 0.0, points[4u * corner + 1u].y);
        v.joints = asuint(points[4u * corner + 2u]);
        v.weights = points[4u * corner + 3u];
        float3 localP = v.p.xyz;
        if (deform) {
            localP = mulBonePoint(blendBonePoseBuf(v, bones, obj.routing.w), localP);
        }
        uv[j] = float2(v.p.w, v.n.w);
#else
        float4 v = points[2u * corner];
        float3 localP = v.xyz;
        if (deform) localP = mulBonePoint(bones[obj.routing.w + asuint(v.w)], localP);
        uv[j] = points[2u * corner + 1u].xy;
#endif
        world[j] = mul(obj.model, float4(localP, 1.0)).xyz;
    }
    float3 normal = normalize(cross(world[1] - world[0], world[2] - world[0]));
    for (uint j = 0u; j < 3u; ++j) {
        vertices[6u * i + 2u * j] = float4(world[j], uv[j].x);
        vertices[6u * i + 2u * j + 1u] = float4(normal, uv[j].y);
    }
    faces[i] = uint4(3u * i, 3u * i + 1u, 3u * i + 2u, obj.mr.w);
}
