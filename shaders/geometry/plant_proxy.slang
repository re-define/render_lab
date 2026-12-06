#include "geometry/cluster.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Instance> objs;
#ifdef DETAIL
[[vk::binding(1, 0)]] StructuredBuffer<uint> corners;
struct SourceVertex {
    float4 p;
    float4 n;
    uint4 joints;
    float4 weights;
};
[[vk::binding(7, 0)]] StructuredBuffer<SourceVertex> source;
#else
[[vk::binding(1, 0)]] StructuredBuffer<float4> points;
#endif
[[vk::binding(2, 0)]] StructuredBuffer<float4x4> bones;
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
    float2 uv[3];
    float3 world[3];
    for (uint j = 0u; j < 3u; ++j) {
        uint corner = 3u * (i % p.facesPerInstance) + j;
#ifdef DETAIL
        SourceVertex v = source[corners[corner]];
        float4 pos = float4(v.p.xyz, 1.0);
        if ((obj.tex.w & WIND_DEFORM) != 0u) {
            float4 skinned = float4(0.0, 0.0, 0.0, 0.0);
            for (uint k = 0u; k < 4u; ++k) {
                if (v.weights[k] > 0.0) {
                    skinned += v.weights[k] * mul(bones[obj.routing.w + v.joints[k]], pos);
                }
            }
            pos = skinned;
        }
        uv[j] = float2(v.p.w, v.n.w);
#elif defined(SKELETAL_PROXY)
        float4 pos = float4(points[4u * corner].xyz, 1.0);
        uv[j] = points[4u * corner + 1u].xy;
        uint4 joints = asuint(points[4u * corner + 2u]);
        float4 weights = points[4u * corner + 3u];
        float4x4 transform = obj.model;
        if ((obj.tex.w & SKELETAL_POSE) != 0u) {
            uint base = obj.routing.w;
            float total = dot(weights, float4(1.0, 1.0, 1.0, 1.0));
            transform = bones[base + 1u];
            if (total > 0.0) {
                transform = float4x4(0.0);
                for (uint k = 0u; k < 4u; ++k) {
                    if (weights[k] != 0.0) {
                        transform = transform + bones[base + 2u + joints[k]] * (weights[k] / total);
                    }
                }
            }
        }
        world[j] = mul(transform, pos).xyz;
        continue;
#else
        float4 v = points[2u * corner];
        float4 pos = float4(v.xyz, 1.0);
        if ((obj.tex.w & WIND_DEFORM) != 0u) pos = mul(bones[obj.routing.w + asuint(v.w)], pos);
        uv[j] = points[2u * corner + 1u].xy;
#endif
        world[j] = mul(obj.model, pos).xyz;
    }
    float3 normal = normalize(cross(world[1] - world[0], world[2] - world[0]));
    for (uint j = 0u; j < 3u; ++j) {
        vertices[6u * i + 2u * j] = float4(world[j], uv[j].x);
        vertices[6u * i + 2u * j + 1u] = float4(normal, uv[j].y);
    }
    faces[i] = uint4(3u * i, 3u * i + 1u, 3u * i + 2u, obj.mr.w);
}
