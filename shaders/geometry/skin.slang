#include "common/math.slang"

struct Influence {
    uint4 joints;
    float4 weights;
};

struct SkinJob {
    float4x4 model;
    float4x4 root;
    uint4 offset;
};

[[vk::binding(0, 0)]] StructuredBuffer<float4> inputVertices;
[[vk::binding(1, 0)]] StructuredBuffer<Influence> influences;
[[vk::binding(2, 0)]] StructuredBuffer<float4> poseWords;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> outputVertices;
[[vk::binding(4, 0)]] StructuredBuffer<SkinJob> jobs;

struct Params {
    [[vk::offset(20)]] uint count;
};
[[vk::push_constant]] Params p;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    uint i = (groupID.x + 32768u * groupID.y) * 64u + groupThreadID.x;
    if (i >= p.count) return;
    SkinJob job = jobs[groupID.z];
    uint base = job.offset.x;
    uint dst = job.offset.y + i;
    Influence skin = influences[i];
    float4x4 blend = float4x4(0.0);
    float total = 0.0;
    for (int j = 0; j < 4; ++j) {
        if (skin.weights[j] != 0.0) {
            uint at = base + skin.joints[j] * job.offset.z;
            float4x4 joint = job.offset.z == 3u
                ? float4x4(poseWords[at], poseWords[at + 1u], poseWords[at + 2u], float4(0.0, 0.0, 0.0, 1.0))
                : mat4FromCols(poseWords[at], poseWords[at + 1u], poseWords[at + 2u], poseWords[at + 3u]);
            blend = blend + joint * skin.weights[j];
            total += skin.weights[j];
        }
    }
    float4x4 transform = total > 0.0 ? mul(job.root, blend * (1.0 / total)) : job.model;
    float4 position = inputVertices[2u * i];
    float3 posed = mul(transform, float4(position.xyz, 1.0)).xyz;
#ifdef POSITION_ONLY
    outputVertices[dst] = float4(posed, 1.0);
#else
    float4 normal = inputVertices[2u * i + 1u];
    float3 n = mul(transpose(inverse3x3(mat3FromMat4(transform))), normal.xyz);
    float scale = rsqrt(dot(n, n));
    n = (scale > 0.0 && !isinf(scale)) ? n * scale : float3(0.0, 0.0, 0.0);
    outputVertices[2u * dst] = float4(posed, position.w);
    outputVertices[2u * dst + 1u] = float4(n, normal.w);
#endif
}
