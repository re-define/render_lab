#define VSM_FRAME 0
#include "lighting/shadows/vsm_frame.slang"

[[vk::binding(1, 0)]] StructuredBuffer<uint2> dirty;
[[vk::binding(2, 0)]] StructuredBuffer<uint> stats;
[[vk::binding(3, 0)]] StructuredBuffer<uint4> surfaces;
[[vk::binding(4, 0)]] StructuredBuffer<float4> surfaceBounds;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint2> jobs;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> jobCountBuf;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> indirectArgs;

groupshared float4 sPageRect[128];

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    ShadowFrameData light = shadowFrameBuf[0];
    uint work = min(stats[23], 128u);
    uint n = light.limits.x;

    for (uint d = lane; d < work; d += 64u) {
        uint id = dirty[d].x;
        uint l = id / (n * n);
        int2 origin = light.levels[l].xy + int2(int(id % n), int((id / n) % n));
        float w = pageWidth(l);
        sPageRect[d] = float4(float2(origin) * w, float2(origin + int2(1, 1)) * w);
    }
    GroupMemoryBarrierWithGroupSync();

    uint s = dispatchThreadID.x;
    uint surfaceCount = surfaces[0].x;
    uint maxJobs = surfaces[0].y;
    if (s >= surfaceCount || work == 0u) return;

    float4 b = surfaceBounds[s];
    uint triCount = surfaces[1u + s].y;
    uint chunks = (triCount + 63u) / 64u;
    if (b.x > b.z || chunks == 0u) return;

    for (uint d = 0u; d < work; ++d) {
        float4 r = sPageRect[d];
        if (b.z >= r.x - 1e-3 && b.x <= r.z + 1e-3 && b.w >= r.y - 1e-3 && b.y <= r.w + 1e-3) {
            uint base;
            InterlockedAdd(jobCountBuf[0], chunks, base);
            if (base < maxJobs) {
                uint end = min(base + chunks, maxJobs);
                uint header = (d & 0xffu) | (s << 8u);
                for (uint c = 0u; base + c < end; ++c) {
                    jobs[base + c] = uint2(header, c * 64u);
                }
                InterlockedMax(indirectArgs[1], (end + 63u) / 64u);
            }
        }
    }
}
