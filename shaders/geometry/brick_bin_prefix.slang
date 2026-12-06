#include "geometry/brick_bins.slang"

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> bins;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint4> dispatchArgs;

groupshared uint blockOffsets[16];

[shader("compute")]
[numthreads(16, 1, 1)]
void main(uint3 groupThreadID : SV_GroupThreadID) {
    uint lane = groupThreadID.x;
    uint first = lane * 16u;
    uint sum = 0u;
    for (uint i = first; i < first + 16u; ++i) {
        uint count = bins[i];
        bins[i] = sum;
        sum += count;
    }
    blockOffsets[lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        uint total = 0u;
        for (uint i = 0u; i < 16u; ++i) {
            uint count = blockOffsets[i];
            blockOffsets[i] = total;
            total += count;
        }
        uint groups = total / 64u + (total % 64u != 0u ? 1u : 0u);
        dispatchArgs[0] = uint4(min(groups, 32768u), (groups + 32767u) / 32768u, 1u, 0u);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i = first; i < first + 16u; ++i) {
        bins[i] += blockOffsets[lane];
    }
}
