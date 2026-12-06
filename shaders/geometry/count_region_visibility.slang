#include "common/visibility_image.slang"

[[vk::binding(1, 0)]] StructuredBuffer<uint> eligible;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> seen;
// Layout: [0] = objects, [1] = pixels
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> totals;

groupshared uint objectCount;
groupshared uint pixelCount;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex) {
    if (groupIndex == 0u) {
        objectCount = 0u;
        pixelCount = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint visW, visH;
    visibilityImage.GetDimensions(visW, visH);
    uint eligibleLen, eligibleStride;
    eligible.GetDimensions(eligibleLen, eligibleStride);
    uint2 pixel = dispatchThreadID.xy;
    if (all(pixel < uint2(visW, visH))) {
        uint object = visibilityAt(pixel).x;
        if (object != 0u) {
            uint surface = object - 1u;
            uint word = surface >> 5u;
            uint bit = 1u << (surface & 31u);
            if (word < eligibleLen && (eligible[word] & bit) != 0u) {
                uint dummy;
                InterlockedAdd(pixelCount, 1u, dummy);
                uint previous;
                InterlockedOr(seen[word], bit, previous);
                if ((previous & bit) == 0u) InterlockedAdd(objectCount, 1u, dummy);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (groupIndex == 0u) {
        uint dummy;
        if (objectCount != 0u) InterlockedAdd(totals[0], objectCount, dummy);
        if (pixelCount != 0u) InterlockedAdd(totals[1], pixelCount, dummy);
    }
}
