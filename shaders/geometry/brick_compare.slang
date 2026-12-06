#include "common/visibility_image.slang"

[[vk::binding(1, 0)]] Texture2D<float> hardwareDepth;
[[vk::binding(2, 0)]] StructuredBuffer<uint2> before;
[[vk::binding(3, 0)]] StructuredBuffer<uint2> ids;
[[vk::binding(4, 0)]] StructuredBuffer<float> depth;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> stats;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    uint width, height;
    visibilityImage.GetDimensions(width, height);
    uint2 size = uint2(width, height);
    if (any(xy >= size)) return;
    uint i = xy.x + xy.y * size.x;
    uint2 hw = visibilityAt(xy);
    uint2 sw = ids[i];
    bool a = any(hw != before[i]);
    bool b = any(sw != before[i]);
    if (a) InterlockedAdd(stats[6], 1u);
    if (b) InterlockedAdd(stats[7], 1u);
    if (a != b) InterlockedAdd(stats[8], 1u);
    float hwDepth = hardwareDepth.Load(int3(int2(xy), 0));
    if (any(hw != sw)) {
        InterlockedAdd(stats[9], 1u);
        uint aBits = asuint(hwDepth);
        uint bBits = asuint(depth[i]);
        if (max(aBits, bBits) - min(aBits, bBits) <= 1u) InterlockedAdd(stats[12], 1u);
    }
    float diff = abs(hwDepth - depth[i]);
    if (diff > 0.00001) InterlockedAdd(stats[10], 1u);
    if (diff > 0.0) InterlockedMax(stats[11], asuint(diff));
}
