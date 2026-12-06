#include "geometry/cluster.slang"
#ifndef DIRECT_IMAGE
#include "common/visibility_image.slang"
#else
[[vk::binding(0, 0)]] [[vk::image_format("rg32ui")]] RWTexture2D<uint2> visibilityOut;
#endif

[[vk::binding(1, 0)]] StructuredBuffer<uint2> winners;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> ranges;
[[vk::binding(3, 0)]] StructuredBuffer<Instance> instances;
#ifdef DIRECT_IMAGE
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> depth;
[[vk::binding(5, 0)]] Texture2D<float> triangleDepth;
#else
[[vk::binding(4, 0)]] RWStructuredBuffer<uint2> ids;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> depth;
[[vk::binding(6, 0)]] Texture2D<float> triangleDepth;
#endif

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    uint width, height;
#ifdef DIRECT_IMAGE
    visibilityOut.GetDimensions(width, height);
#else
    visibilityImage.GetDimensions(width, height);
#endif
    uint2 size = uint2(width, height);
    if (any(xy >= size)) return;
    uint pixel = xy.x + xy.y * size.x;
    uint2 win = winners[pixel];
    uint opaque = asuint(triangleDepth.Load(int3(int2(xy), 0)));
    if (win.x == 0u || win.y < opaque) {
        depth[pixel] = opaque;
#ifndef DIRECT_IMAGE
        ids[pixel] = visibilityAt(xy);
#endif
        return;
    }
    depth[pixel] = win.y;
    uint hit = win.x - 1u;
    uint rangeCount, rangeStride;
    ranges.GetDimensions(rangeCount, rangeStride);
    uint lo = 0u;
    uint hi = rangeCount;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) / 2u;
        if (ranges[mid].y <= hit) lo = mid; else hi = mid;
    }
    uint4 r = ranges[lo];
    uint local = hit - r.y;
    uint2 resolved = uint2(instances[r.x + local / r.z].routing.y + 1u, (r.w << 6u) + local % r.z);
#ifdef DIRECT_IMAGE
    visibilityOut[xy] = resolved;
#else
    ids[pixel] = resolved;
#endif
}
