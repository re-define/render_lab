#include "geometry/cluster.slang"

[[vk::binding(0, 0)]] RWStructuredBuffer<float> z;
[[vk::binding(1, 0)]] StructuredBuffer<View> cameraBuf;
#ifdef SOURCE_DEPTH
[[vk::binding(2, 0)]] Texture2D<float> sceneDepth;
#define START 12
#elif defined(SOURCE_WINNERS)
[[vk::binding(2, 0)]] StructuredBuffer<uint2> winners;
#define START 12
#else
#define START 8
#endif

struct Params {
    [[vk::offset(START)]] uint width;
    uint height;
    uint src;
    uint dst;
};
[[vk::push_constant]] Params p;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 srcSize = uint2(p.width, p.height);
    uint2 dstSize = (srcSize + 1u) / 2u;
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= dstSize)) return;
    float farthest = 1.0;
    for (uint y = 0u; y < 2u; ++y) {
        for (uint x = 0u; x < 2u; ++x) {
            uint2 src = min(xy * 2u + uint2(x, y), srcSize - 1u);
            uint index = p.src + src.y * p.width + src.x;
#ifdef SOURCE_DEPTH
            float depth = sceneDepth.Load(int3(int2(src), 0)).x;
            z[index] = depth;
#elif defined(SOURCE_WINNERS)
            float depth = asfloat(winners[index].y);
            z[index] = depth;
#else
            float depth = z[index];
#endif
            farthest = min(farthest, depth);
        }
    }
    z[p.dst + xy.y * dstSize.x + xy.x] = farthest;
    if (all(dstSize == uint2(1u, 1u))) {
        View view = cameraBuf[0];
        for (uint i = 0u; i < 16u; ++i) {
            z[view.screen.z + i] = view.vp[i % 4u][i / 4u];
        }
        z[view.screen.z + 16u] = 1.0;
    }
}
