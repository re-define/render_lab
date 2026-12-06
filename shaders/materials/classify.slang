#include "common/math.slang"
#include "geometry/cluster.slang"
#include "common/visibility_image.slang"

struct Item {
    Instance obj;
    uint4 refs;
    uint4 appearance;
};

[[vk::binding(1, 0)]] StructuredBuffer<Item> objectItems;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint4> bins; // count, base, scatter cursor, reserved
#ifndef SCATTER
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> data;
#else
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> data;
#endif

struct ClassifyParams {
    [[vk::offset(16)]] uint2 size;
    [[vk::offset(24)]] uint background;
};
[[vk::push_constant]] ClassifyParams p;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= p.size)) return;
    uint i = xy.y * p.size.x + xy.x;
    uint2 visibility = visibilityAt(xy);
    uint object = visibility.x;
    if (object == 0u) {
#ifndef SCATTER
        data[i] = float4(pow(unpackUnorm4x8(visibility.y == 1u ? 0xff33283bu : p.background).bgr, float3(2.2)), 1.0);
#endif
        return;
    }
    uint bin = objectItems[object - 1u].obj.routing.x;
#ifdef SCATTER
    uint slot;
    InterlockedAdd(bins[bin].z, 1u, slot);
    data[bins[bin].y + slot] = i;
#else
    InterlockedAdd(bins[bin].x, 1u);
#endif
}
