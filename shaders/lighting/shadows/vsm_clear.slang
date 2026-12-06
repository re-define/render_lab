#define VSM_FRAME 0
#include "lighting/shadows/vsm_frame.slang"

[[vk::binding(1, 0)]] StructuredBuffer<uint2> dirty;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> depths;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint3 p = dispatchThreadID;
    uint side = shadowFrameBuf[0].limits.y;
    depths[(dirty[p.z].y * side + p.y) * side + p.x] = 0u;
}
