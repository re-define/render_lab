#include "lighting/restir/restir_types.slang"
#include "lighting/gi/gi12_types.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Probe> probes;
[[vk::binding(1, 0)]] RWStructuredBuffer<Probe> last;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint i = dispatchThreadID.x;
    uint lastLen, lastStride;
    last.GetDimensions(lastLen, lastStride);
    if (i < lastLen) last[i] = probes[i];
}
