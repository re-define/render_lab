#include "lighting/restir/restir_types.slang"
#include "lighting/gi/gi12_types.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(1, 0)]] StructuredBuffer<Path> paths;
[[vk::binding(2, 0)]] RWStructuredBuffer<Probe> probes;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint probe = dispatchThreadID.x;
    uint probesLen, probesStride;
    probes.GetDimensions(probesLen, probesStride);
    if (probe >= probesLen) return;
    uint first = probe * RAYS;
    uint anchor = paths[first].address.z;
    Probe sampleProbe;
    sampleProbe.anchor.point = float4(0.0);
    sampleProbe.anchor.normalOct = float2(0.0);
    sampleProbe.anchor.sky = 0.0;
    sampleProbe.anchor.id = 0u;
    sampleProbe.light = float4(0.0);
    if (anchor != INVALID) {
        sampleProbe.anchor = surfaces[anchor];
        float3 radiance = float3(0.0);
        for (uint j = 0u; j < RAYS; ++j) radiance += paths[first + j].first.rgb;
        sampleProbe.light = float4(radiance / float(RAYS), 1.0);
    }
    probes[probe] = sampleProbe;
}
