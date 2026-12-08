#define IBL_TABLES 2
#define IBL_CONFIG 3
#include "lighting/ibl/ibl.slang"
#include "common/visibility_image.slang"

[[vk::binding(1, 0)]] RWStructuredBuffer<float4> pixels;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    IblControlsData cfg = iblControlsBuf[0];
    uint2 p = dispatchThreadID.xy;
    uint2 size = cfg.dimensions.xy;
    if (any(p >= size)) return;
    uint index = p.y * size.x + p.x;
    if (visibilityAt(p).x != 0u) return;
    float2 ndc = (float2(p) + 0.5) * 2.0 / float2(size) - 1.0;
    float4 world = mul(cfg.inverseVP, float4(ndc, 0.01, 1.0));
    float3 direction = normalize(world.xyz / world.w - cfg.cameraEye.xyz);
    float3 hdr = iblPrefilter(direction, 0.0);
    pixels[index] = float4(hdr * cfg.controls.x, 1.0);
}
