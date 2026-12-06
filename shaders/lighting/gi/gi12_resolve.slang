#include "lighting/restir/restir_types.slang"
#include "lighting/gi/gi12_types.slang"
#define RESTIR_CONFIG 0
#include "lighting/restir/restir_controls.slang"

[[vk::binding(1, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(2, 0)]] StructuredBuffer<Probe> probes;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> indirect;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 px = dispatchThreadID.xy;
    if (any(px >= screenSize)) return;
    uint pixel = indexAt(px);
    Surface s = surfaces[pixel];
    float3 sum = float3(0.0);
    float weights = 0.0;
    if (s.id != 0u) {
        int2 size = int2((screenSize + TILE - 1u) / TILE);
        int2 center = int2(px / TILE);
        float radius = max(0.035, s.point.w * float(TILE) * 2.0 / float(screenSize.y));
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int2 tile = center + int2(x, y);
                if (any(tile < int2(0, 0)) || any(tile >= size)) continue;
                Probe p = probes[tile.y * size.x + tile.x];
                if (p.anchor.id == 0u) continue;
                float3 d = p.anchor.point.xyz - s.point.xyz;
                float normal = max(dot(surfaceNormal(s), surfaceNormal(p.anchor)), 0.0);
                float plane = abs(dot(d, surfaceNormal(s)));
                float w = pow(normal, 6.0) * exp(-dot(d, d) / (radius * radius) - 4.0 * plane / radius);
                if (s.id != p.anchor.id) w *= 0.15;
                sum += w * p.light.rgb;
                weights += w;
            }
        }
    }
    indirect[pixel] = float4(sum / max(weights, 0.015), 0.0);
}
