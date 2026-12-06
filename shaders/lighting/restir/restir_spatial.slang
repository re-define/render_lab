#include "lighting/accel/lighting_scene.slang"
#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 2
#define RESTIR_HISTORY 3
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"
#include "lighting/restir/restir_lights.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(4, 0)]] StructuredBuffer<Reservoir> initial;
[[vk::binding(5, 0)]] RWStructuredBuffer<Reservoir> spatial;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    uint seed = hash(i + hash(restirHistoryFrame().x + 91033u));
    Surface surface = surfaces[i];
    Reservoir r = initial[i];
    if (surface.id != 0u && restirCfg.options.y != 0u) {
        float angle = TAU * random(seed);
        for (int j = 0; j < 5; ++j) {
            int2 p = int2(xy) + int2(round(12.0 * disk(j, 5, angle)));
            if (!inScreen(p)) continue;
            uint neighbor = indexAt(uint2(p));
            if (!compatible(surface, surfaces[neighbor], 0.08 + 0.03 * surface.point.w)) continue;
            reuse(r, initial[neighbor], surface, restirCfg.options.z * 6u, seed);
        }
    }
    spatial[i] = r;
}
