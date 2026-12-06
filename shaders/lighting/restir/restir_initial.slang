#include "lighting/accel/lighting_scene.slang"
#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 2
#define RESTIR_HISTORY 3
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"
#include "lighting/restir/restir_lights.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(4, 0)]] RWStructuredBuffer<Reservoir> reservoirs;
[[vk::binding(5, 0)]] StructuredBuffer<uint> oldPixels;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    uint seed = hash(i + hash(restirHistoryFrame().x + 38617u));
    Surface surface = surfaces[i];
    Reservoir r = emptyReservoir();
    if (surface.id != 0u && restirCfg.options.y != 0u) {
        for (uint sampleIndex = 0u; sampleIndex < restirCfg.options.z; ++sampleIndex) {
            uint light = sampleLight(seed);
            float target = luma(incident(surface, light));
            offer(r, light, target * float(restirCfg.options.y), 1u, target, seed);
        }
        if (restirCfg.options.x == 2u && restirCfg.viewport.w != 0u) {
            uint oldIndex = oldPixels[i];
            if (oldIndex != 0xffffffffu) {
                reuse(r, loadPrevious(oldIndex).reservoir, surface, restirCfg.options.z * 12u, seed);
            }
        }
    }
    reservoirs[i] = r;
}
