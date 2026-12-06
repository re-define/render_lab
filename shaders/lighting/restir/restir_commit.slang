#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 1
#define RESTIR_HISTORY 4
#define WRITE_HISTORY
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"
#include "common/motion.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(2, 0)]] StructuredBuffer<Reservoir> reservoirs;
[[vk::binding(3, 0)]] StructuredBuffer<Radiance> radiance;
[[vk::binding(5, 0)]] StructuredBuffer<MotionSample> motion;
[[vk::binding(6, 0)]] Texture2D<float> depthImage;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    if (i == 0u) {
        uint cur = restirHistoryFrame().x;
        storeHistoryFrameX(cur == 0xffffffffu ? 1u : cur + 1u);
    }
    if (restirCfg.viewport.w != 0u) {
        Reservoir r = restirCfg.options.x == 2u ? reservoirs[i] : emptyReservoir();
        Surface s = surfaces[i];
        Previous prev;
        prev.normal = surfaceNormal(s);
        prev.tag = s.id == 0u ? 0u : motion[i].currentTag;
        prev.reservoir = r;
        prev.color = radiance[i].color;
        prev.moments = radiance[i].moments.xyz;
        prev.depth = depthImage.Load(int3(int2(xy), 0));
        storePrevious(i, prev);
    }
}
