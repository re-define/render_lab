#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 1
#define RESTIR_HISTORY 2
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"
#include "common/motion.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(3, 0)]] StructuredBuffer<MotionSample> motion;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> oldPixels;
#ifdef REPROJECTION_STATS
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> counts;
#endif

inline uint historyPixel(uint2 xy, Surface surface, MotionSample sampleValue) {
    if (restirHistoryFrame().x == 0u || surface.id == 0u || sampleValue.previousTag == 0u || sampleValue.previousDepth < 0.0) {
        return 0xffffffffu;
    }
    // Reservoir and SVGF histories are stored at the jittered visibility samples.
    float2 old = float2(xy) + sampleValue.offset + restirCfg.reprojection.xy;
    if (any(old < float2(-0.5)) || any(old >= float2(screenSize) - 0.5)) return 0xffffffffu;
    int2 base = int2(floor(old));
    float bestStrict = 2.5;
    uint strictResult = 0xffffffffu;
    float bestCurved = 2.5;
    uint curvedResult = 0xffffffffu;
    bool leaf = surface.sky < 0.0;
    float3 curN = surfaceNormal(surface);
    float minNormalDot = leaf ? 0.50 : 0.93;
    float depthTol = max(2e-6, (leaf ? 0.08 : 0.03) * sampleValue.previousDepth);
    for (int y = 0; y < 2; ++y) {
        for (int x = 0; x < 2; ++x) {
            int2 p = base + int2(x, y);
            if (!inScreen(p)) continue;
            float2 delta = float2(p) - old;
            float distance2 = dot(delta, delta);
            if (distance2 >= bestStrict && distance2 >= bestCurved) continue;
            uint i = indexAt(uint2(p));
            PreviousHistory prev = loadPrevious(i);
            if (prev.tag != sampleValue.previousTag) continue;
            if (abs(prev.depth - sampleValue.previousDepth) > depthTol) continue;
            float nd = dot(prev.normal, curN);
            if (nd >= minNormalDot) {
                if (distance2 < bestStrict) {
                    bestStrict = distance2;
                    strictResult = i;
                }
            } else if (!leaf && nd >= 0.60 && distance2 < bestCurved) {
                // Curved / fluted hard-surface fallback (same entity + tight depth, excludes 90 deg corners):
                // preserves unbiased Pairwise-MIS temporal reservoir reuse across sub-pixel jittered flutes.
                bestCurved = distance2;
                curvedResult = i;
            }
        }
    }
    return strictResult != 0xffffffffu ? strictResult : curvedResult;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    MotionSample m = motion[i];
    uint old = historyPixel(xy, surfaces[i], m);
    oldPixels[i] = old;
#ifdef REPROJECTION_STATS
    if (surfaces[i].id != 0u) {
        InterlockedAdd(counts[0], 1u);
        if (old != 0xffffffffu) InterlockedAdd(counts[1], 1u);
        if ((m.flags & MOTION_TRACKED) != 0u && length(m.offset) >= 1.0) {
            InterlockedAdd(counts[2], 1u);
            if (old != 0xffffffffu) InterlockedAdd(counts[3], 1u);
        }
    }
#endif
}
