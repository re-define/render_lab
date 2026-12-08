#include "lighting/accel/lighting_scene.slang"
#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 2
#define RESTIR_HISTORY 3
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"
#define SCENE_LIGHT_BINDING 1
#include "common/scene_lights.slang"
#include "lighting/restir/restir_rtxdi.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(4, 0)]] RWStructuredBuffer<DiReservoir> reservoirs;
[[vk::binding(5, 0)]] StructuredBuffer<uint> oldPixels;
[[vk::binding(6, 0)]] StructuredBuffer<uint4> aliasTable;
[[vk::binding(7, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    uint seed = rtxdiHash(i ^ rtxdiHash(restirHistoryFrame().x + 38617u));
    Surface surface = surfaces[i];
    DiReservoir current = rtxdiEmptyReservoir();

    uint lightCount = restirCfg.options.y;
    uint candidates = restirCfg.options.z;
    if (surface.id != 0u && lightCount != 0u && candidates != 0u) {
        SurfaceMaterial mat = surfaceMaterials[i];
        float3 camEye = restirCfg.cameraEye.xyz;

        // Pass 1 (NVIDIA RTXDI Initial Candidate Generation):
        // Draw M_init candidates from the O(1) Vose Power Alias Table, generating exact (u, v)
        // coordinates on each light and streaming into the reservoir using full PBR target PDF p_hat.
        for (uint c = 0u; c < candidates; ++c) {
            uint lightIdx;
            float sourcePdf;
            float u1 = rtxdiRand(seed);
            float u2 = rtxdiRand(seed);
            if (!rtxdiSampleAliasTable(aliasTable, lightCount, u1, u2, lightIdx, sourcePdf)) {
                continue;
            }
            float2 sampleUv = rtxdiRand2(seed);
            RtxdiLightEval eval = rtxdiEvaluateSample(surface, mat, lightIdx, sampleUv, camEye, 0.012);
            float risWeight = (eval.valid && sourcePdf > 0.0) ? (eval.targetPdf / sourcePdf) : 0.0;
            rtxdiStreamSample(current, lightIdx, sampleUv, eval.targetPdf, risWeight, 1.0, seed);
        }
        // Finalize initial RIS: W = weightSum / (M * targetPdf).
        rtxdiFinalizeReservoir(current, 1.0, max(current.M, 1.0));
        // Normalize initial confidence to M = 1 (matching NVIDIA RTXDI convention so temporal M_max = 20
        // represents 20 frames of temporal history rather than 20 / candidates!).
        current.M = 1.0;

        // Pass 2 (NVIDIA RTXDI Temporal Resampling with Exact Balance-Heuristic MIS):
        if (restirCfg.options.x == 2u && restirCfg.viewport.w != 0u) {
            uint oldIndex = oldPixels[i];
            if (oldIndex != 0xffffffffu) {
                PreviousHistory hist = loadPrevious(oldIndex);
                DiReservoir prev = hist.reservoir;
                if (prev.M > 0.0) {
                    float targetPrevAtCurr = 0.0;
                    if (rtxdiIsValid(prev)) {
                        uint prevLight = rtxdiLightIndex(prev);
                        if (prevLight < lightCount) {
                            RtxdiLightEval prevEval = rtxdiEvaluateSample(
                                surface, mat, prevLight, rtxdiSampleUv(prev), camEye, 0.012
                            );
                            targetPrevAtCurr = prevEval.targetPdf;
                        } else {
                            prev.weightSum = 0.0;
                            prev.lightData = 0u;
                        }
                    }
                    // For temporal reuse on a reprojected surface, the prior surface shares geometry/material
                    // closely enough that p_prev(y_c) ≈ p_curr(y_c); evaluate current sample with prior normal
                    // when it tilted noticeably to keep Balance MIS accurate on curved moving surfaces.
                    float targetCurrAtPrev = current.targetPdf;
                    if (rtxdiIsValid(current) && dot(hist.normal, surfaceNormal(surface)) < 0.995) {
                        Surface prevSurf = surface;
                        prevSurf.normalOct = encodeSurfaceNormal(hist.normal);
                        RtxdiLightEval currAtPrev = rtxdiEvaluateSample(
                            prevSurf, mat, rtxdiLightIndex(current), rtxdiSampleUv(current), camEye, 0.012
                        );
                        targetCurrAtPrev = currAtPrev.targetPdf;
                    }
                    current = rtxdiCombineTemporal(
                        current,
                        prev,
                        targetPrevAtCurr,
                        targetCurrAtPrev,
                        20.0,
                        seed
                    );
                }
            }
        }
    }
    reservoirs[i] = current;
}
