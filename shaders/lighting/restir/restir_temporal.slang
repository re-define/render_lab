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
[[vk::binding(4, 0)]] StructuredBuffer<DiReservoir> initialVerified;
[[vk::binding(5, 0)]] StructuredBuffer<uint> oldPixels;
[[vk::binding(6, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;
[[vk::binding(7, 0)]] RWStructuredBuffer<DiReservoir> temporalOut;

groupshared float gsWeights[64];
groupshared uint gsCounts[64];

[shader("compute")]
[numthreads(8, 8, 1)]
void main(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex
) {
    uint2 xy = dispatchThreadID.xy;
    bool inBounds = all(xy < screenSize);
    DiReservoir current = rtxdiEmptyReservoir();

    if (inBounds) {
        uint i = indexAt(xy);
        uint seed = rtxdiHash(i ^ rtxdiHash(restirHistoryFrame().x + 54721u));
        Surface surface = surfaces[i];
        current = initialVerified[i];
        uint lightCount = restirCfg.options.y;

        // Pass 3 (NVIDIA RTXDI Temporal Resampling):
        // Combines this frame's visibility-verified initial reservoir (M = 1) with the
        // previous frame's pre-spatial temporal reservoir (M <= 20) using exact Balance MIS.
        if (surface.id != 0u && lightCount != 0u && restirCfg.options.x == 2u && restirCfg.viewport.w != 0u) {
            uint oldIndex = oldPixels[i];
            if (oldIndex != 0xffffffffu) {
                PreviousHistory hist = loadPrevious(oldIndex);
                DiReservoir prev = hist.reservoir;
                if (prev.M > 0.0) {
                    SurfaceMaterial mat = surfaceMaterials[i];
                    float3 camEye = restirCfg.cameraEye.xyz;

                    // Official NVIDIA RTXDI `RAB_AreMaterialsSimilar` guard:
                    // Reject temporal reservoir reuse across mismatched roughness/metallic bands
                    // (e.g. matte marble shaft <-> gilded bronze ring sharing one pillar entity tag).
                    bool matSimilar = true;
                    if (prev.reserved1 != 0u) {
                        float2 prevRM = unpackHalf2x16(prev.reserved0);
                        float curRough = clamp(unpackHalf2x16(mat.albedoBRoughness).y, 0.04, 1.0);
                        float curMetal = saturate(unpackHalf2x16(mat.metalTrans).x);
                        matSimilar = abs(curRough - prevRM.x) <= 0.25 && abs(curMetal - prevRM.y) <= 0.35;
                    }

                    if (matSimilar) {
                        float targetPrevAtCurr = 0.0;
                        if (rtxdiIsValid(prev)) {
                            uint prevLight = rtxdiLightIndex(prev);
                            if (prevLight < lightCount && !restirIsSplitLight(prevLight)) {
                                RtxdiLightEval prevEval = rtxdiEvaluateSample(
                                    surface, mat, prevLight, rtxdiSampleUv(prev), camEye, 0.012
                                );
                                targetPrevAtCurr = prevEval.targetPdf;
                            } else {
                                prev.weightSum = 0.0;
                                prev.targetPdf = 0.0;
                                prev.lightData = 0u;
                            }
                        }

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
    }

    // NVIDIA RTXDI Workgroup Boiling Filter (leave-one-out tile mean):
    // Suppresses extreme reservoir weight spikes (> 12x the remaining 8x8 tile mean) on both
    // initial (M = 1) and converged reservoirs before they clone into spatial reuse or history.
    float myWeight = (inBounds && rtxdiIsValid(current)) ? (current.weightSum * current.targetPdf) : 0.0;
    gsWeights[groupIndex] = myWeight;
    gsCounts[groupIndex] = myWeight > 0.0 ? 1u : 0u;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (groupIndex < stride) {
            gsWeights[groupIndex] += gsWeights[groupIndex + stride];
            gsCounts[groupIndex] += gsCounts[groupIndex + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (inBounds) {
        uint idx = indexAt(xy);
        uint validCount = gsCounts[0];
        if (validCount >= 4u && myWeight > 0.0) {
            float otherAvg = (gsWeights[0] - myWeight) / float(validCount - 1u);
            if (otherAvg > 1e-4 && myWeight > otherAvg * 12.0) {
                current = rtxdiEmptyReservoir();
            }
        }
        if (surfaces[idx].id != 0u) {
            SurfaceMaterial matOut = surfaceMaterials[idx];
            float outRough = clamp(unpackHalf2x16(matOut.albedoBRoughness).y, 0.04, 1.0);
            float outMetal = saturate(unpackHalf2x16(matOut.metalTrans).x);
            current.reserved0 = packHalf2x16(float2(outRough, outMetal));
            current.reserved1 = 1u;
        }
        temporalOut[idx] = current;
    }
}
