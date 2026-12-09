#include "lighting/accel/lighting_scene.slang"
#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 2
#define RESTIR_HISTORY 3
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"
#define SCENE_LIGHT_BINDING 1
#include "common/scene_lights.slang"
#include "lighting/restir/restir_rtxdi.slang"
#include "lighting/restir/restir_light_grid_common.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(4, 0)]] RWStructuredBuffer<DiReservoir> reservoirs;
[[vk::binding(5, 0)]] StructuredBuffer<uint4> aliasTable;
[[vk::binding(6, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;
[[vk::binding(7, 0)]] StructuredBuffer<uint> gridCounts;
[[vk::binding(8, 0)]] StructuredBuffer<uint> gridLists;
[[vk::binding(9, 0)]] StructuredBuffer<uint4> unboundedAliasTable;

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
    if (surface.id != 0u && lightCount != 0u && candidates != 0u && aliasTable[0].y == 0u) {
        SurfaceMaterial mat = surfaceMaterials[i];
        float3 camEye = restirCfg.cameraEye.xyz;

        // Pass 1 (NVIDIA RTXDI Initial Candidate Generation with 3D Local Light Grid):
        // When the shading point lies inside a non-overflowing 3D grid cell, sample from the exact
        // disjoint mixture of distance-weighted local bounded lights and the global unbounded Alias
        // Table. Out-of-grid or overflowing cells (> 16 lights) fall back seamlessly to the full
        // Global Power Alias Table, preserving 100% unbiasedness across arbitrary light counts.
        bool useLocalGrid = false;
        uint localCount = 0u;
        uint localIndices[LIGHT_GRID_MAX_PER_CELL];
        float localCdf[LIGHT_GRID_MAX_PER_CELL];
        float localWeightSum = 0.0;

        if (restirHasLocalGrid()) {
            uint cellIdx;
            if (lightGridLocateCell(surface.point.xyz, cellIdx)) {
                uint rawCount = gridCounts[cellIdx];
                if (rawCount <= LIGHT_GRID_MAX_PER_CELL) {
                    useLocalGrid = true;
                    uint base = cellIdx * LIGHT_GRID_MAX_PER_CELL;
                    uint aliasCount = aliasTable[0].x;
                    for (uint k = 0u; k < rawCount; ++k) {
                        uint lIdx = gridLists[base + k];
                        if (lIdx >= lightCount || restirIsSplitLight(lIdx)) continue;
                        float gPdf = (aliasCount > 0u && lIdx < aliasCount)
                            ? asfloat(aliasTable[1u + lIdx].z)
                            : (1.0 / float(lightCount));
                        float w = lightGridPointWeight(surface.point.xyz, sceneLightAt(lIdx), gPdf);
                        if (w > 0.0) {
                            localIndices[localCount] = lIdx;
                            localWeightSum += w;
                            localCdf[localCount] = localWeightSum;
                            localCount++;
                        }
                    }
                }
            }
        }

        bool hasCell = localCount > 0u && localWeightSum > 0.0;
        bool hasUnb = restirHasUnboundedLights()
            && unboundedAliasTable[0].y == 0u
            && unboundedAliasTable[0].x > 0u;

        if (!useLocalGrid || hasCell || hasUnb) {
            // Exact zero-variance fast path: when a cell contains a single zero-radius Point/Spot
            // light and no unbounded pool exists, `candidates` identical draws with sourcePdf=1
            // always yield W = 1.0; evaluate once to avoid redundant BRDF work.
            bool singleDeltaCell = false;
            if (useLocalGrid && hasCell && !hasUnb && localCount == 1u) {
                SceneLight l0 = sceneLightAt(localIndices[0]);
                uint k0 = sceneLightKind(l0);
                if ((k0 == LIGHT_KIND_POINT || k0 == LIGHT_KIND_SPOT) && l0.radiance.w <= 0.0) {
                    singleDeltaCell = true;
                    RtxdiLightEval eval = rtxdiEvaluateSample(surface, mat, localIndices[0], float2(0.5, 0.5), camEye, 0.012);
                    if (eval.valid) {
                        current.lightData = RTXDI_LIGHT_VALID_BIT | (localIndices[0] & RTXDI_LIGHT_INDEX_MASK);
                        current.uvData = packUnorm2x16(float2(0.5, 0.5));
                        current.weightSum = 1.0;
                        current.targetPdf = eval.targetPdf;
                        current.M = 1.0;
                        current.flags = RTXDI_RESERVOIR_FROM_CANONICAL;
                    }
                }
            }
            if (!singleDeltaCell) {
                float pCell = (hasCell && hasUnb) ? 0.75 : (hasCell ? 1.0 : 0.0);
                for (uint c = 0u; c < candidates; ++c) {
                    uint lightIdx = 0u;
                    float sourcePdf = 0.0;
                    if (useLocalGrid) {
                        float uMix = rtxdiRand(seed);
                        if (uMix < pCell) {
                            float target = rtxdiRand(seed) * localWeightSum;
                            uint pickedSlot = localCount - 1u;
                            for (uint k = 0u; k < localCount; ++k) {
                                if (target <= localCdf[k]) {
                                    pickedSlot = k;
                                    break;
                                }
                            }
                            float prevCdf = pickedSlot > 0u ? localCdf[pickedSlot - 1u] : 0.0;
                            float wSlot = max(localCdf[pickedSlot] - prevCdf, 0.0);
                            lightIdx = localIndices[pickedSlot];
                            sourcePdf = pCell * (wSlot / localWeightSum);
                        } else {
                            float u1 = rtxdiRand(seed);
                            float u2 = rtxdiRand(seed);
                            float unbPdf = 0.0;
                            if (!rtxdiSampleAliasTable(unboundedAliasTable, lightCount, u1, u2, lightIdx, unbPdf)) {
                                continue;
                            }
                            sourcePdf = (1.0 - pCell) * unbPdf;
                        }
                    } else {
                        float u1 = rtxdiRand(seed);
                        float u2 = rtxdiRand(seed);
                        if (!rtxdiSampleAliasTable(aliasTable, lightCount, u1, u2, lightIdx, sourcePdf)) {
                            continue;
                        }
                    }
                    if (restirIsSplitLight(lightIdx) || sourcePdf <= 0.0) {
                        continue;
                    }
                    float2 sampleUv = rtxdiRand2(seed);
                    RtxdiLightEval eval = rtxdiEvaluateSample(surface, mat, lightIdx, sampleUv, camEye, 0.012);
                    float risWeight = eval.valid ? (eval.targetPdf / sourcePdf) : 0.0;
                    rtxdiStreamSample(current, lightIdx, sampleUv, eval.targetPdf, risWeight, 1.0, seed);
                }
                // Finalize initial RIS: W = weightSum / (M * targetPdf), then normalize confidence to M = 1
                // so temporal M_max = 20 represents 20 frames of independent initial trials.
                rtxdiFinalizeReservoir(current, 1.0, max(current.M, 1.0));
                current.M = 1.0;
                current.flags = RTXDI_RESERVOIR_FROM_CANONICAL;
            }
        }
    }
    reservoirs[i] = current;
}
