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
[[vk::binding(5, 0)]] StructuredBuffer<uint4> aliasTable;
[[vk::binding(6, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;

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

        // Pass 1 (NVIDIA RTXDI Initial Candidate Generation):
        // Draw M_init candidates from the O(1) Vose Power Alias Table, generating exact (u, v)
        // coordinates on each light and streaming into the reservoir using full PBR target PDF p_hat.
        // In ReSTIR mode, Pass 2 immediately traces an initial visibility ray to discard occluded
        // candidates at M = 1 before temporal & spatial reuse.
        for (uint c = 0u; c < candidates; ++c) {
            uint lightIdx;
            float sourcePdf;
            float u1 = rtxdiRand(seed);
            float u2 = rtxdiRand(seed);
            if (!rtxdiSampleAliasTable(aliasTable, lightCount, u1, u2, lightIdx, sourcePdf)) {
                continue;
            }
            if (restirIsSplitLight(lightIdx)) {
                continue;
            }
            float2 sampleUv = rtxdiRand2(seed);
            RtxdiLightEval eval = rtxdiEvaluateSample(surface, mat, lightIdx, sampleUv, camEye, 0.012);
            float risWeight = (eval.valid && sourcePdf > 0.0) ? (eval.targetPdf / sourcePdf) : 0.0;
            rtxdiStreamSample(current, lightIdx, sampleUv, eval.targetPdf, risWeight, 1.0, seed);
        }
        // Finalize initial RIS: W = weightSum / (M * targetPdf), then normalize confidence to M = 1
        // so temporal M_max = 20 represents 20 frames of independent initial trials.
        rtxdiFinalizeReservoir(current, 1.0, max(current.M, 1.0));
        current.M = 1.0;
        current.flags = RTXDI_RESERVOIR_FROM_CANONICAL;
    }
    reservoirs[i] = current;
}
