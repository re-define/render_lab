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
[[vk::binding(4, 0)]] StructuredBuffer<DiReservoir> initial;
[[vk::binding(5, 0)]] RWStructuredBuffer<DiReservoir> spatial;
[[vk::binding(6, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;

inline bool spatiallyCompatible(Surface a, SurfaceMaterial matA, Surface b, SurfaceMaterial matB, float radius) {
    if (a.id == 0u || b.id == 0u) return false;
    bool leafA = a.sky < 0.0;
    bool leafB = b.sky < 0.0;
    if (leafA != leafB) return false;
    float3 delta = a.point.xyz - b.point.xyz;
    if (leafA) {
        float r = radius * 2.0;
        return dot(delta, delta) < r * r;
    }
    float3 na = surfaceNormal(a);
    float3 nb = surfaceNormal(b);
    if (dot(na, nb) < 0.90) return false;
    if (abs(dot(delta, na)) >= 0.04 + 0.004 * a.point.w || dot(delta, delta) >= radius * radius) {
        return false;
    }
    // Official NVIDIA RTXDI `RAB_AreMaterialsSimilar`: prevent sharing GGX specular reservoirs
    // across mismatched roughness lobes or dielectric <-> metallic boundaries.
    float roughA = unpackHalf2x16(matA.albedoBRoughness).y;
    float roughB = unpackHalf2x16(matB.albedoBRoughness).y;
    float metalA = unpackHalf2x16(matA.metalTrans).x;
    float metalB = unpackHalf2x16(matB.metalTrans).x;
    return abs(roughA - roughB) <= 0.25 && abs(metalA - metalB) <= 0.35;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    uint seed = rtxdiHash(i ^ rtxdiHash(restirHistoryFrame().x + 91033u));
    Surface surface = surfaces[i];
    DiReservoir canonical = initial[i];

    uint lightCount = restirCfg.options.y;
    if (surface.id == 0u || lightCount == 0u) {
        canonical.flags |= RTXDI_RESERVOIR_FROM_CANONICAL;
        spatial[i] = canonical;
        return;
    }

    SurfaceMaterial matC = surfaceMaterials[i];
    float3 camEye = restirCfg.cameraEye.xyz;
    float radius = 0.08 + 0.03 * surface.point.w;
    float angle = RTXDI_TAU * rtxdiRand(seed);

    // Gather compatible spatial neighbors first so we know exact M_other
    // for Bitterli (2022) / NVIDIA RTXDI Pairwise MIS (guarantees exact partition of unity).
    // Adaptive RTXDI steady-state tuning: wider 5-neighbor / 16px search on young disoccluded pixels,
    // tighter 3-neighbor / 10px search once temporal history has converged (M >= 4).
    static const int MAX_NEIGHBORS = 5;
    bool young = canonical.M < 4.0;
    int numNeighbors = young ? 5 : 3;
    float searchPixels = young ? 16.0 : 10.0;
    uint neighborIdx[MAX_NEIGHBORS];
    DiReservoir neighborRes[MAX_NEIGHBORS];
    int validCount = 0;
    float totalNeighborsM = 0.0;

    for (int j = 0; j < numNeighbors; ++j) {
        int2 p = int2(xy) + int2(round(searchPixels * disk(j, numNeighbors, angle)));
        if (!inScreen(p) || all(p == int2(xy))) continue;
        uint nIdx = indexAt(uint2(p));
        Surface nSurf = surfaces[nIdx];
        SurfaceMaterial nMat = surfaceMaterials[nIdx];
        if (!spatiallyCompatible(surface, matC, nSurf, nMat, radius)) continue;
        DiReservoir nRes = rtxdiClampM(initial[nIdx], 20.0);
        if (nRes.M <= 0.0) continue;
        neighborIdx[validCount] = nIdx;
        neighborRes[validCount] = nRes;
        totalNeighborsM += nRes.M;
        validCount += 1;
    }

    if (validCount == 0 || totalNeighborsM <= 0.0) {
        canonical.flags |= RTXDI_RESERVOIR_FROM_CANONICAL;
        spatial[i] = canonical;
        return;
    }

    bool canonValid = rtxdiIsValid(canonical);
    uint canonLight = rtxdiLightIndex(canonical);
    float2 canonUv = rtxdiSampleUv(canonical);

    RtxdiPairwiseState st = rtxdiPairwiseInit(canonical, totalNeighborsM);
    for (int k = 0; k < validCount; ++k) {
        uint nIdx = neighborIdx[k];
        Surface nSurf = surfaces[nIdx];
        SurfaceMaterial nMat = surfaceMaterials[nIdx];
        DiReservoir nRes = neighborRes[k];

        float neighborAtCanon = 0.0;
        if (rtxdiIsValid(nRes)) {
            uint nLight = rtxdiLightIndex(nRes);
            if (nLight < lightCount && !restirIsSplitLight(nLight)) {
                RtxdiLightEval evalN = rtxdiEvaluateSample(
                    surface, matC, nLight, rtxdiSampleUv(nRes), camEye, 0.012
                );
                neighborAtCanon = evalN.targetPdf;
            }
        }

        float canonAtNeighbor = 0.0;
        if (canonValid && canonLight < lightCount && !restirIsSplitLight(canonLight)) {
            RtxdiLightEval evalC = rtxdiEvaluateSample(
                nSurf, nMat, canonLight, canonUv, camEye, 0.012
            );
            canonAtNeighbor = evalC.targetPdf;
        }

        rtxdiPairwiseAddNeighbor(st, canonical, nRes, neighborAtCanon, canonAtNeighbor, seed);
    }

    spatial[i] = rtxdiPairwiseFinalize(st, canonical, 40.0, seed);
}
