#include "denoise/relax_common.slang"
#define RESTIR_CONFIG 1
#include "lighting/restir/restir_controls.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(2, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;

#ifdef RELAX_INDIRECT
[[vk::binding(3, 0)]] StructuredBuffer<float4> rawIndirect;
[[vk::binding(4, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outDiff;
#else
[[vk::binding(3, 0)]] StructuredBuffer<Radiance> rawDirect;
[[vk::binding(4, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outDiff;
[[vk::binding(5, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outSpec;
#endif

// ============================================================================
// NRD ReLAX Pass 1: Pre-Pass (Geometry-Aware Firefly Suppression + Light Pre-Blur)
//   - Suppresses isolated 1-spp Monte Carlo firefly spikes while preserving hue
//     and never clamping deterministic Reference mode (`options.x == 3u`).
//   - Applies a tight geometry-stopping 3x3 spatial pre-blur on noisy inputs to
//     stabilize variance and temporal moments without softening contact shadows.
// ============================================================================

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    Surface a = surfaces[i];

    if (a.id == 0u) {
        outDiff[xy] = float4(0.0);
#ifndef RELAX_INDIRECT
        outSpec[xy] = float4(0.0);
#endif
        return;
    }

    SurfaceMaterial matA = surfaceMaterials[i];
    bool leaf = relaxIsLeaf(a, matA);
    float3 na = surfaceNormal(a);
    float roughA = relaxRoughness(matA);
    bool isReference = (restirCfg.options.x == 3u);

#ifdef RELAX_INDIRECT
    float3 centerDiff = relaxSanitize(rawIndirect[i].rgb);
    float centerDiffLuma = luma(centerDiff);
#else
    Radiance rawA = rawDirect[i];
    float3 centerDiff = relaxSanitize(rawA.color.rgb);
    float3 centerSpec = relaxSanitize(rawA.moments.rgb);
    float centerDiffLuma = luma(centerDiff);
    float centerSpecLuma = luma(centerSpec);
#endif

    // Collect geometry-consistent 3x3 neighbor statistics for firefly suppression and pre-blur.
    float planeScale = 0.018 + 0.004 * a.point.w;
    float radialScale = leaf ? (0.08 + 0.025 * a.point.w) : (0.075 + 0.022 * a.point.w);

    float diffSumL = 0.0;
    float diffM2L = 0.0;
    float diffMax1 = 0.0;
    float diffMax2 = 0.0;
    float nCount = 0.0;

    float3 blurDiff = centerDiff;
    float wDiffSum = 1.0;

#ifndef RELAX_INDIRECT
    float specSumL = 0.0;
    float specM2L = 0.0;
    float specMax1 = 0.0;
    float specMax2 = 0.0;
    float3 blurSpec = centerSpec;
    float wSpecSum = 1.0;
#endif

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int2 p = int2(xy) + int2(dx, dy);
            if (!inScreen(p)) continue;
            uint j = indexAt(uint2(p));
            Surface b = surfaces[j];
            if (b.id == 0u) continue;
            SurfaceMaterial matB = surfaceMaterials[j];
            if (relaxIsLeaf(b, matB) != leaf) continue;

            float3 nb = surfaceNormal(b);
            float gDiff = relaxDiffGeomWeight(a, b, na, nb, leaf, planeScale, radialScale, 32.0);
            if (gDiff <= 1e-4) continue;

#ifdef RELAX_INDIRECT
            float3 tapDiff = relaxSanitize(rawIndirect[j].rgb);
            float dl = luma(tapDiff);
#else
            Radiance rawB = rawDirect[j];
            float3 tapDiff = relaxSanitize(rawB.color.rgb);
            float3 tapSpec = relaxSanitize(rawB.moments.rgb);
            float dl = luma(tapDiff);
            float sl = luma(tapSpec);
#endif
            diffSumL += dl;
            diffM2L += dl * dl;
            if (dl >= diffMax1) {
                diffMax2 = diffMax1;
                diffMax1 = dl;
            } else if (dl > diffMax2) {
                diffMax2 = dl;
            }
            nCount += 1.0;

            float spatialW = (dx == 0 || dy == 0) ? 0.35 : 0.18;
            // Tight pre-blur preserves sharp shadow edges by penalizing large radiance jumps.
            float lumaScale = max(max(centerDiffLuma, dl), 0.10);
            float lumaW = exp(-abs(centerDiffLuma - dl) / (0.85 * lumaScale));
            float wd = spatialW * gDiff * lumaW;
            blurDiff += tapDiff * wd;
            wDiffSum += wd;

#ifndef RELAX_INDIRECT
            specSumL += sl;
            specM2L += sl * sl;
            if (sl >= specMax1) {
                specMax2 = specMax1;
                specMax1 = sl;
            } else if (sl > specMax2) {
                specMax2 = sl;
            }
            if (roughA > 0.08) {
                float roughB = relaxRoughness(matB);
                float gSpec = relaxSpecGeomWeight(a, b, na, nb, roughA, roughB, leaf, planeScale, radialScale);
                if (gSpec > 1e-4) {
                    float sScale = max(max(centerSpecLuma, sl), 0.15);
                    float sLumaW = exp(-abs(centerSpecLuma - sl) / (2.0 * sScale));
                    float ws = (spatialW * saturate((roughA - 0.06) * 2.5)) * gSpec * sLumaW;
                    blurSpec += tapSpec * ws;
                    wSpecSum += ws;
                }
            }
#endif
        }
    }

    // Hue-preserving firefly suppression on raw center sample before gentle pre-blur mix.
    if (!isReference && nCount >= 3.0) {
        float dMean = diffSumL / nCount;
        float dStd = sqrt(max(diffM2L / nCount - dMean * dMean, 0.0));
        float dCeil = max(dMean + 3.2 * dStd, diffMax2 * 2.2) + 0.25;
        if (centerDiffLuma > dCeil && centerDiffLuma > 1e-5) {
            float3 oldCenterDiff = centerDiff;
            centerDiff *= dCeil / centerDiffLuma;
            centerDiffLuma = dCeil;
            blurDiff = max(blurDiff - oldCenterDiff, float3(0.0)) + centerDiff;
        }
#ifndef RELAX_INDIRECT
        float sMean = specSumL / nCount;
        float sStd = sqrt(max(specM2L / nCount - sMean * sMean, 0.0));
        float sCeil = max(sMean + 3.5 * sStd, specMax2 * 2.5) + 0.40;
        if (centerSpecLuma > sCeil && centerSpecLuma > 1e-5) {
            float3 oldCenterSpec = centerSpec;
            centerSpec *= sCeil / centerSpecLuma;
            centerSpecLuma = sCeil;
            blurSpec = max(blurSpec - oldCenterSpec, float3(0.0)) + centerSpec;
        }
#endif
    }

#ifdef RELAX_INDIRECT
    // GI-1.2 probes are already 3x3 resolved; keep pre-pass gentle to protect sharp corners.
    float3 preDiff = lerp(centerDiff, blurDiff / max(wDiffSum, 1e-5), isReference ? 0.0 : 0.35);
    outDiff[xy] = float4(relaxSanitize(preDiff), luma(preDiff));
#else
    float preMix = isReference ? 0.0 : (leaf ? 0.55 : 0.40);
    float3 preDiff = lerp(centerDiff, blurDiff / max(wDiffSum, 1e-5), preMix);
    float specMix = isReference ? 0.0 : saturate((roughA - 0.08) * 0.55);
    float3 preSpec = lerp(centerSpec, blurSpec / max(wSpecSum, 1e-5), specMix);
    outDiff[xy] = float4(relaxSanitize(preDiff), luma(preDiff));
    outSpec[xy] = float4(relaxSanitize(preSpec), roughA);
#endif
}
