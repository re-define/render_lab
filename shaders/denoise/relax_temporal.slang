#include "denoise/relax_common.slang"
#define RESTIR_CONFIG 1
#include "lighting/restir/restir_controls.slang"
#include "common/motion.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(2, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;
[[vk::binding(3, 0)]] StructuredBuffer<MotionSample> motion;
[[vk::binding(4, 0)]] StructuredBuffer<uint4> clockBuf;
[[vk::binding(5, 0)]] StructuredBuffer<uint4> prevHistoryRaw;

#ifdef RELAX_INDIRECT
[[vk::binding(6, 0)]] Texture2D<float4> inDiff;
[[vk::binding(7, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outDiffVar;
[[vk::binding(8, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outFastDiffAge;
#else
[[vk::binding(6, 0)]] Texture2D<float4> inDiff;
[[vk::binding(7, 0)]] Texture2D<float4> inSpec;
[[vk::binding(8, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outDiffVar;
[[vk::binding(9, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outSpecVar;
[[vk::binding(10, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outFastDiffAge;
[[vk::binding(11, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outFastSpecAge;
#endif

// ============================================================================
// NRD ReLAX Pass 2: Dual-History Temporal Accumulation + Fast-vs-Main Anti-Lag
//   - Reprojects previous frame via 2x2 bilinear geometry-validated gather.
//   - Maintains Fast history (responsive) + Main history (low-variance converged).
//   - Applies NRD ReLAX Fast-vs-Main Anti-Lag to suppress ghosting on dynamic
//     light/shadow transitions without ever chopping converged static history.
// ============================================================================

inline float spatialSeedVariance(uint2 xy, Surface a, bool leaf, float3 na, Texture2D<float4> tex) {
    float sum1 = 0.0;
    float sum2 = 0.0;
    float wSum = 0.0;
    float planeScale = 0.03 + 0.005 * a.point.w;
    float radialScale = 0.08 + 0.025 * a.point.w;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = int2(xy) + int2(dx, dy);
            if (!inScreen(p)) continue;
            uint j = indexAt(uint2(p));
            Surface b = surfaces[j];
            if (b.id == 0u) continue;
            if (relaxIsLeaf(b, surfaceMaterials[j]) != leaf) continue;
            float w = (dx == 0 && dy == 0)
                ? 1.0
                : relaxDiffGeomWeight(a, b, na, surfaceNormal(b), leaf, planeScale, radialScale, 16.0);
            if (w <= 1e-4) continue;
            float l = luma(relaxSanitize(tex.Load(int3(p, 0)).rgb));
            sum1 += l * w;
            sum2 += l * l * w;
            wSum += w;
        }
    }
    if (wSum <= 1e-5) return 0.0;
    float m1 = sum1 / wSum;
    float m2 = sum2 / wSum;
    return max(m2 - m1 * m1, 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    Surface a = surfaces[i];

    if (a.id == 0u) {
        outDiffVar[xy] = float4(0.0);
        outFastDiffAge[xy] = float4(0.0);
#ifndef RELAX_INDIRECT
        outSpecVar[xy] = float4(0.0);
        outFastSpecAge[xy] = float4(0.0);
#endif
        return;
    }

    SurfaceMaterial matA = surfaceMaterials[i];
    bool leaf = relaxIsLeaf(a, matA);
    float3 na = surfaceNormal(a);
    float roughA = relaxRoughness(matA);

    float3 curDiff = relaxSanitize(inDiff.Load(int3(int2(xy), 0)).rgb);
    float curDiffLuma = luma(curDiff);
#ifndef RELAX_INDIRECT
    float3 curSpec = relaxSanitize(inSpec.Load(int3(int2(xy), 0)).rgb);
    float curSpecLuma = luma(curSpec);
#endif

    uint curClock = clockBuf[0].x;
    bool historyReady = (restirCfg.viewport.w != 0u) && relaxHistoryFrameValid(prevHistoryRaw[0].x, curClock);

    bool hasHistory = false;
    bool softMatch = false;
    float3 prevDiffMain = float3(0.0);
    float3 prevDiffFast = float3(0.0);
    float prevDiffAge = 0.0;
    float prevDiffVar = 0.0;
    float prevNormalDotAvg = 1.0;

#ifndef RELAX_INDIRECT
    float3 prevSpecMain = float3(0.0);
    float3 prevSpecFast = float3(0.0);
    float prevSpecAge = 0.0;
    float prevSpecVar = 0.0;
    float prevRoughAvg = roughA;
#endif

    if (historyReady) {
        MotionSample ms = motion[i];
        if (ms.previousTag != 0u && ms.previousDepth >= 0.0) {
            float2 oldPos = float2(xy) + ms.offset + restirCfg.reprojection.xy;
            if (all(oldPos >= float2(-0.5)) && all(oldPos < float2(screenSize) - 0.5)) {
                int2 base = int2(floor(oldPos));
                float2 f = frac(oldPos);
                float strictMinDot = leaf ? 0.50 : 0.90;
                float strictDepthTol = max(2e-6, (leaf ? 0.08 : 0.035) * ms.previousDepth);

                float wStrict = 0.0;
                float3 sDiffMain = float3(0.0);
                float3 sDiffFast = float3(0.0);
                float sDiffAge = 0.0;
                float sDiffVar = 0.0;
                float sNormalDot = 0.0;
#ifndef RELAX_INDIRECT
                float3 sSpecMain = float3(0.0);
                float3 sSpecFast = float3(0.0);
                float sSpecAge = 0.0;
                float sSpecVar = 0.0;
                float sRough = 0.0;
#endif
                // Soft fallback accumulator for thin foliage / grazing micro-edges.
                float wSoft = 0.0;
                float3 fDiffMain = float3(0.0);
                float3 fDiffFast = float3(0.0);
                float fDiffAge = 0.0;
                float fDiffVar = 0.0;
#ifndef RELAX_INDIRECT
                float3 fSpecMain = float3(0.0);
                float3 fSpecFast = float3(0.0);
                float fSpecAge = 0.0;
                float fSpecVar = 0.0;
#endif
                for (int dy = 0; dy <= 1; ++dy) {
                    for (int dx = 0; dx <= 1; ++dx) {
                        int2 p = base + int2(dx, dy);
                        if (!inScreen(p)) continue;
                        uint pi = indexAt(uint2(p));
                        float bw = max((dx == 0 ? 1.0 - f.x : f.x) * (dy == 0 ? 1.0 - f.y : f.y), 1e-4);

#ifdef RELAX_INDIRECT
                        RelaxIndirectHistory prev = loadRelaxIndirectHistory(prevHistoryRaw, pi);
#else
                        RelaxDirectHistory prev = loadRelaxDirectHistory(prevHistoryRaw, pi);
#endif
                        if (prev.tag == 0u) continue;
                        float nd = leaf ? abs(dot(prev.normal, na)) : dot(prev.normal, na);
                        float dErr = abs(prev.depth - ms.previousDepth);

                        if (prev.tag == ms.previousTag && nd >= strictMinDot && dErr <= strictDepthTol) {
                            sDiffMain += prev.diffMain * bw;
                            sDiffFast += prev.diffFast * bw;
                            sDiffAge += prev.diffAge * bw;
                            sDiffVar += prev.diffVar * bw;
                            sNormalDot += nd * bw;
#ifndef RELAX_INDIRECT
                            sSpecMain += prev.specMain * bw;
                            sSpecFast += prev.specFast * bw;
                            sSpecAge += prev.specAge * bw;
                            sSpecVar += prev.specVar * bw;
                            sRough += prev.roughness * bw;
#endif
                            wStrict += bw;
                        } else if (
                            (leaf && dErr <= max(4e-6, 0.14 * ms.previousDepth) && nd >= 0.35)
                            || (!leaf && prev.tag == ms.previousTag && dErr <= strictDepthTol && nd >= 0.55)
                        ) {
                            fDiffMain += prev.diffMain * bw;
                            fDiffFast += prev.diffFast * bw;
                            fDiffAge += prev.diffAge * bw;
                            fDiffVar += prev.diffVar * bw;
#ifndef RELAX_INDIRECT
                            fSpecMain += prev.specMain * bw;
                            fSpecFast += prev.specFast * bw;
                            fSpecAge += prev.specAge * bw;
                            fSpecVar += prev.specVar * bw;
#endif
                            wSoft += bw;
                        }
                    }
                }

                if (wStrict > 1e-5) {
                    float invW = 1.0 / wStrict;
                    prevDiffMain = sDiffMain * invW;
                    prevDiffFast = sDiffFast * invW;
                    prevDiffAge = sDiffAge * invW;
                    prevDiffVar = sDiffVar * invW;
                    prevNormalDotAvg = sNormalDot * invW;
#ifndef RELAX_INDIRECT
                    prevSpecMain = sSpecMain * invW;
                    prevSpecFast = sSpecFast * invW;
                    prevSpecAge = sSpecAge * invW;
                    prevSpecVar = sSpecVar * invW;
                    prevRoughAvg = sRough * invW;
#endif
                    hasHistory = true;
                } else if (wSoft > 1e-5) {
                    float invW = 1.0 / wSoft;
                    prevDiffMain = fDiffMain * invW;
                    prevDiffFast = fDiffFast * invW;
                    prevDiffAge = min(fDiffAge * invW, 6.0);
                    prevDiffVar = fDiffVar * invW;
#ifndef RELAX_INDIRECT
                    prevSpecMain = fSpecMain * invW;
                    prevSpecFast = fSpecFast * invW;
                    prevSpecAge = min(fSpecAge * invW, 4.0);
                    prevSpecVar = fSpecVar * invW;
#endif
                    hasHistory = true;
                    softMatch = true;
                }
            }
        }
    }

    float maxDiffAge =
#ifdef RELAX_INDIRECT
        RELAX_INDIRECT_MAX_AGE;
#else
        RELAX_DIRECT_MAX_DIFF;
#endif
    float maxFastAge =
#ifdef RELAX_INDIRECT
        RELAX_INDIRECT_FAST;
#else
        RELAX_DIRECT_MAX_FAST;
#endif

    float3 outDiffMain = curDiff;
    float3 outDiffFast = curDiff;
    float outDiffAge = 1.0;
    float nextDiffVar = 0.0;

    if (hasHistory) {
        float diffFastAge = min(prevDiffAge + 1.0, maxFastAge);
        float alphaFast = 1.0 / max(diffFastAge, 1.0);
        outDiffFast = lerp(prevDiffFast, curDiff, alphaFast);

        // NRD ReLAX Fast-vs-Main Anti-Lag (standard perceptual-space on Direct local lights;
        // GI-1.2 Indirect remains unchanged).
#ifdef RELAX_INDIRECT
        float antilag = relaxAntiLag(luma(outDiffFast), luma(prevDiffMain), prevDiffVar);
        float effAge = lerp(prevDiffAge, min(prevDiffAge, maxFastAge), antilag * 0.80);
        outDiffAge = min(effAge + 1.0, softMatch ? 8.0 : maxDiffAge);
        float alphaMain = max(1.0 / outDiffAge, 1.0 / maxDiffAge);
        alphaMain = lerp(alphaMain, max(alphaMain, 0.35), antilag);
        outDiffMain = lerp(prevDiffMain, curDiff, alphaMain);

        float diffErr = curDiffLuma - luma(outDiffMain);
        float alphaVar = max(1.0 / outDiffAge, lerp(0.10, 0.30, antilag));
        nextDiffVar = lerp(prevDiffVar, diffErr * diffErr, alphaVar);
#else
        float antilag = relaxPerceptualAntiLag(luma(outDiffFast), luma(prevDiffMain), prevDiffVar);
        float floorAge = prevDiffAge >= 4.0 ? 4.0 : prevDiffAge;
        float effAge = lerp(prevDiffAge, min(prevDiffAge, floorAge), antilag * 0.90);
        outDiffAge = min(effAge + 1.0, softMatch ? 8.0 : maxDiffAge);
        float alphaMain = max(1.0 / outDiffAge, 1.0 / maxDiffAge);
        alphaMain = lerp(alphaMain, max(alphaMain, 0.80), antilag);
        outDiffMain = lerp(prevDiffMain, curDiff, alphaMain);
        outDiffFast = lerp(outDiffFast, outDiffMain, antilag * 0.85);

        float diffErr = curDiffLuma - luma(outDiffMain);
        float alphaVar = max(1.0 / outDiffAge, lerp(0.10, 0.25, antilag));
        nextDiffVar = lerp(prevDiffVar, diffErr * diffErr, alphaVar);
#endif
    } else {
        nextDiffVar = max(spatialSeedVariance(xy, a, leaf, na, inDiff), curDiffLuma * curDiffLuma * 0.08);
    }

    outDiffVar[xy] = float4(relaxSanitize(outDiffMain), relaxSanitizeScalar(nextDiffVar));
    outFastDiffAge[xy] = float4(relaxSanitize(outDiffFast), outDiffAge);

#ifndef RELAX_INDIRECT
    float3 outSpecMain = curSpec;
    float3 outSpecFast = curSpec;
    float outSpecAge = 1.0;
    float nextSpecVar = 0.0;

    if (hasHistory) {
        // Roughness- and curvature-aware specular history cap (limits specular lag on glossy rotation).
        float normalDelta = saturate(1.0 - prevNormalDotAvg);
        float roughDelta = abs(roughA - prevRoughAvg);
        float specParallaxPenalty = saturate(normalDelta * 40.0 + roughDelta * 8.0);
        float maxSpecAge = lerp(12.0, 28.0, roughA);
        maxSpecAge = lerp(maxSpecAge, 4.0, specParallaxPenalty * (1.0 - roughA));

        float specFastAge = min(prevSpecAge + 1.0, 2.5);
        float alphaSpecFast = 1.0 / max(specFastAge, 1.0);
        outSpecFast = lerp(prevSpecFast, curSpec, alphaSpecFast);

        float specAntilag = relaxPerceptualAntiLag(luma(outSpecFast), luma(prevSpecMain), prevSpecVar);
        float floorSpecAge = prevSpecAge >= 4.0 ? 4.0 : prevSpecAge;
        float effSpecAge = lerp(prevSpecAge, min(prevSpecAge, floorSpecAge), specAntilag * 0.90);
        outSpecAge = min(effSpecAge + 1.0, softMatch ? 5.0 : maxSpecAge);
        float alphaSpec = max(1.0 / outSpecAge, 1.0 / maxSpecAge);
        alphaSpec = lerp(alphaSpec, max(alphaSpec, 0.80), specAntilag);
        outSpecMain = lerp(prevSpecMain, curSpec, alphaSpec);
        outSpecFast = lerp(outSpecFast, outSpecMain, specAntilag * 0.85);

        float specErr = curSpecLuma - luma(outSpecMain);
        float alphaSpecVar = max(1.0 / outSpecAge, lerp(0.12, 0.25, specAntilag));
        nextSpecVar = lerp(prevSpecVar, specErr * specErr, alphaSpecVar);
    } else {
        nextSpecVar = max(spatialSeedVariance(xy, a, leaf, na, inSpec), curSpecLuma * curSpecLuma * 0.12);
    }

    outSpecVar[xy] = float4(relaxSanitize(outSpecMain), relaxSanitizeScalar(nextSpecVar));
    outFastSpecAge[xy] = float4(relaxSanitize(outSpecFast), outSpecAge);
#endif
}
