#include "denoise/relax_common.slang"
#define RESTIR_CONFIG 1
#include "lighting/restir/restir_controls.slang"
#include "common/motion.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(2, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;
[[vk::binding(3, 0)]] StructuredBuffer<MotionSample> motion;
[[vk::binding(4, 0)]] StructuredBuffer<uint4> clockBuf;
[[vk::binding(5, 0)]] Texture2D<float> depthImage;
[[vk::binding(6, 0)]] StructuredBuffer<uint4> prevHistoryRaw;

#ifdef RELAX_INDIRECT
[[vk::binding(7, 0)]] Texture2D<float4> filteredDiffVar;
[[vk::binding(8, 0)]] Texture2D<float4> fixedDiffVar;
[[vk::binding(9, 0)]] Texture2D<float4> accumFastDiffAge;
[[vk::binding(10, 0)]] RWStructuredBuffer<uint4> nextHistoryRaw;
[[vk::binding(11, 0)]] RWStructuredBuffer<float4> outputIndirect;
#else
[[vk::binding(7, 0)]] Texture2D<float4> filteredDiffVar;
[[vk::binding(8, 0)]] Texture2D<float4> filteredSpecVar;
[[vk::binding(9, 0)]] Texture2D<float4> fixedDiffVar;
[[vk::binding(10, 0)]] Texture2D<float4> fixedSpecVar;
[[vk::binding(11, 0)]] Texture2D<float4> accumFastDiffAge;
[[vk::binding(12, 0)]] Texture2D<float4> accumFastSpecAge;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint4> nextHistoryRaw;
[[vk::binding(14, 0)]] RWStructuredBuffer<Radiance> outputDirect;
#define SCENE_LIGHT_BINDING 15
#include "common/scene_lights.slang"
#include "lighting/restir/restir_rtxdi.slang"
[[vk::binding(16, 0)]] StructuredBuffer<uint> sigmaSunVis;
#endif

// ============================================================================
// NRD ReLAX Pass 5: History Clamping / Temporal Stabilization & Ping-Pong Commit
//   - Stabilizes the post-À-trous result against previous stabilized history
//     clamped to the local geometry-consistent 3x3 variance envelope.
//   - Commits unblurred temporal main/fast history + stabilized history directly
//     into the ping-pong history buffer (zero extra copy pass) and packs output.
// ============================================================================

inline void localEnvelope3x3(
    uint2 xy,
    Surface a,
    float3 na,
    bool leaf,
    Texture2D<float4> tex,
    float3 centerVal,
    out float3 meanOut,
    out float3 stdOut
) {
    float3 m1 = centerVal;
    float3 m2 = centerVal * centerVal;
    float wSum = 1.0;
    float planeScale = 0.02 + 0.004 * a.point.w;
    float radialScale = 0.08 + 0.024 * a.point.w;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int2 p = int2(xy) + int2(dx, dy);
            if (!inScreen(p)) continue;
            uint j = indexAt(uint2(p));
            Surface b = surfaces[j];
            if (b.id == 0u) continue;
            if (relaxIsLeaf(b, surfaceMaterials[j]) != leaf) continue;
            float w = relaxDiffGeomWeight(a, b, na, surfaceNormal(b), leaf, planeScale, radialScale, 20.0);
            if (w <= 1e-4) continue;
            float3 tap = relaxSanitize(tex.Load(int3(p, 0)).rgb);
            m1 += tap * w;
            m2 += tap * tap * w;
            wSum += w;
        }
    }
    float invW = 1.0 / max(wSum, 1e-5);
    meanOut = m1 * invW;
    stdOut = sqrt(max(m2 * invW - meanOut * meanOut, float3(0.0)));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    uint curClock = clockBuf[0].x;
    if (i == 0u) {
        nextHistoryRaw[0] = uint4(curClock, 0u, 0u, 0u);
    }

    Surface a = surfaces[i];
    if (a.id == 0u) {
#ifdef RELAX_INDIRECT
        RelaxIndirectHistory emptyH = (RelaxIndirectHistory)0;
        storeRelaxIndirectHistory(nextHistoryRaw, i, emptyH, float2(0.0));
        outputIndirect[i] = float4(0.0);
#else
        RelaxDirectHistory emptyH = (RelaxDirectHistory)0;
        storeRelaxDirectHistory(nextHistoryRaw, i, emptyH, float2(0.0));
        Radiance emptyR;
        emptyR.color = float4(0.0);
        emptyR.moments = float4(0.0);
        outputDirect[i] = emptyR;
#endif
        return;
    }

    SurfaceMaterial matA = surfaceMaterials[i];
    bool leaf = relaxIsLeaf(a, matA);
    float3 na = surfaceNormal(a);
    float roughA = relaxRoughness(matA);
    float curDepth = depthImage.Load(int3(int2(xy), 0));
    uint curTag = restirCfg.viewport.w != 0u ? motion[i].currentTag : a.id;

    float4 filtD = filteredDiffVar.Load(int3(int2(xy), 0));
    float4 fixD = fixedDiffVar.Load(int3(int2(xy), 0));
    float4 fastDA = accumFastDiffAge.Load(int3(int2(xy), 0));
    float3 curFiltDiff = relaxSanitize(filtD.rgb);
    float diffAge = fastDA.a;
    float diffAntilag =
#ifdef RELAX_INDIRECT
        relaxAntiLag(luma(fastDA.rgb), luma(fixD.rgb), fixD.a);
#else
        relaxPerceptualAntiLag(luma(fastDA.rgb), luma(fixD.rgb), fixD.a);
#endif

#ifndef RELAX_INDIRECT
    float4 filtS = filteredSpecVar.Load(int3(int2(xy), 0));
    float4 fixS = fixedSpecVar.Load(int3(int2(xy), 0));
    float4 fastSA = accumFastSpecAge.Load(int3(int2(xy), 0));
    float3 curFiltSpec = relaxSanitize(filtS.rgb);
    float specAge = fastSA.a;
    float specAntilag = relaxPerceptualAntiLag(luma(fastSA.rgb), luma(fixS.rgb), fixS.a);
#endif

    // Reproject previous post-À-trous stabilized history for final anti-shimmer stabilization.
    bool hasStab = false;
    float3 prevStabDiff = float3(0.0);
    float prevStabAge = 0.0;
#ifndef RELAX_INDIRECT
    float3 prevStabSpec = float3(0.0);
#endif

    bool historyReady = (restirCfg.viewport.w != 0u) && relaxHistoryFrameValid(prevHistoryRaw[0].x, curClock);
    if (historyReady) {
        MotionSample ms = motion[i];
        if (ms.previousTag != 0u && ms.previousDepth >= 0.0) {
            float2 oldPos = float2(xy) + ms.offset + restirCfg.reprojection.xy;
            if (all(oldPos >= float2(-0.5)) && all(oldPos < float2(screenSize) - 0.5)) {
                int2 base = int2(floor(oldPos));
                float2 f = frac(oldPos);
                float minDot = leaf ? 0.50 : 0.90;
                float depthTol = max(2e-6, (leaf ? 0.09 : 0.035) * ms.previousDepth);

                float3 sumSD = float3(0.0);
                float sumSAge = 0.0;
#ifndef RELAX_INDIRECT
                float3 sumSS = float3(0.0);
#endif
                float wTotal = 0.0;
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
                        if (prev.tag != ms.previousTag) continue;
                        float nd = leaf ? abs(dot(prev.normal, na)) : dot(prev.normal, na);
                        if (nd < minDot) continue;
                        if (abs(prev.depth - ms.previousDepth) > depthTol) continue;
                        sumSD += prev.stabDiff * bw;
                        sumSAge += prev.stabAge * bw;
#ifndef RELAX_INDIRECT
                        sumSS += prev.stabSpec * bw;
#endif
                        wTotal += bw;
                    }
                }
                if (wTotal > 1e-5) {
                    float invW = 1.0 / wTotal;
                    prevStabDiff = sumSD * invW;
                    prevStabAge = sumSAge * invW;
#ifndef RELAX_INDIRECT
                    prevStabSpec = sumSS * invW;
#endif
                    hasStab = true;
                }
            }
        }
    }

    float3 finalDiff = curFiltDiff;
    float nextStabAge = 1.0;
    float directDiffAntilag = 0.0;

    if (hasStab) {
        // Measure Anti-Lag against Fast history (`fastDA`) vs reprojected stabilized history
        // (`prevStabDiff`) so single-frame Halton edge jitter stays rock-solid while genuine
        // moving shadows immediately break out of stale history on both entry and exit.
        float stabAntilag = max(
            diffAntilag,
#ifdef RELAX_INDIRECT
            relaxAntiLag(luma(fastDA.rgb), luma(prevStabDiff), fixD.a)
#else
            relaxPerceptualAntiLag(luma(fastDA.rgb), luma(prevStabDiff), fixD.a)
#endif
        );
        float3 dMean, dStd;
        localEnvelope3x3(xy, a, na, leaf, filteredDiffVar, curFiltDiff, dMean, dStd);
#ifdef RELAX_INDIRECT
        directDiffAntilag = stabAntilag;
        float gammaD = lerp(2.25, 0.55, stabAntilag);
        float3 dMargin = max(dStd * gammaD, dMean * 0.04 + float3(0.008));
        float3 clampedPrevD = clamp(prevStabDiff, max(dMean - dMargin, float3(0.0)), dMean + dMargin);
        nextStabAge = min(prevStabAge + 1.0, 20.0);
        float alphaStabD = max(1.0 / nextStabAge, lerp(0.12, 0.88, stabAntilag));
#else
        directDiffAntilag = min(
            stabAntilag,
            relaxPerceptualAntiLag(luma(dMean), luma(prevStabDiff), fixD.a)
        );
        float gammaD = lerp(2.15, 0.35, stabAntilag);
        float3 dMargin = max(dStd * gammaD, dMean * 0.04 + float3(0.004));
        float3 clampedPrevD = clamp(prevStabDiff, max(dMean - dMargin, float3(0.0)), dMean + dMargin);
        float rawStabAge = min(prevStabAge + 1.0, 16.0);
        nextStabAge = lerp(rawStabAge, min(rawStabAge, 2.0), stabAntilag);
        float alphaStabD = max(1.0 / nextStabAge, lerp(0.14, 0.88, stabAntilag));
#endif
        finalDiff = lerp(clampedPrevD, curFiltDiff, alphaStabD);
    }

    // Controlled spatial-to-temporal feedback: feed a modest slice of filtered radiance into
    // `nextMain` ONLY while young/noisy (`age < 8`), keeping converged shadows razor sharp.
    float youngFeedD = saturate((8.0 - diffAge) / 7.0) * 0.30;
    float3 nextDiffMain = lerp(relaxSanitize(fixD.rgb), curFiltDiff, youngFeedD);

#ifdef RELAX_INDIRECT
    RelaxIndirectHistory nextH;
    nextH.diffMain = nextDiffMain;
    nextH.diffAge = diffAge;
    nextH.diffFast = relaxSanitize(fastDA.rgb);
    nextH.diffVar = relaxSanitizeScalar(fixD.a);
    nextH.stabDiff = relaxSanitize(finalDiff);
    nextH.stabAge = nextStabAge;
    nextH.normal = na;
    nextH.depth = curDepth;
    nextH.tag = curTag;
    nextH.flags = leaf ? 1u : 0u;
    storeRelaxIndirectHistory(nextHistoryRaw, i, nextH, a.normalOct);

    outputIndirect[i] = float4(relaxSanitize(finalDiff), 0.0);
#else
    float3 finalSpec = curFiltSpec;
    float directSpecAntilag = 0.0;
    if (hasStab) {
        float stabSpecAntilag = max(
            specAntilag,
            relaxPerceptualAntiLag(luma(fastSA.rgb), luma(prevStabSpec), fixS.a)
        );
        float3 sMean, sStd;
        localEnvelope3x3(xy, a, na, leaf, filteredSpecVar, curFiltSpec, sMean, sStd);
        directSpecAntilag = min(
            stabSpecAntilag,
            relaxPerceptualAntiLag(luma(sMean), luma(prevStabSpec), fixS.a)
        );
        float gammaS = lerp(1.95, 0.35, stabSpecAntilag);
        float3 sMargin = max(sStd * gammaS, sMean * 0.06 + float3(0.005));
        float3 clampedPrevS = clamp(prevStabSpec, max(sMean - sMargin, float3(0.0)), sMean + sMargin);
        float alphaStabS = max(1.0 / nextStabAge, lerp(lerp(0.24, 0.15, roughA), 0.88, stabSpecAntilag));
        finalSpec = lerp(clampedPrevS, curFiltSpec, alphaStabS);
    }

    float youngFeedS = saturate((6.0 - specAge) / 5.0) * 0.25 * saturate((roughA - 0.06) * 3.0);
    float3 nextSpecMain = lerp(relaxSanitize(fixS.rgb), curFiltSpec, youngFeedS);

    // Commit pure local-light history to nextHistoryRaw BEFORE composing analytic SIGMA sun!
    RelaxDirectHistory nextH;
    nextH.diffMain = nextDiffMain;
    nextH.diffAge = diffAge;
    nextH.diffFast = relaxSanitize(fastDA.rgb);
    nextH.diffVar = relaxSanitizeScalar(fixD.a);
    nextH.specMain = nextSpecMain;
    nextH.specAge = specAge;
    nextH.specFast = relaxSanitize(fastSA.rgb);
    nextH.specVar = relaxSanitizeScalar(fixS.a);
    nextH.stabDiff = relaxSanitize(finalDiff);
    nextH.roughness = roughA;
    nextH.stabSpec = relaxSanitize(finalSpec);
    nextH.stabAge = nextStabAge;
    nextH.normal = na;
    nextH.depth = curDepth;
    nextH.tag = curTag;
    nextH.flags = leaf ? 1u : 0u;
    storeRelaxDirectHistory(nextHistoryRaw, i, nextH, a.normalOct);

    // Compose analytic primary directional sun modulated by NRD SIGMA denoised visibility.
    // Keeps sun specular razor-sharp, eliminates boot/pillar light leaking, and merges
    // exact SIGMA scalar shadow motion with local-light anti-lag into the unified reactive mask.
    float3 outDiff = finalDiff;
    float3 outSpec = finalSpec;
    float shadowReactive = 0.0;
    if (restirSeparateSunSigma() && !leaf) {
        float2 sigmaPair = unpackHalf2x16(sigmaSunVis[i]);
        float sunVis = saturate(sigmaPair.x);
        shadowReactive = saturate(sigmaPair.y);
        int sunIdx = restirPrimarySunIndex();
        if (sunIdx >= 0 && uint(sunIdx) < restirCfg.options.y && sunVis > 0.0) {
            RtxdiLightEval sunEv = rtxdiEvaluateSample(
                a,
                matA,
                uint(sunIdx),
                float2(0.0, 0.0),
                restirCfg.cameraEye.xyz,
                0.0
            );
            if (sunEv.valid) {
                outDiff += sunEv.diffuse * sunVis;
                outSpec += sunEv.specular * sunVis;
            }
        }
    }

    float localReactive = (!leaf && hasStab && prevStabAge >= 2.0)
        ? smoothstep(0.28, 0.78, max(directDiffAntilag, directSpecAntilag))
        : 0.0;
    float directReactive = max(localReactive, shadowReactive);

    Radiance packed;
    float3 cleanDiff = relaxSanitize(outDiff);
    float3 cleanSpec = relaxSanitize(outSpec);
    packed.color = float4(cleanDiff, luma(cleanDiff));
    packed.moments = float4(cleanSpec, directReactive);
    outputDirect[i] = packed;
#endif
}
