#include "denoise/relax_common.slang"
#define RESTIR_CONFIG 1
#include "lighting/restir/restir_controls.slang"
#include "common/motion.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(2, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;
[[vk::binding(3, 0)]] StructuredBuffer<MotionSample> motion;
[[vk::binding(4, 0)]] StructuredBuffer<uint4> clockBuf;
[[vk::binding(5, 0)]] Texture2D<float> depthImage;
[[vk::binding(6, 0)]] StructuredBuffer<uint4> prevSigmaHistory;
[[vk::binding(7, 0)]] Texture2D<float4> inSigmaSpatial;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint4> nextSigmaHistory;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> outSigmaVis;

// ============================================================================
// NRD SIGMA Pass 2: Penumbra-Adaptive Temporal Stabilization & Reactive Mask
//   - Compact 16 B/px ping-pong history: (half2(vis, age), normalOct, depth, tag).
//   - Hard contact shadows (penumbraPx <= 0.55 px) cap maxAge = 1.0 -> mathematically
//     zero ghosting on walking character boots, pillars, and hard shadow silhouettes.
//   - Soft penumbras (penumbraPx >= 2.8 px) accumulate up to 12..14 frames with strict
//     3x3 spatial variance clamping + shadow-motion anti-lag for zero torso/head trails.
//   - Outputs packed half2(denoisedVis, shadowReactive) for analytic sun composition in
//     ReLAX and unified reactive history reset in TAA & DLSS.
// ============================================================================

struct SigmaHistory {
    float vis;
    float age;
    float3 normal;
    float depth;
    uint tag;
};

inline SigmaHistory loadSigmaHistory(StructuredBuffer<uint4> buf, uint idx) {
    uint4 w = buf[1u + idx];
    float2 va = unpackHalf2x16(w.x);
    SigmaHistory h;
    h.vis = saturate(va.x);
    h.age = clamp(relaxSanitizeScalar(va.y), 0.0, 32.0);
    h.normal = relaxDecodeNormal(w.y);
    h.depth = asfloat(w.z);
    h.tag = w.w;
    return h;
}

inline void storeSigmaHistory(RWStructuredBuffer<uint4> buf, uint idx, float vis, float age, float2 normalOct, float depth, uint tag) {
    buf[1u + idx] = uint4(
        packHalf2x16(float2(saturate(vis), clamp(age, 0.0, 32.0))),
        relaxPackSnorm2x16(normalOct),
        asuint(depth),
        tag
    );
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    uint curClock = clockBuf[0].x;
    if (i == 0u) {
        nextSigmaHistory[0] = uint4(curClock, 0u, 0u, 0u);
    }

    Surface a = surfaces[i];
    if (a.id == 0u || !restirSeparateSunSigma()) {
        storeSigmaHistory(nextSigmaHistory, i, 1.0, 0.0, float2(0.0), 0.0, 0u);
        outSigmaVis[i] = packHalf2x16(float2(1.0, 0.0));
        return;
    }

    SurfaceMaterial matA = surfaceMaterials[i];
    bool leaf = relaxIsLeaf(a, matA);
    if (leaf) {
        storeSigmaHistory(nextSigmaHistory, i, 1.0, 0.0, float2(0.0), 0.0, 0u);
        outSigmaVis[i] = packHalf2x16(float2(1.0, 0.0));
        return;
    }
    float3 na = surfaceNormal(a);
    float zA = restirLinearViewZ(a.point.xyz);
    float pixelWorld = max(zA * restirInvFocalPx(), 1e-4);
    float curDepth = depthImage.Load(int3(int2(xy), 0));
    uint curTag = restirCfg.viewport.w != 0u ? motion[i].currentTag : a.id;

    float4 sp = inSigmaSpatial.Load(int3(int2(xy), 0));
    float curVis = saturate(sp.x);
    float centerPenumbra = max(sp.y, 0.0);
    float spStd = max(sp.w, 0.0);

    // 1. Collect geometry-consistent 3x3 filtered visibility neighborhood for variance clamping
    //    and soft-penumbra continuity (never widens tight occluded contact shadows).
    float sumV = curVis;
    float sumV2 = curVis * curVis;
    float wSum = 1.0;
    float nbMin = curVis;
    float nbMax = curVis;
    float maxSoftPenumbra = centerPenumbra;
    bool tightContact = (!leaf && curVis < 0.5 && centerPenumbra < 0.75);

    float planeTol = max(pixelWorld * 1.6, 0.015);
    float radialTol = max(pixelWorld * 4.0, 0.06);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int2 p = int2(xy) + int2(dx, dy);
            if (!inScreen(p)) continue;
            uint j = indexAt(uint2(p));
            Surface b = surfaces[j];
            if (b.id == 0u) continue;
            if (relaxIsLeaf(b, surfaceMaterials[j]) != leaf) continue;
            float w = relaxDiffGeomWeight(a, b, na, surfaceNormal(b), leaf, planeTol, radialTol, 24.0);
            if (w <= 1e-4) continue;
            float4 tap = inSigmaSpatial.Load(int3(p, 0));
            float tv = saturate(tap.x);
            sumV += tv * w;
            sumV2 += tv * tv * w;
            wSum += w;
            nbMin = min(nbMin, tv);
            nbMax = max(nbMax, tv);
            if (!tightContact && tap.y > maxSoftPenumbra) {
                maxSoftPenumbra = tap.y;
            }
        }
    }
    float invW = 1.0 / max(wSum, 1e-5);
    float nbMean = sumV * invW;
    float nbStd = sqrt(max(sumV2 * invW - nbMean * nbMean, 0.0));

    // 2. 2x2 bilinear geometry-validated reprojection of previous SIGMA shadow history
    //    (with curvature/foliage soft fallback matching ReLAX so fluted pillars & thin leaves
    //    keep continuous history across Halton jitter phases).
    bool hasHistory = false;
    bool softMatch = false;
    float prevVis = curVis;
    float prevAge = 0.0;
    bool historyReady = (restirCfg.viewport.w != 0u) && relaxHistoryFrameValid(prevSigmaHistory[0].x, curClock);

    if (historyReady) {
        MotionSample ms = motion[i];
        if (ms.previousTag != 0u && ms.previousDepth >= 0.0) {
            float2 oldPos = float2(xy) + ms.offset + restirCfg.reprojection.xy;
            if (all(oldPos >= float2(-0.5)) && all(oldPos < float2(screenSize) - 0.5)) {
                int2 base = int2(floor(oldPos));
                float2 f = frac(oldPos);
                float minDot = leaf ? 0.45 : 0.90;
                float depthTol = max(2e-6, (leaf ? 0.09 : 0.035) * ms.previousDepth);

                float vStrict = 0.0, aStrict = 0.0, wStrict = 0.0;
                float vSoft = 0.0, aSoft = 0.0, wSoft = 0.0;
                for (int dy = 0; dy <= 1; ++dy) {
                    for (int dx = 0; dx <= 1; ++dx) {
                        int2 p = base + int2(dx, dy);
                        if (!inScreen(p)) continue;
                        uint pi = indexAt(uint2(p));
                        SigmaHistory prev = loadSigmaHistory(prevSigmaHistory, pi);
                        if (prev.tag == 0u) continue;
                        float nd = leaf ? abs(dot(prev.normal, na)) : dot(prev.normal, na);
                        float dErr = abs(prev.depth - ms.previousDepth);
                        float bw = max((dx == 0 ? 1.0 - f.x : f.x) * (dy == 0 ? 1.0 - f.y : f.y), 1e-4);

                        if (prev.tag == ms.previousTag && nd >= minDot && dErr <= depthTol) {
                            vStrict += prev.vis * bw;
                            aStrict += prev.age * bw;
                            wStrict += bw;
                        } else if (
                            (leaf && dErr <= max(4e-6, 0.22 * ms.previousDepth) && nd >= 0.25)
                            || (!leaf && prev.tag == ms.previousTag && dErr <= depthTol && nd >= 0.55)
                        ) {
                            vSoft += prev.vis * bw;
                            aSoft += prev.age * bw;
                            wSoft += bw;
                        }
                    }
                }
                if (wStrict > 1e-5) {
                    float invH = 1.0 / wStrict;
                    prevVis = saturate(vStrict * invH);
                    prevAge = aStrict * invH;
                    hasHistory = true;
                } else if (wSoft > 1e-5) {
                    float invH = 1.0 / wSoft;
                    prevVis = saturate(vSoft * invH);
                    prevAge = min(aSoft * invH, 8.0);
                    hasHistory = true;
                    softMatch = true;
                }
            }
        }
    }

    // 3. Penumbra-adaptive temporal stabilization + neighborhood variance clamping + moving-shadow anti-lag.
    //    Only apply spatial neighborhood clamping when enough geometry-consistent neighbors exist
    //    (`wSum >= 2.2`, non-leaf), so isolated foliage cards and fluted pillar ridges never collapse
    //    `prevVis` to raw 1-spp binary center samples while continuous floors/pedestals snap in 1 frame.
    float effPenumbra = tightContact ? centerPenumbra : maxSoftPenumbra;
    float maxAge = lerp(softMatch ? 8.0 : 12.0, leaf ? 16.0 : 14.0, smoothstep(0.55, 2.8, effPenumbra));
    // On disoccluded volumetric foliage leaves (hasHistory == false), seed from the 3x3
    // leaf-cluster mean instead of raw 1-spp binary center visibility to eliminate canopy sparkle.
    float finalVis = (!hasHistory && leaf) ? nbMean : curVis;
    float nextAge = 1.0;
    float shadowReactive = 0.0;

    if (hasHistory) {
        float clampWeight = leaf ? 0.0 : smoothstep(2.0, 3.8, wSum);
        float visShift = abs(nbMean - prevVis);
        float shiftSigma = max(nbStd * 0.85 + spStd * 0.35, 0.08);
        float shadowMotion = (!leaf && wSum >= 2.2 && prevAge >= 1.5)
            ? smoothstep(1.15, 2.10, visShift / shiftSigma) * smoothstep(0.18, 0.42, visShift)
            : 0.0;

        float gamma = lerp(1.55, 0.45, shadowMotion);
        float margin = max(nbStd * gamma, 0.03);
        float lo = max(nbMin - 0.015, saturate(nbMean - margin));
        float hi = min(nbMax + 0.015, saturate(nbMean + margin));
        float clampedPrev = lerp(prevVis, clamp(prevVis, lo, hi), clampWeight);

        float effMaxAge = lerp(maxAge, 1.0, shadowMotion);
        nextAge = min(prevAge + 1.0, effMaxAge);
        float alpha = max(1.0 / max(nextAge, 1.0), shadowMotion);
        finalVis = saturate(lerp(clampedPrev, curVis, alpha));

        // Emit reactive mask ONLY on genuine coherent shadow motion, never on static Halton edges.
        shadowReactive = shadowMotion * smoothstep(0.12, 0.35, abs(finalVis - prevVis));
    }

    storeSigmaHistory(nextSigmaHistory, i, finalVis, nextAge, a.normalOct, curDepth, curTag);
    outSigmaVis[i] = packHalf2x16(float2(finalVis, shadowReactive));
}
