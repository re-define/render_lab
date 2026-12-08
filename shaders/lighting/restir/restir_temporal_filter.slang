#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 1
#define RESTIR_HISTORY 2
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"
#include "common/motion.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(3, 0)]] StructuredBuffer<Radiance> raw;
[[vk::binding(4, 0)]] StructuredBuffer<MotionSample> motion;
[[vk::binding(5, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;
[[vk::binding(6, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outDiffVar;
[[vk::binding(7, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outSpecAge;
[[vk::binding(8, 0)]] RWStructuredBuffer<float4> outMoments;

inline float computeSpatialVariance(uint2 xy, Surface s, out float meanLuma) {
    float3 na = surfaceNormal(s);
    float sum1 = 0.0;
    float sum2 = 0.0;
    float wSum = 0.0;
    bool leaf = s.sky < 0.0;
    float radius = 0.07 + 0.025 * s.point.w;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int2 p = int2(xy) + int2(dx, dy);
            if (!inScreen(p)) continue;
            uint j = indexAt(uint2(p));
            Surface b = surfaces[j];
            if (b.id == 0u || (b.sky < 0.0) != leaf) continue;
            float3 delta = b.point.xyz - s.point.xyz;
            float w = 1.0;
            if (leaf) {
                if (dot(delta, delta) > 4.0 * radius * radius) continue;
            } else {
                float nd = dot(na, surfaceNormal(b));
                if (nd < 0.88) continue;
                float plane = abs(dot(delta, na));
                if (plane > 0.045 + 0.005 * s.point.w || dot(delta, delta) > radius * radius) continue;
                w = pow(nd, 8.0);
            }
            float l = max(raw[j].color.w, 0.0);
            sum1 += l * w;
            sum2 += l * l * w;
            wSum += w;
        }
    }
    meanLuma = wSum > 0.0 ? (sum1 / wSum) : max(raw[indexAt(xy)].color.w, 0.0);
    float m2 = wSum > 0.0 ? (sum2 / wSum) : (meanLuma * meanLuma);
    return max(m2 - meanLuma * meanLuma, 0.0);
}

// Geometry-aware 3x3 incoming firefly suppression (preserves RGB hue while capping isolated
// 1-spp Monte Carlo outliers without ever cutting down converged temporal history).
inline void suppressIncomingFireflies(
    uint2 xy,
    Surface s,
    bool hasHistory,
    float prevDiffLuma,
    float prevSpecLuma,
    inout float3 curDiff,
    inout float3 curSpec
) {
    float3 N = surfaceNormal(s);
    bool leaf = s.sky < 0.0;
    float diffSum = 0.0;
    float diffM2 = 0.0;
    float specSum = 0.0;
    float specM2 = 0.0;
    float diffMax1 = 0.0;
    float diffMax2 = 0.0;
    float specMax1 = 0.0;
    float specMax2 = 0.0;
    float count = 0.0;

    for (int ny = -1; ny <= 1; ++ny) {
        for (int nx = -1; nx <= 1; ++nx) {
            if (nx == 0 && ny == 0) continue;
            int2 np = int2(xy) + int2(nx, ny);
            if (!inScreen(np)) continue;
            uint j = indexAt(uint2(np));
            Surface b = surfaces[j];
            if (b.id == 0u || (b.sky < 0.0) != leaf) continue;
            if (!leaf && dot(N, surfaceNormal(b)) < 0.85) continue;
            float dl = max(raw[j].color.w, 0.0);
            float sl = luma(max(raw[j].moments.rgb, float3(0.0)));
            diffSum += dl;
            diffM2 += dl * dl;
            specSum += sl;
            specM2 += sl * sl;
            if (dl >= diffMax1) {
                diffMax2 = diffMax1;
                diffMax1 = dl;
            } else if (dl > diffMax2) {
                diffMax2 = dl;
            }
            if (sl >= specMax1) {
                specMax2 = specMax1;
                specMax1 = sl;
            } else if (sl > specMax2) {
                specMax2 = sl;
            }
            count += 1.0;
        }
    }

    if (count < 3.0) return;

    float dMean = diffSum / count;
    float dStd = sqrt(max(diffM2 / count - dMean * dMean, 0.0));
    float dCeiling = max(max(dMean + 3.5 * dStd, diffMax2 * 2.5), hasHistory ? prevDiffLuma * 3.0 : 0.0) + 0.35;
    float curDL = luma(curDiff);
    if (curDL > dCeiling && curDL > 1e-5) {
        curDiff *= dCeiling / curDL;
    }

    float sMean = specSum / count;
    float sStd = sqrt(max(specM2 / count - sMean * sMean, 0.0));
    float sCeiling = max(max(sMean + 4.0 * sStd, specMax2 * 3.0), hasHistory ? prevSpecLuma * 3.5 : 0.0) + 0.50;
    float curSL = luma(curSpec);
    if (curSL > sCeiling && curSL > 1e-5) {
        curSpec *= sCeiling / curSL;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    Surface s = surfaces[i];
    Radiance cur = raw[i];
    float3 curDiff = clamp(max(cur.color.rgb, float3(0.0)), float3(0.0), float3(65000.0));
    float3 curSpec = clamp(max(cur.moments.rgb, float3(0.0)), float3(0.0), float3(65000.0));

    if (s.id == 0u) {
        outDiffVar[xy] = float4(0.0);
        outSpecAge[xy] = float4(0.0);
        outMoments[i] = float4(0.0);
        return;
    }

    bool doTemporal = restirCfg.controls.y > 1.5 && restirCfg.viewport.w != 0u && restirHistoryFrame().x != 0u;
    bool hasHistory = false;
    float3 prevDiff = float3(0.0);
    float3 prevSpec = float3(0.0);
    float3 prevMom = float3(0.0);

    if (doTemporal) {
        MotionSample ms = motion[i];
        if (ms.previousTag != 0u && ms.previousDepth >= 0.0) {
            float2 oldPos = float2(xy) + ms.offset + restirCfg.reprojection.xy;
            if (all(oldPos >= float2(-0.5)) && all(oldPos < float2(screenSize) - 0.5)) {
                int2 base = int2(floor(oldPos));
                float2 f = frac(oldPos);
                float3 N = surfaceNormal(s);
                bool leaf = s.sky < 0.0;
                float minDot = leaf ? 0.50 : 0.90;
                float depthTol = max(2e-6, (leaf ? 0.08 : 0.035) * ms.previousDepth);

                float3 sumDiff = float3(0.0);
                float3 sumSpec = float3(0.0);
                float3 sumMom = float3(0.0);
                float wTotal = 0.0;

                // True SVGF 2.0 2x2 bilinear history reprojection.
                for (int dy = 0; dy <= 1; ++dy) {
                    for (int dx = 0; dx <= 1; ++dx) {
                        int2 p = base + int2(dx, dy);
                        if (!inScreen(p)) continue;
                        PreviousHistory prev = loadPrevious(indexAt(uint2(p)));
                        if (prev.tag != ms.previousTag) continue;
                        if (dot(prev.normal, N) < minDot) continue;
                        if (abs(prev.depth - ms.previousDepth) > depthTol) continue;
                        float bw = (dx == 0 ? 1.0 - f.x : f.x) * (dy == 0 ? 1.0 - f.y : f.y);
                        bw = max(bw, 1e-4);
                        sumDiff += prev.diffColor.rgb * bw;
                        sumSpec += prev.specColor.rgb * bw;
                        sumMom += prev.moments * bw;
                        wTotal += bw;
                    }
                }

                if (wTotal > 1e-5) {
                    float invW = 1.0 / wTotal;
                    prevDiff = sumDiff * invW;
                    prevSpec = sumSpec * invW;
                    prevMom = sumMom * invW;
                    hasHistory = true;
                }
            }
        }
    }

    // Clamp isolated 1-spp firefly spikes on incoming samples before temporal blending.
    // (Skip firefly clamp on deterministic Reference mode so ground truth stays exact.)
    if (restirCfg.options.x != 3u) {
        suppressIncomingFireflies(xy, s, hasHistory, luma(prevDiff), luma(prevSpec), curDiff, curSpec);
    }

    float curLuma = luma(curDiff);
    float3 outDiff = curDiff;
    float3 outSpec = curSpec;
    float m1 = curLuma;
    float m2 = curLuma * curLuma;
    float age = 1.0;

    if (hasHistory) {
        float roughness = unpackHalf2x16(surfaceMaterials[i].albedoBRoughness).y;
        age = min(prevMom.z + 1.0, 32.0);

        // NRD-inspired fast-vs-slow moment anti-lag:
        // Never chop converged history using 1-spp raw noise! Instead compare the faster multi-frame
        // moment mean (`prevMom.x`) against the slow accumulated history (`prevDiffLuma`) to
        // smoothly boost reactivity ONLY during genuine sustained light/shadow transitions.
        float prevDiffLuma = luma(prevDiff);
        float fastDivergence = abs(prevMom.x - prevDiffLuma) / max(max(prevDiffLuma, prevMom.x), 0.12);
        float antiLag = smoothstep(0.35, 1.10, fastDivergence);

        float alphaColor = max(1.0 / age, lerp(0.05, 0.24, antiLag));
        float alphaMoments = max(1.0 / age, lerp(0.14, 0.30, antiLag));
        float alphaSpec = max(1.0 / age, lerp(lerp(0.14, 0.06, roughness), 0.28, antiLag));

        outDiff = lerp(prevDiff, curDiff, alphaColor);
        outSpec = lerp(prevSpec, curSpec, alphaSpec);
        m1 = lerp(prevMom.x, curLuma, alphaMoments);
        m2 = lerp(prevMom.y, curLuma * curLuma, alphaMoments);
    }

    float variance;
    if (age < 4.0) {
        // SVGF 2.0 spatial variance estimation on disoccluded / young pixels (< 4 frames).
        float spatialMean;
        float spatialVar = computeSpatialVariance(xy, s, spatialMean);
        float temporalVar = max(m2 - m1 * m1, 0.0);
        variance = lerp(spatialVar, temporalVar, (age - 1.0) / 3.0);
    } else {
        variance = max(m2 - m1 * m1, 0.0);
    }

    outDiffVar[xy] = float4(clamp(outDiff, float3(0.0), float3(65000.0)), clamp(variance, 0.0, 65000.0));
    outSpecAge[xy] = float4(clamp(outSpec, float3(0.0), float3(65000.0)), age);
    outMoments[i] = float4(m1, m2, age, 0.0);
}
