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
    float curLuma = luma(curDiff);
    float curSpecLuma = luma(curSpec);

    if (s.id == 0u) {
        outDiffVar[xy] = float4(0.0);
        outSpecAge[xy] = float4(0.0);
        outMoments[i] = float4(0.0);
        return;
    }

    bool doTemporal = restirCfg.controls.y > 1.5 && restirCfg.viewport.w != 0u && restirHistoryFrame().x != 0u;
    float3 outDiff = curDiff;
    float3 outSpec = curSpec;
    float m1 = curLuma;
    float m2 = curLuma * curLuma;
    float age = 1.0;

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
                    float3 prevDiff = sumDiff * invW;
                    float3 prevSpec = sumSpec * invW;
                    float3 prevMom = sumMom * invW;

                    // Compute local 3x3 neighborhood clamp to prevent ghosting on sudden light/shadow shifts.
                    float nMean = 0.0;
                    float nM2 = 0.0;
                    float nCount = 0.0;
                    float nSpecMax = curSpecLuma;
                    for (int ny = -1; ny <= 1; ++ny) {
                        for (int nx = -1; nx <= 1; ++nx) {
                            int2 np = int2(xy) + int2(nx, ny);
                            if (!inScreen(np)) continue;
                            uint j = indexAt(uint2(np));
                            if (surfaces[j].id == 0u) continue;
                            float l = max(raw[j].color.w, 0.0);
                            nMean += l;
                            nM2 += l * l;
                            nCount += 1.0;
                            nSpecMax = max(nSpecMax, luma(max(raw[j].moments.rgb, float3(0.0))));
                        }
                    }
                    nMean /= max(nCount, 1.0);
                    nM2 /= max(nCount, 1.0);
                    float nSigma = sqrt(max(nM2 - nMean * nMean, 0.0)) + 0.025;
                    float prevDiffLuma = luma(prevDiff);
                    float diffScale = min(1.0, (nMean + 4.0 * nSigma) / max(prevDiffLuma, 1e-5));

                    // Roughness-aware specular history clamp: glossy highlights react fast, rough spec accumulates longer.
                    float roughness = unpackHalf2x16(surfaceMaterials[i].albedoBRoughness).y;
                    float prevSpecLuma = luma(prevSpec);
                    float specCap = max(nSpecMax * 2.5 + 0.05, curSpecLuma * 2.0 + 0.05);
                    float specScale = min(1.0, specCap / max(prevSpecLuma, 1e-5));

                    age = min(prevMom.z + 1.0, 32.0);
                    float alphaColor = max(1.0 / age, 0.08);
                    float alphaMoments = max(1.0 / age, 0.20);
                    float alphaSpec = max(1.0 / age, lerp(0.28, 0.09, roughness));

                    outDiff = lerp(prevDiff * diffScale, curDiff, alphaColor);
                    outSpec = lerp(prevSpec * specScale, curSpec, alphaSpec);
                    m1 = lerp(prevMom.x * diffScale, curLuma, alphaMoments);
                    m2 = lerp(prevMom.y * diffScale * diffScale, curLuma * curLuma, alphaMoments);
                }
            }
        }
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
