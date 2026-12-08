#include "denoise/relax_common.slang"
#define RESTIR_CONFIG 1
#include "lighting/restir/restir_controls.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(2, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;

#ifdef RELAX_INDIRECT
[[vk::binding(3, 0)]] Texture2D<float4> inDiffVar;
[[vk::binding(4, 0)]] Texture2D<float4> inFastDiffAge;
[[vk::binding(5, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outDiffVar;
#else
[[vk::binding(3, 0)]] Texture2D<float4> inDiffVar;
[[vk::binding(4, 0)]] Texture2D<float4> inSpecVar;
[[vk::binding(5, 0)]] Texture2D<float4> inFastDiffAge;
[[vk::binding(6, 0)]] Texture2D<float4> inFastSpecAge;
[[vk::binding(7, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outDiffVar;
[[vk::binding(8, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outSpecVar;
#endif

// ============================================================================
// NRD ReLAX Pass 3: History Fix (Multi-Radius Spatial Reconstruction for Young Pixels)
//   - Converged pixels (`age >= 4`) pass straight through untouched.
//   - Disoccluded / cold-start pixels (`age < 4`) perform a sparse 3x3 bilateral
//     gather at adaptive stride `round(4 / age)` (4 -> 2 -> 1) with tight ±1
//     fallback, immediately eliminating disocclusion popping and crawl.
// ============================================================================

inline float4 fixChannel(
    uint2 xy,
    Surface a,
    float3 na,
    float roughA,
    bool leaf,
    bool isSpec,
    float age,
    float4 centerVal,
    Texture2D<float4> srcTex
) {
    if (age >= 4.0) return centerVal;

    int stride = max(int(round(4.0 / max(age, 1.0))), 1);
    float planeScale = (0.016 + 0.004 * a.point.w) * float(stride);
    float radialScale = (0.08 + 0.025 * a.point.w) * float(stride + 1);

    float3 sum = centerVal.rgb;
    float centerL = luma(centerVal.rgb);
    float sumL = centerL;
    float sumL2 = centerL * centerL;
    float wSum = 1.0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int2 p = int2(xy) + int2(dx, dy) * stride;
            if (!inScreen(p)) continue;
            uint j = indexAt(uint2(p));
            Surface b = surfaces[j];
            if (b.id == 0u) continue;
            SurfaceMaterial matB = surfaceMaterials[j];
            if (relaxIsLeaf(b, matB) != leaf) continue;
            float3 nb = surfaceNormal(b);
            float w = isSpec
                ? relaxSpecGeomWeight(a, b, na, nb, roughA, relaxRoughness(matB), leaf, planeScale, radialScale)
                : relaxDiffGeomWeight(a, b, na, nb, leaf, planeScale, radialScale, 28.0);
            if (w <= 1e-4) continue;
            float3 tap = relaxSanitize(srcTex.Load(int3(p, 0)).rgb);
            float tl = luma(tap);
#ifndef RELAX_INDIRECT
            // Protect shadow edges on floor pixels disoccluded behind walking characters.
            if (!isSpec) {
                float lumaScale = max(max(centerL, tl) * 0.45 + 0.06, 0.06);
                w *= exp(-abs(centerL - tl) / lumaScale);
            }
#endif
            sum += tap * w;
            sumL += tl * w;
            sumL2 += tl * tl * w;
            wSum += w;
        }
    }

    // If wide sparse taps mostly missed (thin objects or shadow edges), reinforce with ±1 neighbors.
    if (wSum < 2.2 && stride > 1) {
        float p1 = 0.016 + 0.004 * a.point.w;
        float r1 = 0.08 + 0.025 * a.point.w;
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
                float w = isSpec
                    ? relaxSpecGeomWeight(a, b, na, nb, roughA, relaxRoughness(matB), leaf, p1, r1)
                    : relaxDiffGeomWeight(a, b, na, nb, leaf, p1, r1, 28.0);
                if (w <= 1e-4) continue;
                float3 tap = relaxSanitize(srcTex.Load(int3(p, 0)).rgb);
                float tl = luma(tap);
#ifndef RELAX_INDIRECT
                if (!isSpec) {
                    float lumaScale = max(max(centerL, tl) * 0.45 + 0.06, 0.06);
                    w *= exp(-abs(centerL - tl) / lumaScale);
                }
#endif
                sum += tap * w;
                sumL += tl * w;
                sumL2 += tl * tl * w;
                wSum += w;
            }
        }
    }

    float invW = 1.0 / max(wSum, 1e-5);
    float3 fixedRgb = sum * invW;
    float meanL = sumL * invW;
    float spatialVar = max(sumL2 * invW - meanL * meanL, 0.0);
    float blend = saturate((4.0 - age) / 3.0);
    // Keep specular sharpness on mirror-smooth surfaces (`roughA < 0.08`).
    if (isSpec) blend *= saturate((roughA - 0.04) * 4.0);
    float3 outRgb = lerp(centerVal.rgb, fixedRgb, blend);
    float outVar = lerp(centerVal.a, max(spatialVar, centerVal.a), blend);
    return float4(relaxSanitize(outRgb), relaxSanitizeScalar(outVar));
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
#ifndef RELAX_INDIRECT
        outSpecVar[xy] = float4(0.0);
#endif
        return;
    }

    SurfaceMaterial matA = surfaceMaterials[i];
    bool leaf = relaxIsLeaf(a, matA);
    float3 na = surfaceNormal(a);
    float roughA = relaxRoughness(matA);
    bool isReference = (restirCfg.options.x == 3u);

    float4 diffVal = inDiffVar.Load(int3(int2(xy), 0));
    float diffAge = inFastDiffAge.Load(int3(int2(xy), 0)).a;
    outDiffVar[xy] = isReference
        ? diffVal
        : fixChannel(xy, a, na, roughA, leaf, false, diffAge, diffVal, inDiffVar);

#ifndef RELAX_INDIRECT
    float4 specVal = inSpecVar.Load(int3(int2(xy), 0));
    float specAge = inFastSpecAge.Load(int3(int2(xy), 0)).a;
    outSpecVar[xy] = isReference
        ? specVal
        : fixChannel(xy, a, na, roughA, leaf, true, specAge, specVal, inSpecVar);
#endif
}
