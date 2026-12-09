#include "denoise/relax_common.slang"
#define RESTIR_CONFIG 1
#include "lighting/restir/restir_controls.slang"
#define SCENE_LIGHT_BINDING 3
#include "common/scene_lights.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(2, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;
[[vk::binding(4, 0)]] StructuredBuffer<float2> rawSunShadow;
[[vk::binding(5, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outSigmaSpatial;

// ============================================================================
// NRD SIGMA Pass 1: Physical Contact-Hardening Sun Shadow Spatial Filter
//   - Estimates physical penumbra size directly from closest-hit occluder distance:
//       penumbraWorld = minHitDist * sin(sunAngularRadius)
//       penumbraPx    = penumbraWorld / (viewZ * invFocalPx)
//   - Contact shadows (penumbraPx < 0.75 px) collapse to filter radius 0 (zero light leaking).
//   - Soft penumbras filter with a geometry-stopped 9-tap Golden-Angle Vogel disk rotated
//     by Interleaved Gradient Noise for artifact-free convergence in Pass 2.
//   - Output RGBA16F: (filteredVis, penumbraPx, meanVis3x3, stdVis3x3).
// ============================================================================

inline float sigmaGeomWeight(
    Surface a,
    Surface b,
    float3 na,
    float3 nb,
    bool leaf,
    float zA,
    float pixelWorld,
    float radiusPx
) {
    float3 delta = b.point.xyz - a.point.xyz;
    float span = max(radiusPx, 1.0);
    if (leaf) {
        float nd = abs(dot(na, nb));
        if (nd < 0.35) return 0.0;
        float radialTol = max(pixelWorld * span * 3.5, 0.08);
        float dist = length(delta) / radialTol;
        if (dist > 3.5) return 0.0;
        return pow(nd, 2.0) * exp(-dist);
    }
    float nd = dot(na, nb);
    if (nd < 0.80) return 0.0;
    float planeTol = max(pixelWorld * span * 1.45, 0.012);
    float planeErr = abs(dot(delta, na)) / planeTol;
    float zB = restirLinearViewZ(b.point.xyz);
    float zTol = max(pixelWorld * span * 3.5, 0.04);
    float zErr = abs(zA - zB) / zTol;
    if (planeErr > 3.5 || zErr > 4.0) return 0.0;
    return pow(nd, 32.0) * exp(-planeErr - 0.5 * zErr);
}

inline float sigmaIgn(float2 p) {
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    Surface a = surfaces[i];

    if (a.id == 0u || !restirSeparateSunSigma()) {
        outSigmaSpatial[xy] = float4(1.0, 0.0, 1.0, 0.0);
        return;
    }

    SurfaceMaterial matA = surfaceMaterials[i];
    bool leaf = relaxIsLeaf(a, matA);
    if (leaf) {
        outSigmaSpatial[xy] = float4(1.0, 0.0, 1.0, 0.0);
        return;
    }
    float3 na = surfaceNormal(a);
    float zA = restirLinearViewZ(a.point.xyz);
    float pixelWorld = max(zA * restirInvFocalPx(), 1e-4);

    SceneLight sun = sceneLightAt(uint(restirPrimarySunIndex()));
    float sunAngularSin = max(sun.directionRange.w, 0.0);

    float2 cRaw = rawSunShadow[i];
    float cVis = saturate(cRaw.x);
    float cHit = cRaw.y;

    // 1. 3x3 geometry-consistent blocker search + local visibility moments.
    float minHitDist = cHit >= 0.0 ? cHit : 1e20;
    bool hasBlocker = cHit >= 0.0;
    float sumV = cVis;
    float sumV2 = cVis * cVis;
    float wSum3 = 1.0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int2 p = int2(xy) + int2(dx, dy);
            if (!inScreen(p)) continue;
            uint j = indexAt(uint2(p));
            Surface b = surfaces[j];
            if (b.id == 0u) continue;
            if (relaxIsLeaf(b, surfaceMaterials[j]) != leaf) continue;
            float w = sigmaGeomWeight(a, b, na, surfaceNormal(b), leaf, zA, pixelWorld, 1.0);
            if (w <= 1e-4) continue;
            float2 tap = rawSunShadow[j];
            float tv = saturate(tap.x);
            sumV += tv * w;
            sumV2 += tv * tv * w;
            wSum3 += w;
            if (tap.y >= 0.0) {
                minHitDist = min(minHitDist, tap.y);
                hasBlocker = true;
            }
        }
    }

    // 2. If 3x3 found no blocker and the sun has non-zero angular radius, probe 4 stride-2
    //    diagonals ONLY for tall/distant blockers (penumbraPx >= 2.0) to catch soft outer fringes.
    if (!hasBlocker && sunAngularSin > 1e-4) {
        static const int2 diagOffsets[4] = { int2(-2, -2), int2(2, -2), int2(-2, 2), int2(2, 2) };
        for (int k = 0; k < 4; ++k) {
            int2 p = int2(xy) + diagOffsets[k];
            if (!inScreen(p)) continue;
            uint j = indexAt(uint2(p));
            Surface b = surfaces[j];
            if (b.id == 0u) continue;
            if (relaxIsLeaf(b, surfaceMaterials[j]) != leaf) continue;
            float w = sigmaGeomWeight(a, b, na, surfaceNormal(b), leaf, zA, pixelWorld, 2.5);
            if (w <= 1e-4) continue;
            float2 tap = rawSunShadow[j];
            if (tap.y >= 0.0) {
                float candPx = (tap.y * sunAngularSin) / pixelWorld;
                if (candPx >= 2.0) {
                    minHitDist = min(minHitDist, tap.y);
                    hasBlocker = true;
                }
            }
        }
    }

    float invW3 = 1.0 / max(wSum3, 1e-5);
    float meanVis3 = sumV * invW3;
    float stdVis3 = sqrt(max(sumV2 * invW3 - meanVis3 * meanVis3, 0.0));

    float penumbraPx = hasBlocker ? clamp((minHitDist * sunAngularSin) / pixelWorld, 0.0, 12.0) : 0.0;
    // Contact-hardening threshold: opaque surfaces collapse to radius 0 when penumbraPx < 0.75 px
    // (zero light leaking under boots/pillars); volumetric foliage cards use a gentle 1.35 px floor
    // so subpixel canopy self-shadowing never feeds raw 1-spp binary noise on disoccluded leaves.
    float filterRadius = leaf
        ? clamp(max(penumbraPx * 0.85, 1.35), 1.35, 9.0)
        : (penumbraPx < 0.75 ? 0.0 : clamp(penumbraPx * 0.85, 0.75, 9.0));

    float filteredVis = cVis;
    if (filterRadius > 0.0) {
        static const uint TAPS = 8u;
        static const float GOLDEN_ANGLE = 2.39996323;
        float phi0 = sigmaIgn(float2(xy)) * RTXDI_TAU;
        float vAcc = cVis;
        float wAcc = 1.0;

        for (uint k = 0u; k < TAPS; ++k) {
            float rNorm = sqrt((float(k) + 0.5) / float(TAPS));
            float rPx = rNorm * filterRadius;
            float theta = float(k) * GOLDEN_ANGLE + phi0;
            int2 p = int2(round(float2(xy) + float2(cos(theta), sin(theta)) * rPx));
            if (!inScreen(p)) continue;
            uint j = indexAt(uint2(p));
            Surface b = surfaces[j];
            if (b.id == 0u) continue;
            if (relaxIsLeaf(b, surfaceMaterials[j]) != leaf) continue;
            float gw = sigmaGeomWeight(a, b, na, surfaceNormal(b), leaf, zA, pixelWorld, filterRadius);
            if (gw <= 1e-4) continue;
            float kernelW = exp(-2.0 * rNorm * rNorm);
            float w = gw * kernelW;
            vAcc += saturate(rawSunShadow[j].x) * w;
            wAcc += w;
        }
        filteredVis = saturate(vAcc / max(wAcc, 1e-5));
    }

    outSigmaSpatial[xy] = float4(filteredVis, penumbraPx, meanVis3, stdVis3);
}
