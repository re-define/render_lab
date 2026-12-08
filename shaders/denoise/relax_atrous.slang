#include "denoise/relax_common.slang"
#define RESTIR_CONFIG 1
#include "lighting/restir/restir_controls.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(2, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;

#ifdef RELAX_INDIRECT
[[vk::binding(3, 0)]] Texture2D<float4> inDiffVar;
[[vk::binding(4, 0)]] Texture2D<float4> inFastDiffAge;
[[vk::binding(5, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outDiffVar;
struct AtrousParams {
    [[vk::offset(24)]] int stride;
};
#else
[[vk::binding(3, 0)]] Texture2D<float4> inDiffVar;
[[vk::binding(4, 0)]] Texture2D<float4> inSpecVar;
[[vk::binding(5, 0)]] Texture2D<float4> inFastDiffAge;
[[vk::binding(6, 0)]] Texture2D<float4> inFastSpecAge;
[[vk::binding(7, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outDiffVar;
[[vk::binding(8, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outSpecVar;
struct AtrousParams {
    [[vk::offset(36)]] int stride;
};
#endif
[[vk::push_constant]] AtrousParams atrous;

// ============================================================================
// NRD ReLAX Pass 4: Variance-Guided Edge-Stopping À-Trous Wavelet Filter
//   - 3x3 Gaussian variance pre-filter prevents isolated variance pinholes.
//   - Continuous normal, plane, world-radius, roughness, and variance-guided
//     luminance edge-stopping preserves thin shadows and crisp reflections.
// ============================================================================

inline float prefilterVariance(uint2 xy, Texture2D<float4> tex) {
    static const float gauss[3] = { 0.5, 0.25, 0.25 };
    float vSum = 0.0;
    float wSum = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = int2(xy) + int2(dx, dy);
            if (!inScreen(p)) continue;
            float w = gauss[abs(dx)] * gauss[abs(dy)];
            vSum += max(tex.Load(int3(p, 0)).a, 0.0) * w;
            wSum += w;
        }
    }
    return vSum / max(wSum, 1e-5);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    Surface a = surfaces[i];

    float4 centerD = inDiffVar.Load(int3(int2(xy), 0));
#ifndef RELAX_INDIRECT
    float4 centerS = inSpecVar.Load(int3(int2(xy), 0));
#endif

    if (a.id == 0u) {
        outDiffVar[xy] = float4(0.0);
#ifndef RELAX_INDIRECT
        outSpecVar[xy] = float4(0.0);
#endif
        return;
    }

    static const float kernel[2] = { 0.5, 0.25 };
    SurfaceMaterial matA = surfaceMaterials[i];
    bool leaf = relaxIsLeaf(a, matA);
    float3 na = surfaceNormal(a);
    float roughA = relaxRoughness(matA);
    int stride = max(atrous.stride, 1);

    float diffAge = inFastDiffAge.Load(int3(int2(xy), 0)).a;
    float centerDL = luma(centerD.rgb);
    // Stride 1 runs a 3x3 Gaussian variance pre-filter; wider strides reuse the already-smoothed variance.
    float varD = stride == 1 ? prefilterVariance(xy, inDiffVar) : max(centerD.a, 0.0);
    bool splitSun = restirPrimarySunIndex() >= 0;
    float phiD =
#ifdef RELAX_INDIRECT
        2.6;
#else
        (stride >= 4 ? (splitSun ? 1.25 : 1.55) : (splitSun ? 1.85 : 2.15));
#endif
    float sigmaDiff = max(sqrt(varD) * phiD, centerDL * 0.08 + 0.018);
#ifdef RELAX_INDIRECT
    if (diffAge < 3.0) sigmaDiff = max(sigmaDiff, 0.35);
#else
    if (diffAge < 2.5) sigmaDiff = max(sigmaDiff, 0.14);
    // Keep wide À-trous strides from bleeding sunlit floor into narrow character shadows.
    if (stride >= 4) sigmaDiff = min(sigmaDiff, centerDL * (splitSun ? 0.65 : 1.15) + (splitSun ? 0.06 : 0.12));
#endif

    float planeScale = (0.013 + 0.0028 * a.point.w) * float(stride);
    float radialScale = (0.08 + 0.024 * a.point.w) * float(stride + 1);

    float w0 = kernel[0] * kernel[0];
    float3 sumD = centerD.rgb * w0;
    float totD = w0;
    float sumVarD = w0 * w0 * max(centerD.a, 0.0);

#ifndef RELAX_INDIRECT
    float specAge = inFastSpecAge.Load(int3(int2(xy), 0)).a;
    float centerSL = luma(centerS.rgb);
    float varS = stride == 1 ? prefilterVariance(xy, inSpecVar) : max(centerS.a, 0.0);
    float sigmaSpec = max(sqrt(varS) * (splitSun ? 2.1 : 3.0), centerSL * 0.22 + 0.02);
    if (specAge < 3.5) sigmaSpec = max(sigmaSpec, splitSun ? 0.18 : 0.38);
    if (stride >= 4) sigmaSpec = min(sigmaSpec, centerSL * (splitSun ? 0.70 : 1.25) + (splitSun ? 0.04 : 0.10));
    // Adaptive specular footprint: mirror surfaces skip wide strides so highlights stay razor sharp.
    bool filterSpec = !leaf && (roughA > 0.05 || stride <= 2) && (roughA > 0.14 || stride <= 4);

    float3 sumS = centerS.rgb * w0;
    float totS = w0;
    float sumVarS = w0 * w0 * max(centerS.a, 0.0);
#endif

    // Authentic NVIDIA NRD ReLAX 3x3 (9-tap) À-trous kernel: cuts scattered L2 memory bandwidth
    // by ~2.8x vs 5x5 while spanning the full multi-scale footprint across strides [1, 2, 4, 8, 16].
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            if (x == 0 && y == 0) continue;
            int2 p = int2(xy) + int2(x, y) * stride;
            if (!inScreen(p)) continue;
            uint j = indexAt(uint2(p));
            Surface b = surfaces[j];
            if (b.id == 0u) continue;
            SurfaceMaterial matB = surfaceMaterials[j];
            if (relaxIsLeaf(b, matB) != leaf) continue;

            float3 nb = surfaceNormal(b);
            float kw = kernel[abs(x)] * kernel[abs(y)];

            float gDiff = relaxDiffGeomWeight(a, b, na, nb, leaf, planeScale, radialScale, 28.0);
            if (gDiff > 1e-5) {
                float4 tapD = inDiffVar.Load(int3(p, 0));
                float lwD = abs(centerDL - luma(tapD.rgb)) / (sigmaDiff + 1e-4);
                float wd = kw * gDiff * exp(-lwD);
                sumD += tapD.rgb * wd;
                sumVarD += wd * wd * max(tapD.a, 0.0);
                totD += wd;
            }

#ifndef RELAX_INDIRECT
            if (filterSpec) {
                float roughB = relaxRoughness(matB);
                float gSpec = relaxSpecGeomWeight(a, b, na, nb, roughA, roughB, leaf, planeScale, radialScale);
                if (gSpec > 1e-5) {
                    float4 tapS = inSpecVar.Load(int3(p, 0));
                    float tapSL = luma(tapS.rgb);
                    float localSpecSigma = max(sigmaSpec, min(centerSL, tapSL) * 0.22);
                    float lwS = abs(centerSL - tapSL) / (localSpecSigma + 1e-4);
                    float ws = kw * gSpec * exp(-lwS);
                    sumS += tapS.rgb * ws;
                    sumVarS += ws * ws * max(tapS.a, 0.0);
                    totS += ws;
                }
            }
#endif
        }
    }

    float3 outD = relaxSanitize(sumD / max(totD, 1e-5));
    float outVD = relaxSanitizeScalar(sumVarD / max(totD * totD, 1e-10));
    outDiffVar[xy] = float4(outD, outVD);

#ifndef RELAX_INDIRECT
    float3 outS = relaxSanitize(sumS / max(totS, 1e-5));
    float outVS = relaxSanitizeScalar(sumVarS / max(totS * totS, 1e-10));
    outSpecVar[xy] = float4(outS, outVS);
#endif
}
