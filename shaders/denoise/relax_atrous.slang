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
#ifdef RELAX_INDIRECT
    float phiD = 2.6;
    float sigmaDiff = max(sqrt(varD) * phiD, centerDL * 0.08 + 0.018);
    if (diffAge < 3.0) sigmaDiff = max(sigmaDiff, 0.35);
    float planeScale = (0.013 + 0.0028 * a.point.w) * float(stride);
    float radialScale = (0.08 + 0.024 * a.point.w) * float(stride + 1);
#else
    // Standard perceptual-space À-trous edge-stopping on pure local lights (primary directional sun
    // is denoised separately by NRD SIGMA, eliminating sun-vs-local compromises and stride hacks).
    float centerDP = relaxPerceptualLuma(centerDL);
    float dDenom = 1.0 + max(centerDL, 0.0);
    float phiD = 2.15;
    float sigmaDiffP = max((sqrt(varD) / (dDenom * dDenom)) * phiD, centerDP * 0.12 + 0.025);
    if (diffAge < 2.5) sigmaDiffP = max(sigmaDiffP, 0.18);
    float pixelWorld = max(restirLinearViewZ(a.point.xyz) * restirInvFocalPx(), 1e-4);
    float planeScale = max(pixelWorld * float(stride) * 1.4, 0.012);
    // Volumetric foliage canopies span 3D depth across adjacent pixels; keep opaque surfaces tight.
    float radialScale = leaf
        ? max(pixelWorld * float(stride + 1) * 10.0, 0.14)
        : max(pixelWorld * float(stride + 1) * 3.8, 0.06);
#endif

    float w0 = kernel[0] * kernel[0];
    float3 sumD = centerD.rgb * w0;
    float totD = w0;
    float sumVarD = w0 * w0 * max(centerD.a, 0.0);

#ifndef RELAX_INDIRECT
    float specAge = inFastSpecAge.Load(int3(int2(xy), 0)).a;
    float centerSL = luma(centerS.rgb);
    float centerSP = relaxPerceptualLuma(centerSL);
    float varS = stride == 1 ? prefilterVariance(xy, inSpecVar) : max(centerS.a, 0.0);
    float stdS = sqrt(varS);
    // Adaptive specular footprint: mirror surfaces skip wide strides so highlights stay razor sharp.
    bool filterSpec = !leaf && (roughA > 0.05 || stride <= 2) && (roughA > 0.14 || stride <= 4);

    float3 sumS = centerS.rgb * w0;
    float totS = w0;
    float sumVarS = w0 * w0 * max(centerS.a, 0.0);
#endif

    // Authentic NVIDIA NRD ReLAX 3x3 (9-tap) À-trous kernel: cuts scattered L2 memory bandwidth
    // by ~2.8x vs 5x5 while spanning the full multi-scale footprint across strides [1, 2, 4, 8].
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
#ifdef RELAX_INDIRECT
                float lwD = abs(centerDL - luma(tapD.rgb)) / (sigmaDiff + 1e-4);
#else
                float tapDP = relaxPerceptualLuma(luma(tapD.rgb));
                float lwD = abs(centerDP - tapDP) / (sigmaDiffP + 1e-4);
#endif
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
                    float tapSP = relaxPerceptualLuma(tapSL);
                    float sDenom = 1.0 + min(centerSL, tapSL);
                    float localSpecSigmaP = max((stdS / (sDenom * sDenom)) * 2.4, min(centerSP, tapSP) * 0.22 + 0.025);
                    if (specAge < 3.5) localSpecSigmaP = max(localSpecSigmaP, 0.22);
                    float lwS = abs(centerSP - tapSP) / (localSpecSigmaP + 1e-4);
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
