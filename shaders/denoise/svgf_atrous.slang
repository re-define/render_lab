#include "lighting/restir/restir_types.slang"
#include "lighting/restir/restir_math.slang"
#define RESTIR_CONFIG 1
#include "lighting/restir/restir_controls.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(2, 0)]] StructuredBuffer<SurfaceMaterial> surfaceMaterials;
[[vk::binding(3, 0)]] Texture2D<float4> inDiffVar;
[[vk::binding(4, 0)]] Texture2D<float4> inSpecAge;

#ifdef FINAL_PACK
[[vk::binding(5, 0)]] RWStructuredBuffer<Radiance> outputLight;
struct WaveletParams {
    [[vk::offset(24)]] int stride;
};
#else
[[vk::binding(5, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outDiffVar;
[[vk::binding(6, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> outSpecAge;
struct WaveletParams {
    [[vk::offset(28)]] int stride;
};
#endif
[[vk::push_constant]] WaveletParams wavelet;

// SVGF 2.0 3x3 Gaussian variance prefilter (Schied et al. 2017) prevents variance pinholes.
inline float filteredCenterVariance(uint2 xy) {
    static const float gauss[3] = { 0.5, 0.25, 0.25 };
    float vSum = 0.0;
    float wSum = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 p = int2(xy) + int2(dx, dy);
            if (!inScreen(p)) continue;
            float w = gauss[abs(dx)] * gauss[abs(dy)];
            vSum += max(inDiffVar.Load(int3(p, 0)).a, 0.0) * w;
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
    float4 centerDV = inDiffVar.Load(int3(int2(xy), 0));
    float4 centerSA = inSpecAge.Load(int3(int2(xy), 0));

    if (a.id == 0u) {
#ifdef FINAL_PACK
        Radiance empty;
        empty.color = float4(0.0);
        empty.moments = float4(0.0);
        outputLight[i] = empty;
#else
        outDiffVar[xy] = float4(0.0);
        outSpecAge[xy] = float4(0.0);
#endif
        return;
    }

    static const float kernel[3] = { 0.375, 0.25, 0.0625 };
    float centerDiffLuma = luma(centerDV.rgb);
    float centerSpecLuma = luma(centerSA.rgb);
    float age = centerSA.a;
    float varC = filteredCenterVariance(xy);
    float sigmaDiff = max(sqrt(varC), centerDiffLuma * 0.06 + 0.015);
    if (age <= 1.5) sigmaDiff = max(sigmaDiff, 0.32);

    bool leaf = a.sky < 0.0;
    float3 na = surfaceNormal(a);
    float roughnessA = unpackHalf2x16(surfaceMaterials[i].albedoBRoughness).y;
    float specNormalPow = lerp(96.0, 16.0, roughnessA);
    float sigmaSpec = max(max(sqrt(varC) * 1.25, centerSpecLuma * 0.35 + 0.05), age <= 3.5 ? 0.35 : 0.06);
    float planeScale = (0.014 + 0.003 * a.point.w) * float(max(wavelet.stride, 1));
    float leafRadius = 0.08 + 0.02 * a.point.w * float(wavelet.stride + 1);

    float3 sumDiff = centerDV.rgb * (kernel[0] * kernel[0]);
    float totalDiff = kernel[0] * kernel[0];
    float sumVar = (kernel[0] * kernel[0]) * (kernel[0] * kernel[0]) * max(centerDV.a, 0.0);

    float3 sumSpec = centerSA.rgb * (kernel[0] * kernel[0]);
    float totalSpec = kernel[0] * kernel[0];

    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            if (x == 0 && y == 0) continue;
            int2 p = int2(xy) + int2(x, y) * wavelet.stride;
            if (!inScreen(p)) continue;
            uint j = indexAt(uint2(p));
            Surface b = surfaces[j];
            if (b.id == 0u || (b.sky < 0.0) != leaf) continue;

            float3 delta = b.point.xyz - a.point.xyz;
            float3 nb = surfaceNormal(b);
            float4 tapDV = inDiffVar.Load(int3(p, 0));
            float4 tapSA = inSpecAge.Load(int3(p, 0));
            float kw = kernel[abs(x)] * kernel[abs(y)];

            // Continuous SVGF 2.0 geometry edge-stopping (no hard a.id != b.id seam!).
            float diffGeom;
            float specGeom;
            if (leaf) {
                float radial = length(delta) / leafRadius;
                if (radial > 3.5) continue;
                float nW = pow(max(abs(dot(na, nb)), 0.25), 2.0);
                diffGeom = nW * exp(-radial);
                specGeom = 0.0;
            } else {
                float nd = max(dot(na, nb), 0.0);
                if (nd < 0.5) continue;
                float dw = abs(dot(delta, na)) / max(planeScale, 1e-4);
                float distW = length(delta) / max(0.08 + 0.025 * a.point.w * float(wavelet.stride + 1), 1e-4);
                if (dw > 6.0 || distW > 6.0) continue;
                float expGeom = exp(-dw - 0.35 * distW);
                diffGeom = pow(nd, 24.0) * expGeom;
                float roughnessB = unpackHalf2x16(surfaceMaterials[j].albedoBRoughness).y;
                float roughW = exp(-abs(roughnessA - roughnessB) * 6.0);
                specGeom = pow(nd, specNormalPow) * expGeom * roughW;
            }

            // Diffuse luminance edge-stopping (center-filtered variance only — zero firefly leak!).
            float lwDiff = abs(centerDiffLuma - luma(tapDV.rgb)) / (4.0 * sigmaDiff + 1e-4);
            float wDiff = kw * diffGeom * exp(-lwDiff);
            sumDiff += tapDV.rgb * wDiff;
            sumVar += wDiff * wDiff * max(tapDV.a, 0.0);
            totalDiff += wDiff;

            // Roughness-guided specular filtering (keeps crisp mirror edges while smoothing glossy noise).
            if (specGeom > 1e-5 && (roughnessA > 0.06 || wavelet.stride <= 4)) {
                float tapSpecLuma = luma(tapSA.rgb);
                float localSpecSigma = max(sigmaSpec, tapSpecLuma * 0.22);
                float lwSpec = abs(centerSpecLuma - tapSpecLuma) / (3.5 * localSpecSigma + 1e-4);
                float wSpec = kw * specGeom * exp(-lwSpec);
                sumSpec += tapSA.rgb * wSpec;
                totalSpec += wSpec;
            }
        }
    }

    float3 outDiff = clamp(sumDiff / max(totalDiff, 1e-5), float3(0.0), float3(65000.0));
    float outVar = clamp(sumVar / max(totalDiff * totalDiff, 1e-10), 0.0, 65000.0);
    float3 outSpec = clamp(sumSpec / max(totalSpec, 1e-5), float3(0.0), float3(65000.0));

#ifdef FINAL_PACK
    Radiance packed;
    packed.color = float4(outDiff, luma(outDiff));
    packed.moments = float4(outSpec, outVar);
    outputLight[i] = packed;
#else
    outDiffVar[xy] = float4(outDiff, outVar);
    outSpecAge[xy] = float4(outSpec, age);
#endif
}
