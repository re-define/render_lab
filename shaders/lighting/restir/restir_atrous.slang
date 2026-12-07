#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 1
#include "lighting/restir/restir_controls.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(2, 0)]] StructuredBuffer<Radiance> inputLight;
[[vk::binding(3, 0)]] RWStructuredBuffer<Radiance> outputLight;

struct WaveletParams {
    [[vk::offset(16)]] int stride;
};
[[vk::push_constant]] WaveletParams wavelet;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    Surface a = surfaces[i];
    Radiance center = inputLight[i];
    if (a.id == 0u) {
        outputLight[i] = center;
        return;
    }
    float4 sum = float4(0.0);
    float total = 0.0;
    float variance = 0.0;
    static const float kernel[3] = { 0.375, 0.25, 0.0625 };
    float sigma = max(sqrt(center.moments.z), center.color.w * 0.09 + 0.026);
    if (center.moments.y <= 1.0) sigma = max(sigma, 0.38);
    bool leaf = a.sky < 0.0;
    float3 na = surfaceNormal(a);
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            int2 p = int2(xy) + int2(x, y) * wavelet.stride;
            if (!inScreen(p)) continue;
            uint j = indexAt(uint2(p));
            Surface b = surfaces[j];
            if (!compatible(a, b, 0.03 + 0.014 * a.point.w * float(wavelet.stride + 1))) continue;
            Radiance tap = inputLight[j];
            float3 nb = surfaceNormal(b);
            float lw = abs(center.color.w - tap.color.w) / (3.5 * sigma + sqrt(tap.moments.z));
            float geomWeight;
            if (leaf) {
                float radial = length(b.point.xyz - a.point.xyz) / (0.08 + 0.02 * a.point.w * float(wavelet.stride + 1));
                float nWeight = pow(max(abs(dot(na, nb)), 0.25), 2.0);
                geomWeight = nWeight * exp(-radial - lw);
            } else {
                float dw = abs(dot(b.point.xyz - a.point.xyz, na)) / (0.015 + 0.003 * a.point.w);
                geomWeight = pow(max(dot(na, nb), 0.0), 24.0) * exp(-dw - lw);
            }
            float weight = kernel[abs(x)] * kernel[abs(y)] * geomWeight;
            sum += tap.color * weight;
            variance += weight * weight * tap.moments.z;
            total += weight;
        }
    }
    center.color = sum / max(total, 1e-5);
    center.moments.z = variance / max(total * total, 1e-10);
    outputLight[i] = center;
}
