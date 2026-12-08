#define PIXEL_POSITION_MATERIAL
#include "materials/resolve.slang"

float3 shadePosition(uint pixel, float3 base, float3 pos, float3 normal, float3 V, float2 uv, Instance obj) {
    float s = uv.x;
    float u = uv.y;
    float detail = 1.0 - smoothstep(15.0, 95.0, length(surfaceCameraBuf[0].eye.xyz - pos));
    float eddy = sin(s * 0.63 + 6.0 * u) + 0.49 * cos(s * 0.91 - 9.0 * u);
    float wave = sin(s * 3.8 + 18.0 * u + 2.2 * eddy);
    float3 N = normalize(normal + detail * float3(0.036 * wave, 0.0, 0.042 * cos(s * 3.1 - 16.0 * u + eddy)));
    float3 R = reflect(-V, N);
    float fresnel = 0.06 + 0.80 * pow(1.0 - max(dot(N, V), 0.0), 4.0);
    float3 reflected = lerp(float3(0.15, 0.24, 0.19), float3(0.43, 0.64, 0.76), smoothstep(0.08, 0.53, R.y + 0.07 * eddy));
    float shelf = smoothstep(0.59, 0.98, abs(u));
    float sunVis = sampleSunShadowMask(pixel);
    float3 bed = lerp(base * (0.73 + 0.14 * eddy), float3(0.18, 0.235, 0.149), shelf * 0.79) * lerp(0.68, 1.0, sunVis);
    float glint = pow(max(0.0, dot(reflect(-normalize(float3(-0.42, 0.73, 0.55)), N), V)), 70.0) * sunVis;
    float streak = smoothstep(0.70, 1.0, wave) * smoothstep(0.79, 1.38, eddy) * (0.05 + 0.22 * shelf) * detail;
    return lerp(lerp(bed, reflected, fresnel) + float3(0.73, 0.74, 0.59) * glint, float3(0.76, 0.81, 0.69), streak);
}
