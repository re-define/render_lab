#pragma once

inline float3 surfaceLinear(float3 srgb) {
    float3 hi = pow((srgb + 0.055) / 1.055, float3(2.4));
    float3 lo = srgb / 12.92;
    return select(srgb <= float3(0.04045), lo, hi);
}

inline float3 surfaceF0(float3 base, float metal) {
    return lerp(float3(0.04), base, metal);
}

inline float schlickWeight(float cosine) {
    return pow(1.0 - saturate(cosine), 5.0);
}

inline float3 diffuseFresnel(float3 f0, float rough, float nv) {
    return f0 + (max(float3(1.0 - rough), f0) - f0) * schlickWeight(nv);
}
