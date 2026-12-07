#pragma once

// 32-byte std430 receiver. Octahedral encoding leaves a word for sky visibility.
// Thin two-sided foliage stores -(1 + visibility); all visibility item IDs stay intact.
struct Surface {
    float4 point;
    float2 normalOct;
    float sky;
    uint id;
};

inline float2 octSign(float2 v) {
    return select(v >= float2(0.0), float2(1.0), float2(-1.0));
}

inline float2 encodeSurfaceNormal(float3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    return n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * octSign(n.xy);
}

inline float3 surfaceNormal(Surface s) {
    float3 n = float3(s.normalOct, 1.0 - abs(s.normalOct.x) - abs(s.normalOct.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * octSign(n.xy);
    return normalize(n);
}

inline float receiverSky(float3 n, bool leaf, float foliageU) {
    return leaf && foliageU > 1.5 ? lerp(0.22, 1.0, saturate(foliageU - 2.0)) : 0.48 + 0.52 * max(n.y, 0.0);
}

inline Surface makeReceiver(float4 point, float3 n, uint id, bool leaf, float sky) {
    Surface s;
    s.point = point;
    s.normalOct = encodeSurfaceNormal(n);
    s.sky = leaf ? -1.0 - sky : sky;
    s.id = id;
    return s;
}

inline float skyVisibility(Surface s) {
    return s.sky < 0.0 ? -1.0 - s.sky : s.sky;
}

struct Reservoir {
    uint light;
    uint count;
    float sum;
    float target;
};

struct Radiance {
    float4 color;
    float4 moments; // RGB/mean, second moment/age/variance
};

// Compact std430 history, 64 bytes per pixel. Depth is device Z.
struct Previous {
    float3 normal;
    uint tag;
    Reservoir reservoir;
    float4 color;
    float3 moments;
    float depth;
};

inline float luma(float3 rgb) {
    return dot(rgb, float3(0.2126, 0.7152, 0.0722));
}

inline Reservoir emptyReservoir() {
    Reservoir r;
    r.light = 0u;
    r.count = 0u;
    r.sum = 0.0;
    r.target = 0.0;
    return r;
}

inline Radiance measure(float3 rgb) {
    float l = luma(rgb);
    Radiance r;
    r.color = float4(rgb, l);
    r.moments = float4(l * l, 1.0, l * l, 0.0);
    return r;
}

inline bool compatible(Surface a, Surface b, float radius) {
    if (a.id == 0u || a.id != b.id) return false;
    float3 delta = a.point.xyz - b.point.xyz;
    if (a.sky < 0.0 && b.sky < 0.0) {
        float r = radius * 2.0;
        return dot(delta, delta) < r * r;
    }
    if (dot(surfaceNormal(a), surfaceNormal(b)) < 0.93) return false;
    return abs(dot(delta, surfaceNormal(a))) < 0.035 + 0.003 * a.point.w && dot(delta, delta) < radius * radius;
}
