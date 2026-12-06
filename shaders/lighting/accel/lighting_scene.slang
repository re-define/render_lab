#pragma once

struct Triangle {
    float4 point[3];
    float4 normal[3];
    float4 color;
    uint4 material;
};

struct RayNode {
    float3 low;
    uint first;
    float3 high;
    uint count;
};

static const float TAU = 6.28318531;

inline uint hash(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    return x ^ (x >> 16u);
}

inline float random(inout uint seed) {
    seed = hash(seed);
    return float(seed >> 8u) * (1.0 / 16777216.0);
}

inline float2 disk(int i, int count, float angle) {
    float a = float(i) * 2.39996323 + angle;
    return sqrt((float(i) + 0.5) / float(count)) * float2(cos(a), sin(a));
}

inline float3 cosineDirection(float3 n, inout uint seed) {
    float r = sqrt(random(seed));
    float a = TAU * random(seed);
    float3 tangent = normalize(cross(abs(n.y) < 0.98 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), n));
    return r * (cos(a) * tangent + sin(a) * cross(n, tangent)) + sqrt(1.0 - r * r) * n;
}

inline float3 triangleNormal(Triangle t, float2 uv) {
    float3 n = t.normal[0].xyz * (1.0 - uv.x - uv.y) + t.normal[1].xyz * uv.x + t.normal[2].xyz * uv.y;
    return normalize(dot(n, n) > 1e-10 ? n : cross(t.point[1].xyz - t.point[0].xyz, t.point[2].xyz - t.point[0].xyz));
}

inline float2 triangleUV(Triangle t, float2 bary) {
    float3 b = float3(1.0 - bary.x - bary.y, bary);
    return float2(
        dot(b, float3(t.point[0].w, t.point[1].w, t.point[2].w)),
        dot(b, float3(t.normal[0].w, t.normal[1].w, t.normal[2].w))
    );
}
