#include "common/math.slang"

// Screen-space anti-aliased 3D debug gizmo overlay for Motion Gym:
// draws Motion Warping targets/arcs, obstacle probe rays, velocity vectors, and capsule bounds.

struct DebugSegment {
    float4 p0p1;  // xy = p0, zw = p1 in display pixels
    uint colorRgba;
    float width;
    float2 pad;
};

struct DebugMarker {
    float2 pos;
    float radius;
    uint colorRgba;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> pixels;
[[vk::binding(1, 0)]] StructuredBuffer<DebugSegment> segments;
[[vk::binding(2, 0)]] StructuredBuffer<DebugMarker> markers;

// 3 bindings -> 12 bytes of RDG descriptor indices precede push payload.
struct Params {
    [[vk::offset(12)]] uint width;
    [[vk::offset(16)]] uint height;
    [[vk::offset(20)]] uint segmentCount;
    [[vk::offset(24)]] uint markerCount;
};
[[vk::push_constant]] Params p;

inline float segmentDistance(float2 px, float2 a, float2 b) {
    float2 ab = b - a;
    float denom = max(dot(ab, ab), 1e-6);
    float t = clamp(dot(px - a, ab) / denom, 0.0, 1.0);
    return length(px - (a + t * ab));
}

inline float4 unpackRgba(uint c) {
    return float4(
        float((c >> 0u) & 0xFFu),
        float((c >> 8u) & 0xFFu),
        float((c >> 16u) & 0xFFu),
        float((c >> 24u) & 0xFFu)
    ) / 255.0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= p.width || tid.y >= p.height) return;
    float2 px = float2(tid.xy) + 0.5;

    float bestDist = 1e6;
    float4 bestCol = float4(0.0);

    for (uint i = 0u; i < p.segmentCount; ++i) {
        DebugSegment s = segments[i];
        float2 a = s.p0p1.xy;
        float2 b = s.p0p1.zw;
        float2 lo = min(a, b) - (s.width + 2.5);
        float2 hi = max(a, b) + (s.width + 2.5);
        if (any(px < lo) || any(px > hi)) continue;
        float d = segmentDistance(px, a, b) - s.width;
        if (d < bestDist) {
            bestDist = d;
            bestCol = unpackRgba(s.colorRgba);
        }
    }

    for (uint i = 0u; i < p.markerCount; ++i) {
        DebugMarker m = markers[i];
        float2 delta = px - m.pos;
        float r = length(delta);
        if (r > m.radius + 3.0) continue;
        // Crisp ring + center dot for warp targets.
        float ring = abs(r - m.radius) - 1.4;
        float dotD = r - 2.4;
        float d = min(ring, dotD);
        if (d < bestDist) {
            bestDist = d;
            bestCol = unpackRgba(m.colorRgba);
        }
    }

    if (bestDist >= 2.2) return;
    uint idx = tid.y * p.width + tid.x;
    float4 bg = unpackUnorm4x8(pixels[idx]);
    float outlineMask = (1.0 - smoothstep(0.6, 2.0, bestDist)) * bestCol.a;
    float fillMask = (1.0 - smoothstep(-0.6, 0.6, bestDist)) * bestCol.a;
    float4 outline = float4(0.06, 0.09, 0.14, 1.0);
    float4 col = lerp(bg, outline.bgra, outlineMask * 0.85);
    col = lerp(col, bestCol.bgra, fillMask);
    pixels[idx] = packUnorm4x8(col);
}
