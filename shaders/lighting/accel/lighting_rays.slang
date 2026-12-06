#pragma once
#include "lighting/accel/lighting_scene.slang"

[[vk::binding(LIGHTING_NODES, 0)]] StructuredBuffer<RayNode> nodes;
[[vk::binding(LIGHTING_TRIANGLES, 0)]] StructuredBuffer<Triangle> triangles;
#ifdef SKINNED_SHADOWS
[[vk::binding(8, 0)]] StructuredBuffer<RayNode> skinnedNodes;
[[vk::binding(9, 0)]] StructuredBuffer<Triangle> skinnedTriangles;
#endif

struct Hit {
    float distance;
    uint id;
    float2 uv;
};

inline uint lightingNodesLength() {
    uint len, stride;
    nodes.GetDimensions(len, stride);
    return len;
}

#ifdef SKINNED_SHADOWS
inline uint skinnedNodesLength() {
    uint len, stride;
    skinnedNodes.GetDimensions(len, stride);
    return len;
}
#endif

inline bool intersectsBox(float3 origin, float3 inverseDir, RayNode node, float limit) {
    // The complete refit tree can have a padded suffix. Its inverted empty boxes
    // would otherwise become unbounded after the per-axis min/max below.
    if (node.low.x > node.high.x) return false;
    float3 a = (node.low - origin) * inverseDir;
    float3 b = (node.high - origin) * inverseDir;
    float3 lo = min(a, b);
    float3 hi = max(a, b);
    return max(max(max(lo.x, lo.y), lo.z), 0.0) <= min(min(min(hi.x, hi.y), hi.z), limit);
}

inline bool intersectsTriangle(float3 origin, float3 dir, uint id, Triangle t, inout Hit hit) {
    float3 e1 = t.point[1].xyz - t.point[0].xyz;
    float3 e2 = t.point[2].xyz - t.point[0].xyz;
    float3 p = cross(dir, e2);
    float det = dot(e1, p);
    if (abs(det) < 1e-8) return false;
    float3 s = origin - t.point[0].xyz;
    float u = dot(s, p) / det;
    if (u < 0.0 || u > 1.0) return false;
    float3 q = cross(s, e1);
    float v = dot(dir, q) / det;
    float d = dot(e2, q) / det;
    if (v < 0.0 || u + v > 1.0 || d <= 0.0001 || d >= hit.distance) return false;
    hit.distance = d;
    hit.id = id;
    hit.uv = float2(u, v);
    return true;
}

inline Hit traceTree(float3 origin, float3 dir, float limit, bool anyHit, bool skinned) {
    float3 inverseDir = select(dir >= float3(0.0), float3(1.0), float3(-1.0)) / max(abs(dir), float3(1e-9));
    Hit hit;
    hit.distance = limit;
    hit.id = 0xffffffffu;
    hit.uv = float2(0.0);
    uint i = 0u;
    uint count = lightingNodesLength();
#ifdef SKINNED_SHADOWS
    if (skinned) count = skinnedNodesLength();
#endif
    while (i < count) {
        RayNode node;
#ifdef SKINNED_SHADOWS
        if (skinned) node = skinnedNodes[i]; else
#endif
        node = nodes[i];
        if (!intersectsBox(origin, inverseDir, node, hit.distance)) {
            i = node.count == 0u ? node.first : i + 1u;
            continue;
        }
        for (uint j = 0u; j < node.count; ++j) {
            uint id = node.first + j;
            Triangle t;
#ifdef SKINNED_SHADOWS
            if (skinned) t = skinnedTriangles[id]; else
#endif
            t = triangles[id];
            if (intersectsTriangle(origin, dir, id, t, hit) && anyHit) return hit;
        }
        ++i;
    }
    return hit;
}

inline Hit traceScene(float3 origin, float3 dir, float limit, bool anyHit) {
    return traceTree(origin, dir, limit, anyHit, false);
}
