#pragma once

// ============================================================================
// GPU 3D Local Light Grid (NVIDIA RTXDI Local Light Grid Architecture)
//   - Camera-centered world-snapped uniform 3D grid (32 x 16 x 32 = 16,384 cells)
//   - Strictly disjoint from split directional lights and unbounded/oversized lights
//   - Cell overflow (> 16 lights) or out-of-grid seamlessly falls back to Global Alias Table
// ============================================================================

static const uint LIGHT_GRID_MAX_PER_CELL = 16u;
static const float LIGHT_GRID_MAX_RANGE_CELLS = 6.0;

inline uint lightGridCellCount() {
    return restirCfg.gridDims.x * restirCfg.gridDims.y * restirCfg.gridDims.z;
}

inline bool lightGridLocateCell(float3 worldPos, out uint cellIndex) {
    float cellSize = restirCfg.gridOriginCell.w;
    if (cellSize <= 0.0) {
        cellIndex = 0u;
        return false;
    }
    int3 dims = int3(restirCfg.gridDims.xyz);
    int3 c = int3(floor((worldPos - restirCfg.gridOriginCell.xyz) / cellSize));
    if (any(c < int3(0, 0, 0)) || any(c >= dims)) {
        cellIndex = 0u;
        return false;
    }
    cellIndex = (uint(c.z) * restirCfg.gridDims.y + uint(c.y)) * restirCfg.gridDims.x + uint(c.x);
    return true;
}

// Must match `partition_gpu_light_bytes` in `src/render/lighting/restir/math.rs` identically
// so bounded-grid and unbounded-alias pools remain 100% strictly disjoint.
inline bool lightGridEligible(SceneLight l, uint lightIdx, float cellSize) {
    if (restirIsSplitLight(lightIdx)) return false;
    uint kind = sceneLightKind(l);
    if (kind == LIGHT_KIND_DIRECTIONAL || kind == LIGHT_KIND_HEMISPHERE) return false;
    float range = l.directionRange.w;
    if (!(range > 0.0) || range > cellSize * LIGHT_GRID_MAX_RANGE_CELLS) return false;
    float lum = dot(max(l.radiance.rgb, float3(0.0)), float3(0.2126, 0.7152, 0.0722));
    return lum > 0.0;
}

// Conservative world AABB + bounding sphere enclosing every point with rangeAttenuation > 0.
inline void lightGridBounds(
    SceneLight l,
    out float3 aabbMin,
    out float3 aabbMax,
    out float3 sphereCenter,
    out float sphereRadius
) {
    uint kind = sceneLightKind(l);
    float3 pos = l.positionKind.xyz;
    float range = l.directionRange.w;
    sphereCenter = pos;

    if (kind == LIGHT_KIND_RECT) {
        float3 U, V;
        float halfW, halfH;
        rectBasis(l, U, V, halfW, halfH);
        float3 ext = abs(U) * halfW + abs(V) * halfH + float3(range);
        aabbMin = pos - ext;
        aabbMax = pos + ext;
        sphereRadius = sqrt(halfW * halfW + halfH * halfH) + range;
        return;
    }
    if (kind == LIGHT_KIND_DISK) {
        float r = max(l.shape.w, 0.0);
        float ext = r + range;
        aabbMin = pos - float3(ext);
        aabbMax = pos + float3(ext);
        sphereRadius = ext;
        return;
    }
    if (kind == LIGHT_KIND_TUBE) {
        float halfLen = max(l.shape.x, 0.0);
        float r = max(l.radiance.w, 0.0);
        float3 ext = abs(l.directionRange.xyz) * halfLen + float3(r + range);
        aabbMin = pos - ext;
        aabbMax = pos + ext;
        sphereRadius = halfLen + r + range;
        return;
    }
    // Point & Spot lights: exact sphere of radius `range` around `pos`.
    aabbMin = pos - float3(range);
    aabbMax = pos + float3(range);
    sphereRadius = range;
}

// Exact distance- and range-weighted discrete proposal weight at shading point `P`.
// Guaranteed strictly positive whenever `rtxdiEvaluateSample` can return `targetPdf > 0`
// (same range distance metric as `rtxdiEvaluateSample`, never culls by surface normal).
inline float lightGridPointWeight(float3 P, SceneLight l, float globalAliasPdf) {
    uint kind = sceneLightKind(l);
    float3 pos = l.positionKind.xyz;
    float range = l.directionRange.w;
    float dist = 0.0;

    if (kind == LIGHT_KIND_RECT) {
        float3 U, V;
        float halfW, halfH;
        rectBasis(l, U, V, halfW, halfH);
        float3 toSurf = P - pos;
        float3 closest = pos + U * clamp(dot(toSurf, U), -halfW, halfW)
                             + V * clamp(dot(toSurf, V), -halfH, halfH);
        dist = length(closest - P);
    } else if (kind == LIGHT_KIND_DISK) {
        float radius = l.shape.w;
        float3 U = normalize(l.shape.xyz);
        float3 V = cross(U, l.directionRange.xyz);
        float3 toSurf = P - pos;
        float2 proj = float2(dot(toSurf, U), dot(toSurf, V));
        float pLen = length(proj);
        float2 clamped = pLen > radius ? proj * (radius / pLen) : proj;
        float3 closest = pos + U * clamped.x + V * clamped.y;
        dist = length(closest - P);
    } else if (kind == LIGHT_KIND_TUBE) {
        float halfLen = l.shape.x;
        float3 axis = l.directionRange.xyz;
        float tClose = clamp(dot(P - pos, axis), -halfLen, halfLen);
        float3 closest = pos + axis * tClose;
        dist = length(closest - P);
    } else {
        dist = length(pos - P);
    }

    float fade = rangeAttenuation(dist, range);
    if (fade <= 0.0) return 0.0;
    float basePower = max(globalAliasPdf, 1e-12);
    return basePower * (fade / max(dist * dist, 0.25));
}
