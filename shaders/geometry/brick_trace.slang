#pragma once
#include "common/math.slang"
#include "geometry/plant_geometry.slang"

// Pixel-center intersection shared by software raster, mesh, and fragment shaders.
inline int minAxis(float3 v) {
    return v.x <= v.y && v.x <= v.z ? 0 : (v.y <= v.z ? 1 : 2);
}

inline bool hitBrick(
    float3 origin,
    float3 rayDirection,
    uint4 masks,
    uint bounds,
    uint firstCell,
    uint page,
    float4 depthRow,
    float4 wRow,
    out float depth,
    out uint primitive
) {
    depth = 0.0;
    primitive = 0u;
    float3 dir = normalize(rayDirection);
    // Clip the ray to the occupied cells, including for single-cell bricks.
    int3 lo = int3(brickGrid(bounds));
    int3 hi = int3(brickGrid(bounds >> 6u)) + 1;
    float3 inv = float3(0.0);
    for (int a = 0; a < 3; ++a) {
        if (abs(dir[a]) < 1e-12 && (origin[a] < float(lo[a]) || origin[a] >= float(hi[a]))) return false;
        inv[a] = (dir[a] < 0.0 ? -1.0 : 1.0) / max(abs(dir[a]), 1e-12);
    }
    float3 first = (float3(lo) - origin) * inv;
    float3 last = (float3(hi) - origin) * inv;
    float3 enter = min(first, last);
    float3 leave = max(first, last);
    for (int a = 0; a < 3; ++a) {
        if (abs(dir[a]) < 1e-12) {
            enter[a] = -1e30;
            leave[a] = 1e30;
        }
    }
    int axis = minAxis(-enter);
    float t = enter[axis];
    float end = min(leave.x, min(leave.y, leave.z));
    if (end <= max(t, 0.0)) return false;
    bool hasEntry = t >= 0.0;
    t = max(t, 0.0);
    int3 stepDir = int3(sign(dir));
    int3 cell = int3(clamp(floor(origin + dir * t + float3(stepDir) * 0.00001), float3(lo), float3(hi - 1)));
    float3 next = (float3(cell) + select(stepDir > int3(0), float3(1.0), float3(0.0)) - origin) * inv;
    for (int a = 0; a < 3; ++a) {
        if (abs(dir[a]) < 1e-12) next[a] = 1e30;
    }
    uint tag = 0u;
    int face = -1;
    // A ray can cross at most nine internal grid planes in a 4x4x4 brick.
    for (int visit = 0; visit < 12; ++visit) {
        uint bit = uint(cell.x + 4 * cell.y + 16 * cell.z);
        uint halfIndex = bit >> 5u;
        uint flag = 1u << (bit & 31u);
        uint word = masks[halfIndex];
        int exitAxis = minAxis(next);
        float exitT = next[exitAxis];
        if ((word & flag) != 0u && exitT > t) {
            uint rank = countbits(word & (flag - 1u)) + (halfIndex != 0u ? countbits(masks.x) : 0u);
#ifdef STREAM_BRICK_CELLS
            tag = getWord(masks.w + 3u * rank + 2u);
            primitive = rank;
#else
            uint* words = (uint*)packU64(masks.zw);
            tag = words[firstCell + 6u * rank + 5u];
#endif
            uint exposed = (tag >> 13u) & 63u;
            int entryFace = 2 * axis + (stepDir[axis] < 0 ? 1 : 0);
            int exitFace = 2 * exitAxis + (stepDir[exitAxis] > 0 ? 1 : 0);
            if (hasEntry && (exposed & (1u << uint(entryFace))) != 0u) {
                face = entryFace;
                break;
            }
            if ((exposed & (1u << uint(exitFace))) != 0u) {
                face = exitFace;
                t = exitT;
                break;
            }
        }
        if (exitT >= end) break;
        cell[exitAxis] += stepDir[exitAxis];
        if (cell[exitAxis] < lo[exitAxis] || cell[exitAxis] >= hi[exitAxis]) break;
        next[exitAxis] += abs(inv[exitAxis]);
        axis = exitAxis;
        t = exitT;
        hasEntry = true;
    }
    if (face < 0) return false;
    float4 hit = float4(origin + dir * t, 1.0);
    depth = dot(depthRow, hit) / dot(wRow, hit);
    if (!(depth >= 0.0 && depth <= 1.0)) return false;
#ifndef STREAM_BRICK_CELLS
    uint quad = ((tag >> 19u) & 31u) + countbits((tag >> 13u) & ((1u << uint(face)) - 1u));
    // Use the same face winding and diagonal as the triangle CLAS and resolve.
    static const int uAxis[6] = { 2, 1, 0, 2, 1, 0 };
    static const int vAxis[6] = { 1, 2, 2, 0, 0, 1 };
    float3 within = hit.xyz - float3(cell);
    uint triangle = 2u * quad + (within[vAxis[face]] > within[uAxis[face]] ? 1u : 0u);
    primitive = ((page + (tag >> 24u)) << 6u) | triangle;
#endif
    return true;
}
