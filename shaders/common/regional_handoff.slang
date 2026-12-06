#pragma once

// Both representations use the same screen samples throughout a cell handoff.
inline uint cellPattern(int2 cell, uint originSeed) {
    return (originSeed + uint(cell.x) * 73856093u + uint(cell.y) * 19349663u) & 32767u;
}

inline float nearCellWeight(float2 lower, float2 eye, float radius, float band) {
    float d = length(max(max(lower - eye, eye - lower - 32.0), float2(0.0)));
    return 1.0 - smoothstep(radius - band, radius, d);
}
