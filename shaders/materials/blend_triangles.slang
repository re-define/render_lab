#pragma once

struct ProjectedTriangle {
    float4 clip[3];
    uint4 source; // surface ID, primitive ID, valid, unused
};

inline uint tileIndex(uint2 pixel, uint width) {
    return (pixel.y / 16u) * ((width + 15u) / 16u) + pixel.x / 16u;
}
