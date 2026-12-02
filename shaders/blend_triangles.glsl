struct ProjectedTriangle {
    vec4 clip[3];
    uvec4 source; // surface ID, primitive ID, valid, unused
};

uint tileIndex(uvec2 pixel, uint width) {
    return (pixel.y / 16u) * ((width + 15u) / 16u) + pixel.x / 16u;
}
