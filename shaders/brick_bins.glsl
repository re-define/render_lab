const uint BRICK_DEPTH_BINS=256u;
// Camera-forward depth in engine metres. Each successive bucket spans the same ratio.
uint voxelDepthBucket(float depth) {
    const float closest=10., farthest=1000.;
    float t=log2(clamp(depth,closest,farthest)/closest)/log2(farthest/closest);
    return min(uint(t*float(BRICK_DEPTH_BINS)),BRICK_DEPTH_BINS-1u);
}
