#pragma once

// std430 array stride is 24 bytes. Offsets use current-to-previous render pixels
// with neither frame's projection jitter. A negative depth marks invalid history.
struct MotionSample {
    float2 offset;
    float previousDepth;
    uint previousTag;
    uint currentTag;
    uint flags;
};

static const uint MOTION_TRACKED = 1u;
static const uint MOTION_WIND = 2u;
static const uint MOTION_REACTIVE = 4u;

// High byte of MotionSample.flags stores continuous temporal reactivity in [0, 255] -> [0.0, 1.0].
inline float motionReactiveWeight(uint flags) {
    float packed = float((flags >> 24u) & 0xffu) / 255.0;
    return max(packed, (flags & MOTION_REACTIVE) != 0u ? 0.5 : 0.0);
}

inline uint packMotionReactive(uint flags, float weight) {
    uint w = uint(round(clamp(weight, 0.0, 1.0) * 255.0));
    uint prev = (flags >> 24u) & 0xffu;
    uint merged = max(prev, w);
    uint reactiveBit = merged >= 64u ? MOTION_REACTIVE : 0u;
    return (flags & 0x00ffffffu) | (merged << 24u) | reactiveBit;
}

static const uint SURFACE_ORDINARY = 1u;
static const uint SURFACE_CLUSTER_TRIANGLE = 2u;
static const uint SURFACE_VOXEL = 3u;
