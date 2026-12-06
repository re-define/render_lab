#pragma once
#include "lighting/restir/restir_types.slang"

// std430 layout: uint4[0] = frame, uint4[1 + 4*i .. +3] = previous[i] (64 bytes each).
#ifdef WRITE_HISTORY
[[vk::binding(RESTIR_HISTORY, 0)]] RWStructuredBuffer<uint4> restirHistoryRaw;
#else
[[vk::binding(RESTIR_HISTORY, 0)]] StructuredBuffer<uint4> restirHistoryRaw;
#endif

inline uint4 restirHistoryFrame() {
    return restirHistoryRaw[0];
}

inline Previous loadPrevious(uint index) {
    uint base = 1u + 4u * index;
    uint4 w0 = restirHistoryRaw[base];
    uint4 w1 = restirHistoryRaw[base + 1u];
    uint4 w2 = restirHistoryRaw[base + 2u];
    uint4 w3 = restirHistoryRaw[base + 3u];
    Previous p;
    p.normal = asfloat(w0.xyz);
    p.tag = w0.w;
    p.reservoir.light = w1.x;
    p.reservoir.count = w1.y;
    p.reservoir.sum = asfloat(w1.z);
    p.reservoir.target = asfloat(w1.w);
    p.color = asfloat(w2);
    p.moments = asfloat(w3.xyz);
    p.depth = asfloat(w3.w);
    return p;
}

#ifdef WRITE_HISTORY
inline void storeHistoryFrameX(uint value) {
    restirHistoryRaw[0].x = value;
}

inline void storePrevious(uint index, Previous p) {
    uint base = 1u + 4u * index;
    restirHistoryRaw[base] = uint4(asuint(p.normal), p.tag);
    restirHistoryRaw[base + 1u] = uint4(
        p.reservoir.light,
        p.reservoir.count,
        asuint(p.reservoir.sum),
        asuint(p.reservoir.target)
    );
    restirHistoryRaw[base + 2u] = asuint(p.color);
    restirHistoryRaw[base + 3u] = uint4(asuint(p.moments), asuint(p.depth));
}
#endif
