#pragma once

// Each unit can be a tile or an atomic DAG sibling group. A short unique-ID
// list avoids processing the full score table except on feedback overflow.
// Buffer layout (std430 uint[]):
//   [0] = streamUnits, [1] = streamCount, [2 + i] = streamData[i]
[[vk::binding(STREAM_REQUEST_BINDING, 0)]] RWStructuredBuffer<uint> streamFeedback;

inline void requestStreamUnit(uint unit, uint level, uint priority) {
    uint streamUnits = streamFeedback[0];
    if (unit >= streamUnits || level == 0u) return;
    uint cap = min(streamUnits, 512u);
    uint score = (min(level, 255u) << 24u) | min(priority, 0xffffffu);
    // Monotonic score table: skip global atomic L2 traffic when an equal or higher score is already visible.
    if (streamFeedback[2u + cap + unit] >= score) return;
    uint prev;
    InterlockedMax(streamFeedback[2u + cap + unit], score, prev);
    if (prev == 0u) {
        uint pos;
        InterlockedAdd(streamFeedback[1], 1u, pos);
        if (pos < cap) {
            streamFeedback[2u + pos] = unit;
        }
    }
}
