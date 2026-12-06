#define VSM_FRAME 0
#include "lighting/shadows/vsm_frame.slang"

[[vk::binding(1, 0)]] StructuredBuffer<uint> wanted;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> bins;
[[vk::binding(3, 0)]] RWStructuredBuffer<int4> tags;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> mapping;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint2> dirty;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> args;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> stats;

groupshared uint oldSlot[320];
groupshared uint selected[320];
groupshared uint used[128];

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint lane : SV_GroupIndex) {
    ShadowFrameData light = shadowFrameBuf[0];
    uint n = light.limits.x;
    uint capacity = light.limits.z;
    uint total = VSM_LEVELS * n * n;

    for (uint i = lane; i < total; i += 64u) {
        oldSlot[i] = 0u;
        selected[i] = 0u;
    }
    for (uint s = lane; s < capacity; s += 64u) {
        used[s] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint s = lane; s < capacity; s += 64u) {
        int4 tag = tags[s];
        if (tag.z <= 0 || tag.z > int(VSM_LEVELS)) continue;
        uint id = pageId(tag.xy, uint(tag.z - 1));
        if (id != VSM_LIT) oldSlot[id] = s + 1u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane != 0u) return;

    uint admitted = 0u;
    uint updates = 0u;
    uint hits = 0u;
    uint empty = 0u;
    uint miss = 0u;
    uint requested = 0u;
    uint maxCasters = 0u;

    // Cover the coarsest receiver footprint first, then spend the remaining slots on detail.
    for (uint j = 0u; j < total; ++j) {
        uint id = (VSM_LEVELS - 1u - j / (n * n)) * n * n + j % (n * n);
        mapping[id] = 0u;
        if ((wanted[id / 32u] & (1u << (id % 32u))) == 0u) continue;
        requested++;
        if ((bins[id].y | bins[id].w) == 0u) {
            mapping[id] = VSM_LIT;
            empty++;
            continue;
        }
        uint old = oldSlot[id];
        bool valid = old != 0u && uint(tags[old - 1u].w) == bins[id].z;
        if (admitted == capacity || (!valid && updates == light.limits.w)) {
            miss++;
            continue;
        }
        admitted++;
        if (old != 0u) used[old - 1u] = 1u;
        if (valid) {
            mapping[id] = old;
            hits++;
        } else {
            selected[id] = 1u;
            updates++;
        }
    }

    uint work = 0u;
    uint cursor = 0u;
    for (uint id = 0u; id < total; ++id) {
        if (selected[id] != 0u) {
            uint slot = oldSlot[id];
            if (slot == 0u) {
                while (used[cursor] != 0u) cursor++;
                used[cursor] = 1u;
                slot = cursor + 1u;
            }
            uint l = id / (n * n);
            int2 xy = light.levels[l].xy + int2(int(id % n), int((id / n) % n));
            tags[slot - 1u] = int4(xy, int(l + 1u), int(bins[id].z));
            mapping[id] = slot;
            dirty[work++] = uint2(id, slot - 1u);
            maxCasters = max(maxCasters, bins[id].y);
        }
    }

    args[0] = light.limits.y / 8u;
    args[1] = light.limits.y / 8u;
    args[2] = work;
    args[3] = min(maxCasters, 65535u);
    args[4] = work;
    args[5] = 1u;
    stats[21] = requested;
    stats[22] = hits;
    stats[23] = work;
    stats[24] = empty;
    stats[25] = miss;
}
