#include "geometry/ordinary_draw.slang"

[[vk::binding(2, 0)]] RWStructuredBuffer<uint> groups;

groupshared uint outside;

// Intersect the six outside half-spaces. A primitive crossing a plane survives.
// Leave a tolerance for multiply/add differences between compute and mesh stages.
inline uint clipMask(float4 p) {
    float guard = 1e-5 * max(1.0, max(max(abs(p.x), abs(p.y)), max(abs(p.z), abs(p.w))));
    return (p.x < -p.w - guard ? 1u : 0u) | (p.x > p.w + guard ? 2u : 0u)
         | (p.y < -p.w - guard ? 4u : 0u) | (p.y > p.w + guard ? 8u : 0u)
         | (p.z < -guard ? 16u : 0u) | (p.z > p.w + guard ? 32u : 0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    uint slot = groupID.x;
    uint lane = groupThreadID.x;
    DrawRecord draw = draws[slot];
    if (lane == 0u) outside = 63u;
    GroupMemoryBarrierWithGroupSync();
    uint mask = 63u;
    if (draw.info.w == 0u) {
        if (lane < 8u) {
            bool3 high = (uint3(lane, lane, lane) & uint3(1u, 2u, 4u)) != uint3(0u, 0u, 0u);
            float3 corner = select(high, draw.hi.xyz, draw.lo.xyz);
            mask = clipMask(mul(draw.clipFromVertex, float4(corner, 1.0)));
        }
    } else if (lane < draw.info.z) {
        float4* vptr = ordinaryVertices(slot);
        mask = clipMask(mul(draw.clipFromVertex, float4(vptr[2u * lane].xyz, 1.0)));
    }
    uint dummy;
    InterlockedAnd(outside, mask, dummy);
    GroupMemoryBarrierWithGroupSync();
    // Most visible posed meshes need only the first wave. Reject only after all
    // posed vertices agree on an outside plane; a bind-pose bound is insufficient.
    uint remainder = outside;
    GroupMemoryBarrierWithGroupSync();
    if (remainder != 0u && draw.info.w != 0u) {
        float4* vptr = ordinaryVertices(slot);
        mask = remainder;
        for (uint i = lane + 64u; i < draw.info.z && mask != 0u; i += 64u) {
            mask &= clipMask(mul(draw.clipFromVertex, float4(vptr[2u * i].xyz, 1.0)));
        }
        InterlockedAnd(outside, mask, dummy);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        groups[slot] = outside == 0u ? (draw.info.y + 31u) / 32u : 0u;
    }
}
