#include "common/math.slang"
#define VSM_FRAME 0
#include "lighting/shadows/vsm_frame.slang"

[[vk::binding(1, 0)]] StructuredBuffer<uint2> vertPtrs;
[[vk::binding(2, 0)]] StructuredBuffer<uint4> surfaces;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> surfaceBounds;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> binsWords;

groupshared uint signature[64];
groupshared float2 sLo[64];
groupshared float2 sHi[64];

inline uint mixHash(uint a, uint b, uint c) {
    uint h = a * 0x9e3779b9u ^ b * 0x85ebca6bu ^ c * 0xc2b2ae35u;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h | 1u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex) {
    uint s = groupID.x;
    if (s >= surfaces[0].x) return;

    ShadowFrameData light = shadowFrameBuf[0];
    uint4 surf = surfaces[1u + s];
    uint vertCount = surf.x;
    float4* verts = (float4*)packU64(vertPtrs[s]);

    float2 lo = float2(1e30, 1e30);
    float2 hi = float2(-1e30, -1e30);
    uint pose = 0u;
    for (uint v = lane; v < vertCount; v += 64u) {
        float3 wp = verts[2u * v].xyz;
        uint3 bits = asuint(wp);
        pose ^= mixHash(v ^ bits.x, bits.y, bits.z);
        float2 xy = mul(light.worldToSun, float4(wp, 1.0)).xy;
        lo = min(lo, xy);
        hi = max(hi, xy);
    }
    signature[lane] = pose;
    sLo[lane] = lo;
    sHi[lane] = hi;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            signature[lane] ^= signature[lane + stride];
            sLo[lane] = min(sLo[lane], sLo[lane + stride]);
            sHi[lane] = max(sHi[lane], sHi[lane + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lane != 0u) return;
    lo = sLo[0];
    hi = sHi[0];
    surfaceBounds[s] = float4(lo, hi);
    if (lo.x > hi.x) return;

    uint n = light.limits.x;
    for (uint l = 0u; l < VSM_LEVELS; ++l) {
        float w = pageWidth(l);
        int2 gLo = max(int2(0, 0), int2(floor(lo / w - 1e-4)) - light.levels[l].xy);
        int2 gHi = min(int2(int(n) - 1, int(n) - 1), int2(floor(hi / w + 1e-4)) - light.levels[l].xy);
        for (int gy = gLo.y; gy <= gHi.y; ++gy) {
            for (int gx = gLo.x; gx <= gHi.x; ++gx) {
                uint id = (l * n + uint(gy)) * n + uint(gx);
                uint h = mixHash(signature[0], surf.z, id);
                InterlockedAdd(binsWords[4u * id + 3u], 1u);
                InterlockedAdd(binsWords[4u * id + 2u], h);
            }
        }
    }
}
