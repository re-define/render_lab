#define VSM_FRAME 0
#include "lighting/shadows/vsm_frame.slang"

[[vk::binding(1, 0)]] RWStructuredBuffer<uint> wanted;
[[vk::binding(2, 0)]] Texture2D<float> forestDepth;
#ifdef ACTOR_DEPTH
[[vk::binding(3, 0)]] Texture2D<float> actorDepth;
#endif

groupshared uint mask[10]; // five 8x8 clipmaps

inline void markReceiver(float3 w) {
    float2 xy = mul(shadowFrameBuf[0].worldToSun, float4(w, 1.0)).xy;
    for (uint l = firstLevel(xy); l < VSM_LEVELS; ++l) {
        int2 p;
        float2 weight;
        if (!footprint(xy, l, p, weight)) continue;
        uint start = virtualTexel(p, l);
        uint end = virtualTexel(p + int2(1, 1), l);
        InterlockedOr(mask[start / 32u], 1u << (start % 32u));
        if (start == end) continue;
        for (int i = 1; i < 4; ++i) {
            uint v = virtualTexel(p + int2(i & 1, i >> 1), l);
            InterlockedOr(mask[v / 32u], 1u << (v % 32u));
        }
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex) {
    uint i = groupIndex;
    if (i < 10u) mask[i] = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint width, height;
    forestDepth.GetDimensions(width, height);
    int2 size = int2(width, height);
    int2 p = int2(dispatchThreadID.xy);
    if (all(p < size)) {
        float2 uv = (float2(p) + 0.5) / float2(size);
        float z = forestDepth.Load(int3(p, 0));
#ifdef ACTOR_DEPTH
        z = max(z, actorDepth.Load(int3(p, 0)));
#endif
        if (z > 0.0) {
            markReceiver(worldPoint(uv, z));
        } else {
            float3 a = worldPoint(uv, 1.0);
            float3 d = worldPoint(uv, 0.0) - a;
            if (a.y >= 0.0 && d.y < -0.00001) {
                float3 w = a - d * (a.y / d.y);
                if (distance(w, a) < 130.0) markReceiver(w);
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();
    if (i < 10u && mask[i] != 0u) {
        InterlockedOr(wanted[i], mask[i]);
    }
}
