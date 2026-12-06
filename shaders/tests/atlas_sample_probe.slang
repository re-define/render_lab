[[vk::binding(0, 0)]] Texture2D<float> atlasImage;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> depth;

groupshared float localDepth[64];

[shader("compute")]
[numthreads(8, 8, 1)]
void main(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint3 groupThreadID : SV_GroupThreadID,
    uint groupIndex : SV_GroupIndex,
    uint3 groupID : SV_GroupID
) {
    uint width, height;
    atlasImage.GetDimensions(width, height);
    uint2 size = uint2(width, height);
    uint2 base = dispatchThreadID.xy * 2u;

    float z = 1.0;
    for (uint y = 0u; y < 2u; ++y) {
        for (uint x = 0u; x < 2u; ++x) {
            int2 p = int2(min(base + uint2(x, y), size - 1u));
            z = min(z, atlasImage.Load(int3(p, 0)));
        }
    }

    uint i = groupIndex;
    localDepth[i] = z;
    GroupMemoryBarrierWithGroupSync();

    uint2 cell = groupThreadID.xy;
    if (all((cell % 2u) == uint2(0u, 0u))) {
        float z4 = min(min(localDepth[i], localDepth[i + 1u]), min(localDepth[i + 8u], localDepth[i + 9u]));
        uint2 p = base / 4u;
        uint2 grid = (size + 3u) / 4u;
        if (all(p < grid)) {
            depth[p.y * grid.x + p.x] = z4;
        }
    }

    if (i == 0u) {
        float z16 = 1.0;
        for (uint j = 0u; j < 64u; ++j) {
            z16 = min(z16, localDepth[j]);
        }
        uint2 fine = (size + 3u) / 4u;
        uint2 coarse = (size + 15u) / 16u;
        depth[fine.x * fine.y + groupID.y * coarse.x + groupID.x] = z16;
    }
}
