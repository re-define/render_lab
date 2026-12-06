#include "common/math.slang"
#include "materials/surface.slang"
#define TEXTURE_FEEDBACK
#include "materials/virtual_material.slang"
#define STREAM_REQUEST_BINDING 2
#include "common/stream_requests.slang"

// Layout: [0] = visibleSamples, [1] = fallbackSamples
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> stats;

inline uint2 observe(uint2 globalXY) {
    SurfaceCamera cam = surfaceCameraBuf[0];
    uint2 xy = globalXY * 4u;
    if (any(xy >= cam.screen)) return uint2(0u);
    uint2 vis = visibilityAt(xy);
    if (vis.x == 0u) return uint2(0u);
    Item item = objectItems[vis.x - 1u];
    uint handle = item.obj.tex.w >> 17u;
    if (handle == 0u) return uint2(0u);
    float4 clip[3];
    float3 pos[3];
    float3 normals[3];
    float2 uv[3];
    uint mask;
    surfaceTriangle(item, vis.y, clip, pos, normals, uv, mask);
    float2 ndc = (float2(xy) + 0.5) * 2.0 / float2(cam.screen) - 1.0;
    float2 coord = interp2(uv, barycentric(clip, ndc));
    uint4 header = textureHeader(handle);
    uint mip = textureMip(header, clip, uv, ndc, coord);
    uint fb = 0u;
    if (mip >= header.w) return uint2(1u, 0u);
    uint4* table = (uint4*)packU64(surfaceAddrs[cam.virtualTable]);
    uint descriptors = table[0].x;
    for (uint m = mip; m < header.w; ++m) {
        uint2 size = mipSize(header, m);
        uint2 pixel = min(uint2(frac(coord) * float2(size)), size - 1u);
        uint row = textureUnit(header, m, pixel);
        uint priority = uint(1048576.0 / (1.0 + length((float2(xy) / float2(cam.screen) - 0.5) * 2.0))) >> min(m - mip, 8u);
        requestStreamUnit(row - descriptors, 1u, priority);
        if (m == mip) {
            uint2 local = pixel % textureTile;
            int2 edge = select(local >= uint2(textureTile - 4u), int2(1), int2(0))
                      - select(local < uint2(4u), int2(1), int2(0));
            if (any(edge != int2(0))) {
                int2 q = (int2(pixel) + edge * 4 + int2(size)) % int2(size);
                uint next = textureUnit(header, m, uint2(q));
                if (next != row) requestStreamUnit(next - descriptors, 1u, priority / 8u);
            }
        }
        if (m == mip && table[row].x == 0u) fb = 1u;
    }
    return uint2(1u, fb);
}

groupshared uint visible;
groupshared uint fallback;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint localIndex : SV_GroupIndex) {
    if (localIndex == 0u) {
        visible = 0u;
        fallback = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint2 counts = observe(dispatchThreadID.xy);
    if (counts.x != 0u) InterlockedAdd(visible, counts.x);
    if (counts.y != 0u) InterlockedAdd(fallback, counts.y);
    GroupMemoryBarrierWithGroupSync();
    if (localIndex == 0u && visible > 0u) {
        InterlockedAdd(stats[0], visible);
        InterlockedAdd(stats[1], fallback);
    }
}
