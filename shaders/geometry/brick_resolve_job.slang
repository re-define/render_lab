#include "geometry/cluster_scene.slang"
#include "geometry/plant_geometry.slang"
#include "geometry/brick_trace.slang"
#include "geometry/brick_project.slang"

[[vk::binding(2, 0)]] StructuredBuffer<View> camera;
[[vk::binding(3, 0)]] StructuredBuffer<uint4> jobsBuffer;
[[vk::binding(4, 0)]] StructuredBuffer<BonePose> jointPalette;
[[vk::binding(5, 0)]] StructuredBuffer<uint2> winners;
#ifdef DIRECT_IMAGE
[[vk::binding(6, 0)]] [[vk::image_format("rg32ui")]] RWTexture2D<uint2> visibilityOut;
[[vk::binding(7, 0)]] Texture2D<float> opaqueDepth;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> depth;
#else
[[vk::binding(6, 0)]] Texture2D<uint2> opaqueIds;
[[vk::binding(7, 0)]] Texture2D<float> opaqueDepth;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint2> ids;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> depth;
#endif

// The handle names one of eight bricks in a visible job. Resolve only that brick,
// using the same ray and pose that won the depth test.
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    View view = camera[0];
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= view.screen.xy)) return;
    uint pixel = xy.x + xy.y * view.screen.x;
    uint2 win = winners[pixel];
    uint opaque = asuint(opaqueDepth.Load(int3(int2(xy), 0)));
    if (win.x != 0u && win.y >= opaque) {
        uint hit = win.x - 1u;
        uint4 job = jobsBuffer[1u + (hit >> 3u)];
        Instance obj = instances[job.x];
        Asset asset = assets[obj.routing.z];
        Cluster cluster = assetClusters(asset)[job.y];
        uint2 ptr = clusterVertPtr(asset, cluster);
        uint* words = (uint*)packU64(ptr);
        PlantBrick brick = loadBrick(words, cluster.span.x, (job.z & 65535u) + (hit & 7u));
        float4x4 clip;
        float3x3 toLocal;
        float3 eye;
        float nearest;
        projectBrick(brick, obj, view, jointPalette, clip, toLocal, eye, nearest);
        float3 ray = brickPixelRay(brickRayBasis(view, toLocal, brick.originSize.w), xy);
        float z;
        uint primitive;
        if (hitBrick(
                eye + view.settings.y * ray,
                ray,
                uint4(brick.occupancy, ptr),
                brick.bounds,
                cellAddress(words, cluster.span.x, brick.first),
                cluster.span.z,
                clip[2],
                clip[3],
                z,
                primitive)) {
#ifdef DIRECT_IMAGE
            visibilityOut[xy] = uint2(obj.routing.y + 1u, primitive);
#else
            ids[pixel] = uint2(obj.routing.y + 1u, primitive);
#endif
            depth[pixel] = win.y;
            return;
        }
    }
#ifndef DIRECT_IMAGE
    ids[pixel] = opaqueIds.Load(int3(int2(xy), 0)).xy;
#endif
    depth[pixel] = opaque;
}
