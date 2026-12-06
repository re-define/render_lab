#include "geometry/cluster_scene.slang"
#include "geometry/plant_geometry.slang"
#include "geometry/cluster_coverage.slang"
#include "geometry/brick_trace.slang"
#include "geometry/cluster_pose.slang"
#include "geometry/brick_project.slang"

[[vk::binding(2, 0)]] StructuredBuffer<View> camera;
[[vk::binding(3, 0)]] StructuredBuffer<uint4> jobsBuffer;
[[vk::binding(4, 0)]] StructuredBuffer<float4x4> jointPalette;

struct Params {
    [[vk::offset(20)]] uint pageBase;
    [[vk::offset(24)]] uint post;
};
[[vk::push_constant]] Params p;

struct MeshVertex {
    float4 position : SV_Position;
};

struct MeshPrimitive {
    [[vk::location(0)]] nointerpolation float4 gridEyeNear : LOC0;
    [[vk::location(1)]] nointerpolation float3 rayCenter : LOC1;
    [[vk::location(2)]] nointerpolation uint4 masks : LOC2;
    [[vk::location(3)]] nointerpolation uint4 ids : LOC3;
    [[vk::location(4)]] nointerpolation float4 depthRow : LOC4;
    [[vk::location(5)]] nointerpolation float4 wRow : LOC5;
    [[vk::location(6)]] nointerpolation uint2 fade : LOC6;
    [[vk::location(7)]] nointerpolation float3 rayX : LOC7;
    [[vk::location(8)]] nointerpolation float3 rayY : LOC8;
    bool cull : SV_CullPrimitive;
};

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(32, 1, 1)]
void main(
    uint3 groupID : SV_GroupID,
    uint3 groupThreadID : SV_GroupThreadID,
    out vertices MeshVertex verts[96],
    out indices uint3 tris[32],
    out primitives MeshPrimitive prims[32]
) {
    View view = camera[0];
    uint4 header = jobsBuffer[0];
    uint slot = p.pageBase + linearGroup(groupID);
    bool valid = slot < header[p.post];
    // A nonempty indirect draw can pad its last row. Inactive groups still
    // need a valid asset until every invocation reaches SetMeshOutputCounts.
    uint jobIdx = valid ? jobsBuffer[1u + (p.post == 0u ? 0u : header.x) + slot].w : 0u;
    uint4 job = jobsBuffer[1u + jobIdx];
    job.z &= 0xffffu;
    Instance obj = instances[job.x];
    Asset asset = assets[obj.routing.z];
    Cluster cluster = assetClusters(asset)[job.y];
    uint2 brickPtr = clusterVertPtr(asset, cluster);
    uint* words = (uint*)packU64(brickPtr);
    uint stream = cluster.span.x;
    uint bricks = valid ? min(8u, (cluster.meta.w >> 1u) - job.z) : 0u;
    SetMeshOutputCounts(12u * bricks, 4u * bricks);
    uint b = groupThreadID.x / 4u;
    uint lane = groupThreadID.x % 4u;
    if (b >= bricks) return;
    PlantBrick brick = loadBrick(words, stream, job.z + b);
    float4x4 clip;
    float3x3 toLocal;
    float3 eyeGrid;
    float nearest;
    uint4 rect = projectBrick(brick, obj, view, jointPalette, clip, toLocal, eyeGrid, nearest);
    float2 a = float2(rect.xy);
    float2 z = float2(rect.xy + rect.zw);
    float2 pixels = float2(view.screen.xy);
    int2 dims = int2(rect.zw);
    uint t = 4u * b + lane;
    uint v = 12u * b + 3u * lane;
    tris[t] = uint3(v, v, v);
    prims[t].cull = true;
    if (any(dims == int2(0))) return;
    uint4 mask = uint4(brick.occupancy, brickPtr);
    uint first = cellAddress(words, stream, brick.first);
    uint2 transition = cameraCoverage(obj, clusterFade(asset, obj, cluster, view));
    float3x3 basis = brickRayBasis(view, toLocal, brick.originSize.w);
    if (dims.x <= 4 && dims.y <= 4 && dims.x * dims.y <= 4) {
        if (lane >= uint(dims.x * dims.y)) return;
        uint2 xy = uint2(a) + uint2(lane % uint(dims.x), lane / uint(dims.x));
        if (transition.x != 0xffff0000u && !coversLod(xy, transition)) return;
        float2 center = float2(xy) + 0.5;
        float3 ray = brickPixelRay(basis, xy);
        float depth;
        uint primitive;
        if (!hitBrick(eyeGrid + view.settings.y * ray, ray, mask, brick.bounds, first, cluster.span.z, clip[2], clip[3], depth, primitive)) return;
        // Exactly one sample is inside the triangle, at its measured depth.
        static const float2 offset[3] = { float2(-0.45, -0.4), float2(0.45, -0.4), float2(0.0, 0.45) };
        for (uint k = 0u; k < 3u; ++k) {
            verts[v + k].position = float4((center + offset[k]) * 2.0 / pixels - 1.0, depth, 1.0);
        }
        tris[t] = v + uint3(0u, 1u, 2u);
        prims[t].ids = uint4(obj.routing.y + 1u, primitive, 0u, 1u);
        prims[t].fade = uint2(0xffff0000u, 0u);
    } else {
        if (lane >= 2u) return;
        float depth = nearest;
        uint3 corners = lane == 0u ? uint3(0u, 1u, 3u) : uint3(0u, 3u, 2u);
        for (uint k = 0u; k < 3u; ++k) {
            uint corner = corners[k];
            float2 ndc = lerp(a, z, float2(uint2(corner, corner >> 1u) & 1u)) * 2.0 / pixels - 1.0;
            verts[v + k].position = float4(ndc, depth, 1.0);
        }
        prims[t].gridEyeNear = float4(eyeGrid, view.settings.y);
        prims[t].rayX = matCol(basis, 0);
        prims[t].rayY = matCol(basis, 1);
        prims[t].rayCenter = matCol(basis, 2);
        tris[t] = v + uint3(0u, 1u, 2u);
        prims[t].ids = uint4(obj.routing.y + 1u, cluster.span.z, first, brick.bounds << 1u);
        prims[t].masks = mask;
        prims[t].depthRow = clip[2];
        prims[t].wRow = clip[3];
        prims[t].fade = transition;
    }
    prims[t].cull = false;
}
