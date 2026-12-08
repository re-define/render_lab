#include "geometry/cluster_scene.slang"
#include "geometry/plant_geometry.slang"
#include "geometry/cluster_coverage.slang"
#include "geometry/brick_trace.slang"
#include "geometry/cluster_pose.slang"
#include "geometry/brick_project.slang"

[[vk::binding(2, 0)]] StructuredBuffer<View> camera;
[[vk::binding(3, 0)]] StructuredBuffer<uint4> jobsBuffer;
[[vk::binding(4, 0)]] StructuredBuffer<BonePose> jointPalette;
[[vk::binding(5, 0)]] StructuredBuffer<uint4> ranges;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint64_t> winners;
#ifdef MEASURE
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> stats;
[[vk::binding(8, 0)]] Texture2D<float> triangleDepth;
groupshared uint3 laneMetrics[64];
groupshared uint4 laneOccluders[32];
#endif

struct Params {
#ifdef MEASURE
    [[vk::offset(36)]] uint pageBase;
    [[vk::offset(40)]] uint post;
    [[vk::offset(44)]] uint jobHits;
#else
    [[vk::offset(28)]] uint pageBase;
    [[vk::offset(32)]] uint post;
    [[vk::offset(36)]] uint jobHits;
#endif
};
[[vk::push_constant]] Params p;

struct ProjectedBrick {
    uint4 rect;
    uint4 mask;
    float3x3 rayBasis;
    float3 eye;
    float4 depthRow;
    float4 wRow;
    float nearest;
    uint first;
    uint bounds;
};

groupshared ProjectedBrick bricks[8];
groupshared uint ends[8];

inline uint64_t atomicLoadRelaxed(inout uint64_t target) {
    // Device scope (1), Relaxed memory semantics (0), matching GLSL atomicLoad(..., gl_ScopeDevice, gl_StorageSemanticsNone, gl_SemanticsRelaxed).
    uint scope = 1u;
    uint sem = 0u;
    return spirv_asm {
        result:$$uint64_t = OpAtomicLoad &target $scope $sem;
    };
}

[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    View view = camera[0];
    uint4 header = jobsBuffer[0];
    uint slot = p.pageBase + linearGroup(groupID);
    uint lane = groupThreadID.x;
    if (slot >= header[p.post]) return;
    uint jobIndex = jobsBuffer[1u + (p.post == 0u ? 0u : header.x) + slot].w;
    uint4 job = jobsBuffer[1u + jobIndex];
    job.z &= 0xffffu;
    Instance obj = instances[job.x];
    Asset asset = assets[obj.routing.z];
    Cluster cluster = assetClusters(asset)[job.y];
    uint start = job.z;
    uint count = min(8u, (cluster.meta.w >> 1u) - start);
    if (lane < 8u) {
        uint pixels = 0u;
        if (lane < count) {
            uint2 brickPtr = clusterVertPtr(asset, cluster);
            uint* words = (uint*)packU64(brickPtr);
            PlantBrick brick = loadBrick(words, cluster.span.x, start + lane);
            float4x4 clip;
            float3x3 toLocal;
            float3 eye;
            float nearest;
            uint4 rect = projectBrick(brick, obj, view, jointPalette, clip, toLocal, eye, nearest);
            ProjectedBrick pb;
            pb.rect = rect;
            pb.mask = uint4(brick.occupancy, brickPtr);
            pb.rayBasis = brickRayBasis(view, toLocal, brick.originSize.w);
            pb.eye = eye;
            pb.depthRow = clip[2];
            pb.wRow = clip[3];
            pb.nearest = nearest;
            pb.first = cellAddress(words, cluster.span.x, brick.first);
            pb.bounds = brick.bounds;
            bricks[lane] = pb;
            pixels = rect.z * rect.w;
        }
        ends[lane] = pixels;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        for (uint i = 1u; i < 8u; ++i) {
            ends[i] += ends[i - 1u];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint2 fade = cameraCoverage(obj, clusterFade(asset, obj, cluster, view));
    uint4 range = uint4(0u);
    if (p.jobHits == 0u) range = ranges[obj.routing.z];
    uint base = 1u + range.y + (job.x - range.x) * range.z - (range.w << 6u);
#ifdef MEASURE
    uint candidates = 0u, lod = 0u, rejected = 0u, traced = 0u, hits = 0u, wins = 0u;
    uint4 occluders = uint4(0u);
    uint instanceBegin = 1u + range.y + (job.x - range.x) * range.z;
    uint clusterBegin = base + (cluster.span.z << 6u);
#endif
    // Give the next 32 pixel tasks across all eight bricks to the whole group.
    // No fixed number of lanes per brick and no dependency on subgroup width.
    for (uint i = lane; i < ends[7]; i += 32u) {
        uint b = (i >= ends[3] ? 1u : 0u) * 4u;
        b += (i >= ends[b + 1u] ? 1u : 0u) * 2u;
        b += (i >= ends[b] ? 1u : 0u);
        uint k = i - (b > 0u ? ends[b - 1u] : 0u);
        uint4 rect = bricks[b].rect;
        uint2 xy = rect.xy + uint2(k % rect.z, k / rect.z);
#ifdef MEASURE
        candidates++;
#endif
        if (fade.x != 0xffff0000u && !coversLod(xy, fade)) {
#ifdef MEASURE
            lod++;
#endif
            continue;
        }
        uint pixel = xy.x + view.screen.x * xy.y;
        uint64_t seen = atomicLoadRelaxed(winners[pixel]);
        uint closest = uint(seen >> 32u);
        if (asuint(bricks[b].nearest) < closest) {
#ifdef MEASURE
            rejected++;
            // Attribute only rejections that the original triangle depth could not explain.
            uint handle = uint(seen);
            if (bricks[b].nearest < triangleDepth.Load(int3(int2(xy), 0))) occluders.x++;
            else if (p.jobHits != 0u && handle != 0u) {
                uint2 owner = jobsBuffer[1u + ((handle - 1u) >> 3u)].xy;
                if (owner.x != job.x) occluders.y++;
                else if (owner.y != job.y) occluders.z++;
                else occluders.w++;
            }
            else if (handle - instanceBegin >= range.z) occluders.y++;
            else if (handle - clusterBegin >= (cluster.span.y << 6u)) occluders.z++;
            else occluders.w++;
#endif
            continue;
        }
#ifdef MEASURE
        traced++;
#endif
        float3 ray = brickPixelRay(bricks[b].rayBasis, xy);
        float depth;
        uint primitive;
        if (!hitBrick(
                bricks[b].eye + view.settings.y * ray,
                ray,
                bricks[b].mask,
                bricks[b].bounds,
                bricks[b].first,
                cluster.span.z,
                bricks[b].depthRow,
                bricks[b].wRow,
                depth,
                primitive)) {
            continue;
        }
#ifdef MEASURE
        hits++;
#endif
        uint bits = asuint(clamp(depth, 0.0, 1.0));
        if (bits < closest) continue;
        // Both phases append to one immutable list of jobs. Depth and identity win atomically.
        uint handle = p.jobHits != 0u ? 1u + (jobIndex << 3u) + b : base + primitive;
        uint64_t key = packU64(uint2(handle, bits));
        if (key <= seen) continue;
        uint64_t old;
        InterlockedMax(winners[pixel], key, old);
#ifdef MEASURE
        wins += (key > old ? 1u : 0u);
#endif
    }
#ifdef MEASURE
    laneMetrics[lane] = uint3(candidates, lod, rejected);
    laneMetrics[32u + lane] = uint3(traced, hits, wins);
    laneOccluders[lane] = occluders;
    GroupMemoryBarrierWithGroupSync();
    if (lane < 4u) {
        uint total = 0u;
        for (uint i = 0u; i < 32u; ++i) total += laneOccluders[i][lane];
        if (total != 0u) InterlockedAdd(stats[15u + lane], total);
    }
    if (lane < 6u) {
        uint total = 0u;
        for (uint i = 0u; i < 32u; ++i) total += laneMetrics[(lane / 3u) * 32u + i][lane % 3u];
        if (total != 0u) InterlockedAdd(stats[lane], total);
        if (p.post != 0u && total != 0u && (lane == 0u || lane == 3u)) {
            InterlockedAdd(stats[13u + lane / 3u], total);
        }
    }
#endif
}
