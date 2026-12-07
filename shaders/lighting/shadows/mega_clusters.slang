#include "geometry/cluster_scene.slang"
#include "geometry/plant_geometry.slang"

[[vk::binding(2, 0)]] StructuredBuffer<View> cameraBuf;
// Layout: [0..1] = uvec4 head, [2 + i] = uvec2 jobs[i]
[[vk::binding(3, 0)]] StructuredBuffer<uint2> jobsBuf;
[[vk::binding(4, 0)]] StructuredBuffer<float4x4> jointPalette;

#include "geometry/cluster_pose.slang"
#include "common/scene_slots.slang"

[[vk::binding(5, 0)]] RWStructuredBuffer<float> points;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> faces;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint4> words;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint4> metadata;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint> counters;
[[vk::binding(10, 0)]] StructuredBuffer<uint2> ptr;
[[vk::binding(11, 0)]] StructuredBuffer<uint4> ranges;
[[vk::binding(12, 0)]] StructuredBuffer<uint4> slots;
[[vk::binding(13, 0)]] StructuredBuffer<SceneModel> models;

// Matches std430 Stamp { uvec4 geometry; uvec4 epoch; } with scalar epoch fields for atomics.
struct Stamp {
    uint4 geometry;
    uint epochX;
    uint epochY;
    uint epochZ;
    uint epochW;
};
[[vk::binding(14, 0)]] RWStructuredBuffer<Stamp> stamps;

struct CacheData {
    uint2 base;
    uint stride;
    uint generation;
    uint frameToken;
    uint prevFrameToken;
    uint pad0;
    uint pad1;
};
[[vk::binding(15, 0)]] StructuredBuffer<CacheData> cacheBuf;

[[vk::binding(16, 0)]] RWStructuredBuffer<uint2> destinations;
[[vk::binding(17, 0)]] RWStructuredBuffer<uint2> selected;
// Layout: [0] = builds, [1] = vertexHead, [2] = faceHead, [3] = overflowHead
[[vk::binding(18, 0)]] RWStructuredBuffer<uint> changes;

#ifdef FINALIZE
[[vk::binding(19, 0)]] RWStructuredBuffer<uint4> bottomBuf;
struct Params {
    [[vk::offset(80)]] uint maxClusters;
};
#else
struct Params {
    [[vk::offset(76)]] uint persistentCount;
    uint pooled;
    uint maxClusters;
    uint maxVertices;
    uint maxTriangles;
};
#endif
[[vk::push_constant]] Params p;

static const uint POOL_MASK = 131071u;
static const uint OVERFLOW_BASE = 131073u;
static const uint OVERFLOW_CAP = 32768u;

inline uint mix32(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    return x ^ (x >> 16u);
}

inline uint2 advance(uint2 address, uint offset) {
    uint low = address.x + offset;
    return uint2(low, address.y + uint(low < address.x));
}

inline uint2 addressFor(uint id) {
    CacheData cache = cacheBuf[0];
    uint64_t addr = packU64(cache.base) + uint64_t(id) * uint64_t(cache.stride);
    return uint2(uint(addr), uint(addr >> 32ull));
}

// Bit 31 of VkClusterAccelerationStructureGeometryIndexAndGeometryFlagsNV:
// geometry_flags occupies bits [29..32], and VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT_NV = 4.
static const uint CLUSTER_GEOM_OPAQUE = 0x80000000u;
// Truncate bottom 8 mantissa bits of f32 vertex positions (bits [18..24]) to compress CLAS storage.
static const uint CLUSTER_POS_TRUNCATE = 8u << 18u;

inline void record(uint slot, uint id, uint triangles, uint vertices, uint face, uint vertex, bool opaque) {
    // VkClusterAccelerationStructureBuildTriangleClusterInfoNV, 64 bytes.
    words[4u * slot] = uint4(
        id,
        0u,
        triangles | (vertices << 9u) | CLUSTER_POS_TRUNCATE | 0x11000000u,
        opaque ? CLUSTER_GEOM_OPAQUE : 0u
    );
    words[4u * slot + 1u] = uint4(1u | (12u << 16u), 0u, advance(ptr[1], 4u * face));
    words[4u * slot + 2u] = uint4(advance(ptr[0], 12u * vertex), 0u, 0u);
    words[4u * slot + 3u] = uint4(0u, 0u, 0u, 0u);
    destinations[slot] = addressFor(id);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint3 groupID : SV_GroupID,
    uint3 groupThreadID : SV_GroupThreadID
) {
    uint4 head = uint4(jobsBuf[0], jobsBuf[1]);
#ifdef FINALIZE
    if (dispatchThreadID.x != 0u) return;
    uint activeCount = min(head.x, p.maxClusters);
    // A single degenerate triangle makes an entirely empty shadow cut legal.
    points[0] = 0.0;
    points[1] = 0.0;
    points[2] = 0.0;
    faces[0] = 0u;
    record(0u, 0u, 1u, 1u, 0u, 0u, false);
    selected[0] = addressFor(0u);
    metadata[0] = uint4(0xffff0000u, 0u, 0u, 0u);
    counters[0] = activeCount + 1u;
    // The selection and cache counters precede the scratch-space check. Record the
    // indirect build count separately so telemetry can distinguish completed work.
    counters[11] = changes[0] - 1u;
    counters[13] = changes[1] - 1u;
    counters[14] = changes[2] - 1u;
    counters[18] = head.w;
    bottomBuf[0] = uint4(activeCount + 1u, 8u, ptr[2]);
#else
    uint i = workIndex(groupID, groupThreadID);
    if (i >= min(head.x, p.maxClusters)) return;
    uint2 job = jobsBuf[2u + i];
    bool forceCoverage = (job.y & 0x80000000u) != 0u;
    job.y &= 0x7fffffffu;
    Instance obj = instances[job.x];
    Asset asset = assets[obj.routing.z];
    Cluster cluster = assetClusters(asset)[job.y];
    uint4 span = cluster.span;
    bool voxel = (cluster.meta.w & VOXEL_CLUSTER) != 0u;
    uint4 range = ranges[obj.routing.z];
    uint2 transform;
    uint ownerKey;
    if (job.x < p.persistentCount) {
        transform = models[slots[job.x * 2u].x].data.yz;
        ownerKey = job.x + 1u;
    } else {
        float4 col0 = matCol(obj.model, 0);
        float4 col1 = matCol(obj.model, 1);
        float4 col2 = matCol(obj.model, 2);
        float4 col3 = matCol(obj.model, 3);
        uint h0 = mix32(asuint(col3.x) ^ mix32(asuint(col3.y)) ^ range.w);
        uint h1 = mix32(asuint(col3.z) ^ mix32(asuint(col0.x)) ^ asuint(col0.z));
        uint h2 = mix32(asuint(col1.y) ^ asuint(col2.x) ^ asuint(col2.z));
        transform = uint2(h0 ^ h2, h1 ^ mix32(range.w));
        ownerKey = 0x80000000u | (mix32(h0 ^ h1 ^ h2) & 0x7fffffffu);
    }
    uint uniqueTag = max(1u, mix32(ownerKey ^ mix32(job.y + 1u) ^ (range.w * 0x9e3779b9u)));
    CacheData cache = cacheBuf[0];
    uint id = 0u;
    bool cacheSlotHit = false;
    uint dummy;
    if (p.pooled == 0u) {
        id = 1u + range.y + (job.x - range.x) * range.z + job.y;
        cacheSlotHit = true;
    } else {
        for (uint probe = 0u; probe < 8u; ++probe) {
            uint cand = 1u + ((uniqueTag + probe) & POOL_MASK);
            uint ex, ew, ey;
            InterlockedAdd(stamps[cand].epochX, 0u, ex);
            if (ex == cache.generation) {
                InterlockedAdd(stamps[cand].epochW, 0u, ew);
                if (ew == ownerKey) {
                    InterlockedAdd(stamps[cand].epochY, 0u, ey);
                    if ((ey & 0x3fffffffu) == job.y) {
                        uint prev;
                        InterlockedAdd(stamps[cand].epochZ, 0u, prev);
                        if (prev != cache.frameToken) {
                            uint orig;
                            InterlockedCompareExchange(stamps[cand].epochZ, prev, cache.frameToken, orig);
                            if (orig == prev) {
                                id = cand;
                                cacheSlotHit = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (id == 0u) {
            for (uint probe = 0u; probe < 8u; ++probe) {
                uint cand = 1u + ((uniqueTag + probe) & POOL_MASK);
                uint prev;
                InterlockedAdd(stamps[cand].epochZ, 0u, prev);
                if (prev != cache.frameToken && prev != cache.prevFrameToken) {
                    uint orig;
                    InterlockedCompareExchange(stamps[cand].epochZ, prev, cache.frameToken, orig);
                    if (orig == prev) {
                        id = cand;
                        break;
                    }
                }
            }
        }
        if (id == 0u) {
            for (uint probe = 0u; probe < 8u; ++probe) {
                uint cand = 1u + ((uniqueTag + probe) & POOL_MASK);
                uint prev;
                InterlockedAdd(stamps[cand].epochZ, 0u, prev);
                if (prev != cache.frameToken) {
                    uint orig;
                    InterlockedCompareExchange(stamps[cand].epochZ, prev, cache.frameToken, orig);
                    if (orig == prev) {
                        id = cand;
                        break;
                    }
                }
            }
        }
        if (id == 0u) {
            uint over;
            InterlockedAdd(changes[3], 1u, over);
            if (over < OVERFLOW_CAP) {
                id = OVERFLOW_BASE + over;
                InterlockedExchange(stamps[id].epochZ, cache.frameToken, dummy);
            } else {
                // Bounded quadratic/strided fallback probe to avoid 131K-iteration atomic stalls.
                uint start = (uniqueTag + i * 257u) & POOL_MASK;
                for (uint j = 0u; j < 32u; ++j) {
                    uint cand = 1u + ((start + j * 131u) & POOL_MASK);
                    uint prev;
                    InterlockedAdd(stamps[cand].epochZ, 0u, prev);
                    if (prev != cache.frameToken) {
                        uint orig;
                        InterlockedCompareExchange(stamps[cand].epochZ, prev, cache.frameToken, orig);
                        if (orig == prev) {
                            id = cand;
                            break;
                        }
                    }
                }
                if (id == 0u) {
                    InterlockedAdd(counters[12], 1u, dummy);
                    selected[i + 1u] = addressFor(0u);
                    return;
                }
            }
        }
    }
    View view = cameraBuf[0];
    uint2 transition = forceCoverage ? uint2(0xffff0000u, obj.routing.y) : clusterFade(asset, obj, cluster, view);
    bool opaqueCluster = (transition.x == 0xffff0000u);
    metadata[id] = uint4(transition, job.y, obj.mr.w);
    selected[i + 1u] = addressFor(id);
    InterlockedAdd(counters[1], span.y, dummy);
    InterlockedAdd(counters[2], span.w, dummy);
    if (outsideFrustum(mul(view.vp, obj.model), cluster.sphere)) InterlockedAdd(counters[3], 1u, dummy);
    if (!opaqueCluster) InterlockedAdd(counters[4], 1u, dummy);
    if (voxel) InterlockedAdd(counters[5], 1u, dummy);
    float wind = 0.0;
    uint windPhase = 0u;
    if ((obj.tex.w & WIND_DEFORM) != 0u) {
        float3 worldCenter = mul(obj.model, float4(cluster.sphere.xyz, 1.0)).xyz;
        float camDist = length(worldCenter - view.eyeFocal.xyz);
        float rawWind = plantWindWeight(obj, assetTree(asset)[0].geometry, view);
        if (rawWind >= 0.08 && camDist < 75.0) {
            // Distance-tiered + instance-staggered refresh avoids rebuilding every cluster each frame.
            float hz = (camDist < 32.0) ? 10.0 : 4.0;
            float phaseOffset = float(mix32(ownerKey) & 1023u) * (1.0 / 1024.0);
            wind = floor(rawWind * 16.0 + 0.5) * (1.0 / 16.0);
            windPhase = 1u + uint(floor(max(0.0, view.settings.z * hz + phaseOffset)));
        } else {
            obj.tex.w &= ~WIND_DEFORM;
        }
    }
    uint pageKey = (job.y & 0x3fffffffu)
        | (opaqueCluster ? 0x40000000u : 0u)
        | (((obj.tex.w & WIND_DEFORM) != 0u) ? 0x80000000u : 0u);
    uint4 version = uint4(transform, asuint(wind), (obj.tex.w & SKELETAL_POSE) != 0u ? cache.frameToken : windPhase);
    uint4 oldGeometry = stamps[id].geometry;
    uint oldPageKey;
    InterlockedAdd(stamps[id].epochY, 0u, oldPageKey);
    bool valid = false;
    if (cacheSlotHit) {
        uint ex, ew;
        InterlockedAdd(stamps[id].epochX, 0u, ex);
        if (ex == cache.generation) {
            InterlockedAdd(stamps[id].epochW, 0u, ew);
            valid = (ew == ownerKey) && ((oldPageKey & 0x3fffffffu) == job.y);
        }
    }
    if (valid && all(version == oldGeometry) && oldPageKey == pageKey) {
        InterlockedAdd(counters[6], 1u, dummy);
        return;
    }
    InterlockedAdd(counters[!valid ? 7u : (any(oldGeometry.xy != transform) ? 8u : 9u)], 1u, dummy);
    uint v, f;
    InterlockedAdd(changes[1], span.y, v);
    InterlockedAdd(changes[2], span.w, f);
    if (v + span.y > p.maxVertices || f + span.w > p.maxTriangles) {
        InterlockedExchange(stamps[id].epochX, 0u, dummy);
        selected[i + 1u] = addressFor(0u);
        return;
    }
    stamps[id].geometry = version;
    InterlockedExchange(stamps[id].epochY, pageKey, dummy);
    InterlockedExchange(stamps[id].epochW, ownerKey, dummy);
    InterlockedExchange(stamps[id].epochX, cache.generation, dummy);
    uint dstRecord;
    InterlockedAdd(changes[0], 1u, dstRecord);
    record(dstRecord, id, span.w, span.y, f, v, opaqueCluster);
    for (uint j = 0u; j < span.y; ++j) {
        float3 pWorld = (obj.tex.w & WEIGHTED_VERTICES) != 0u
            ? clusterWeightedPosition(asset, obj, cluster, j).xyz
            : mul(obj.model, clusterPosition(asset, obj, cluster, voxel, j, jointPalette)).xyz;
        points[3u * (v + j)] = pWorld.x;
        points[3u * (v + j) + 1u] = pWorld.y;
        points[3u * (v + j) + 2u] = pWorld.z;
    }
    // Native indexBufferStride is per INDEX. Pack three consecutive bytes per
    // triangle; each cluster owns an aligned region, including the last partial word.
    uint word = 0u;
    uint shift = 0u;
    uint dst = f;
    for (uint j = 0u; j < span.w; ++j) {
        uint3 t = clusterIndices(asset, cluster, voxel, j);
        for (uint k = 0u; k < 3u; ++k) {
            word |= t[k] << shift;
            shift += 8u;
            if (shift == 32u) {
                faces[dst++] = word;
                word = 0u;
                shift = 0u;
            }
        }
    }
    if (shift != 0u) faces[dst] = word;
#endif
}
