#ifdef SCATTER

static const uint ROW_GROUPS = 32768u;

[[vk::binding(0, 0)]] StructuredBuffer<uint2> instAddresses;
[[vk::binding(1, 0)]] StructuredBuffer<uint> instTargets;
[[vk::binding(2, 0)]] StructuredBuffer<uint> instCountBuf;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint2> selected;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    uint k = (groupID.x + ROW_GROUPS * groupID.y) * 64u + groupThreadID.x;
    if (k >= instCountBuf[0]) return;
    selected[instTargets[k]] = instAddresses[k];
}

#elif defined(FINALIZE)

#include "common/math.slang"

static const uint ROW_GROUPS = 32768u;

struct CacheData {
    uint2 base;
    uint stride;
    uint generation;
    uint frameToken;
    uint prevFrameToken;
    uint pad0;
    uint pad1;
};

// Layout: [0..1] = uvec4 head, [2 + i] = uvec2 jobs[i]
[[vk::binding(0, 0)]] StructuredBuffer<uint2> jobsBuf;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> points;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> faces;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint4> words;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint4> metadata;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> counters;
[[vk::binding(6, 0)]] StructuredBuffer<uint2> ptr;
[[vk::binding(7, 0)]] StructuredBuffer<CacheData> cacheBuf;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint2> destinations;
[[vk::binding(9, 0)]] RWStructuredBuffer<uint2> selected;
// Layout: [0]=builds, [1]=vertexHead, [2]=faceHead, [3]=overflowHead,
//         [4]=tplBuilds, [5]=tplFaceHead, [6]=instCount, [7]=maxTplFaces, [8]=maxInst, [9]=maxTplSlots
[[vk::binding(10, 0)]] StructuredBuffer<uint> changes;
[[vk::binding(11, 0)]] RWStructuredBuffer<uint4> bottomBuf;
#ifdef SHADOW_TEMPLATES
[[vk::binding(12, 0)]] RWStructuredBuffer<uint> tplCountBuf;
[[vk::binding(13, 0)]] RWStructuredBuffer<uint> instCountBuf;
[[vk::binding(14, 0)]] RWStructuredBuffer<uint> instScatterArgs;
struct Params {
    [[vk::offset(60)]] uint maxClusters;
};
#else
struct Params {
    [[vk::offset(48)]] uint maxClusters;
};
#endif
[[vk::push_constant]] Params p;

inline uint2 advance(uint2 address, uint offset) {
    uint low = address.x + offset;
    return uint2(low, address.y + uint(low < address.x));
}

inline uint2 addressFor(uint id) {
    CacheData cache = cacheBuf[0];
    uint64_t addr = packU64(cache.base) + uint64_t(id) * uint64_t(cache.stride);
    return uint2(uint(addr), uint(addr >> 32ull));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    if (dispatchThreadID.x != 0u) return;
    uint4 head = uint4(jobsBuf[0], jobsBuf[1]);
    uint activeCount = min(head.x, p.maxClusters);
    // A single degenerate triangle makes an entirely empty shadow cut legal.
    points[0] = 0.0;
    points[1] = 0.0;
    points[2] = 0.0;
    faces[0] = 0u;
    words[0] = uint4(0u, 0u, 1u | (1u << 9u) | 0x11000000u, 0u);
    words[1] = uint4(1u | (12u << 16u), 0u, advance(ptr[1], 0u));
    words[2] = uint4(advance(ptr[0], 0u), 0u, 0u);
    words[3] = uint4(0u, 0u, 0u, 0u);
    destinations[0] = addressFor(0u);
    selected[0] = addressFor(0u);
    metadata[0] = uint4(0xffff0000u, 0u, 0u, 0u);
    counters[0] = activeCount + 1u;
    counters[11] = changes[0] - 1u;
    counters[13] = changes[1] - 1u;
    counters[14] = changes[2] - 1u;
    counters[18] = head.w;
    bottomBuf[0] = uint4(activeCount + 1u, 8u, ptr[2]);
#ifdef SHADOW_TEMPLATES
    uint tplCount = min(changes[4], changes[9]);
    uint instCount = min(changes[6], changes[8]);
    tplCountBuf[0] = tplCount;
    instCountBuf[0] = instCount;
    if (instCount > 0u) {
        uint groups = (instCount + 63u) / 64u;
        instScatterArgs[0] = min(groups, ROW_GROUPS);
        instScatterArgs[1] = (groups + ROW_GROUPS - 1u) / ROW_GROUPS;
        instScatterArgs[2] = 1u;
    } else {
        instScatterArgs[0] = 0u;
        instScatterArgs[1] = 1u;
        instScatterArgs[2] = 1u;
    }
    counters[24] = tplCount;
    counters[25] = instCount;
#endif
}

#else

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
// Layout: [0]=builds, [1]=vertexHead, [2]=faceHead, [3]=overflowHead,
//         [4]=tplBuilds, [5]=tplFaceHead, [6]=instCount, [7]=maxTplFaces, [8]=maxInst, [9]=maxTplSlots
[[vk::binding(18, 0)]] RWStructuredBuffer<uint> changes;

#ifdef SHADOW_TEMPLATES
[[vk::binding(19, 0)]] RWStructuredBuffer<uint> tplStamps;
[[vk::binding(20, 0)]] StructuredBuffer<CacheData> tplCacheBuf;
[[vk::binding(21, 0)]] RWStructuredBuffer<uint> tplFaces;
// 18 uints (72 bytes) per VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV
[[vk::binding(22, 0)]] RWStructuredBuffer<uint> tplRecords;
[[vk::binding(23, 0)]] RWStructuredBuffer<uint2> tplDestinations;
// 8 uints (32 bytes) per VkClusterAccelerationStructureInstantiateClusterInfoNV
[[vk::binding(24, 0)]] RWStructuredBuffer<uint4> instRecords;
[[vk::binding(25, 0)]] RWStructuredBuffer<uint> instTargets;
struct Params {
    [[vk::offset(104)]] uint persistentCount;
    uint pooled;
    uint maxClusters;
    uint maxVertices;
    uint maxTriangles;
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
// Bit 31 of VkClusterAccelerationStructureGeometryIndexAndGeometryFlagsNV:
// geometry_flags occupies bits [29..32], and VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT_NV = 4.
static const uint CLUSTER_GEOM_OPAQUE = 0x80000000u;

groupshared uint sCounters[6]; // [verts, tris, offscreen, trans, voxel, poseInv]
#ifdef SHADOW_TEMPLATES
groupshared uint sVertPrefix[64];
groupshared uint sInstPrefix[64];
groupshared uint sBaseVert;
groupshared uint sBaseInst;
#endif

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

#ifdef SHADOW_TEMPLATES
inline uint2 tplAddressFor(uint tplSlot) {
    CacheData cache = tplCacheBuf[0];
    uint64_t addr = packU64(cache.base) + uint64_t(tplSlot) * uint64_t(cache.stride);
    return uint2(uint(addr), uint(addr >> 32ull));
}

inline void emitTemplateRecord(uint dstTpl, uint tplSlot, uint triangles, uint vertices, uint tplFace, uint vertex) {
    // Exact vulkan_core.h VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV (72 bytes):
    // Keep full f32 precision (posTruncate = 0) and supply real 3D vertices (stride 12, bboxLimit = 0)
    // so the driver pre-optimizes internal triangle BVH layout inside the cached template.
    uint base = 18u * dstTpl;
    tplRecords[base + 0u] = 0u; // clusterID = 0; instantiation adds clusterIdOffset = metaId
    tplRecords[base + 1u] = 0u;
    tplRecords[base + 2u] = triangles | (vertices << 9u) | 0x11000000u;
    tplRecords[base + 3u] = CLUSTER_GEOM_OPAQUE;
    tplRecords[base + 4u] = 1u | (12u << 16u);
    tplRecords[base + 5u] = 0u;
    uint2 idxAddr = advance(ptr[3], 4u * tplFace);
    tplRecords[base + 6u] = idxAddr.x;
    tplRecords[base + 7u] = idxAddr.y;
    uint2 vertAddr = advance(ptr[0], 12u * vertex);
    tplRecords[base + 8u] = vertAddr.x;
    tplRecords[base + 9u] = vertAddr.y;
    [unroll]
    for (uint k = 10u; k < 18u; ++k) {
        tplRecords[base + k] = 0u;
    }
    tplDestinations[dstTpl] = tplAddressFor(tplSlot);
}
#endif

inline void record(uint slot, uint id, uint triangles, uint vertices, uint face, uint vertex, bool opaque) {
    // VkClusterAccelerationStructureBuildTriangleClusterInfoNV, 64 bytes.
    // Keep full f32 precision for world-space shadow vertices so thin foliage never self-shadows from quantization.
    words[4u * slot] = uint4(
        id,
        0u,
        triangles | (vertices << 9u) | 0x11000000u,
        opaque ? CLUSTER_GEOM_OPAQUE : 0u
    );
    words[4u * slot + 1u] = uint4(1u | (12u << 16u), 0u, advance(ptr[1], 4u * face));
    words[4u * slot + 2u] = uint4(advance(ptr[0], 12u * vertex), 0u, 0u);
    words[4u * slot + 3u] = uint4(0u, 0u, 0u, 0u);
    destinations[slot] = addressFor(id);
}

inline void writeVertex(uint vIndex, float3 pos) {
    uint base = 3u * vIndex;
    points[base + 0u] = pos.x;
    points[base + 1u] = pos.y;
    points[base + 2u] = pos.z;
}

inline void poseClusterVertices(Asset asset, Instance obj, Cluster cluster, bool voxel, uint v) {
    uint4 span = cluster.span;
    if ((obj.tex.w & WEIGHTED_VERTICES) != 0u) {
        for (uint j = 0u; j < span.y; ++j) {
            writeVertex(v + j, clusterWeightedPosition(asset, obj, cluster, j).xyz);
        }
        return;
    }
    bool deform = (obj.tex.w & WIND_DEFORM) != 0u;
    uint2 vPtr = clusterVertPtr(asset, cluster);
    if (voxel) {
        // Compute brick load + world*joint matrix once per brick and emit 8 corners per cell directly.
        uint* bWords = (uint*)packU64(vPtr);
        uint cellBase = span.x + 1u + 8u * bWords[span.x];
        uint cellStart = cluster.meta.w >> 1u;
        uint cellCount = span.y >> 3u;
        uint cachedBrick = 0xffffffffu;
        PlantBrick brick;
        float4x4 worldPose = obj.model;
        for (uint c = 0u; c < cellCount; ++c) {
            uint location = bWords[cellBase + 6u * (cellStart + c) + 5u];
            uint brickIdx = (location >> 6u) & 127u;
            if (brickIdx != cachedBrick) {
                cachedBrick = brickIdx;
                brick = loadBrick(bWords, span.x, brickIdx);
                worldPose = deform ? mul(obj.model, jointPalette[obj.routing.w + brick.joint]) : obj.model;
            }
            float4 bounds = cellBounds(brick, location);
            float3 center = mul(worldPose, float4(bounds.xyz, 1.0)).xyz;
            float3 ex = matCol(worldPose, 0).xyz * bounds.w;
            float3 ey = matCol(worldPose, 1).xyz * bounds.w;
            float3 ez = matCol(worldPose, 2).xyz * bounds.w;
            float3 zm = center - ez;
            float3 zp = center + ez;
            float3 ym0 = zm - ey;
            float3 yp0 = zm + ey;
            float3 ym1 = zp - ey;
            float3 yp1 = zp + ey;
            uint baseV = v + (c << 3u);
            writeVertex(baseV + 0u, ym0 - ex);
            writeVertex(baseV + 1u, ym0 + ex);
            writeVertex(baseV + 2u, yp0 - ex);
            writeVertex(baseV + 3u, yp0 + ex);
            writeVertex(baseV + 4u, ym1 - ex);
            writeVertex(baseV + 5u, ym1 + ex);
            writeVertex(baseV + 6u, yp1 - ex);
            writeVertex(baseV + 7u, yp1 + ex);
        }
        return;
    }
    bool paged = (cluster.meta.z >> 8u) != 0u;
    uint* idxStream = paged ? (uint*)0 : assetIndices(asset);
    if ((obj.tex.w & PLANT) != 0u) {
        WeightedVertex* verts = (WeightedVertex*)packU64(vPtr);
        for (uint j = 0u; j < span.y; ++j) {
            uint vi = paged ? (span.x + j) : idxStream[span.x + j];
            WeightedVertex vertex = verts[vi];
            float4 pLocal = float4(vertex.p.xyz, 1.0);
            float3 pObj = vertex.p.xyz;
            if (deform) {
                float3 skinned = float3(0.0);
                [unroll]
                for (uint k = 0u; k < 4u; ++k) {
                    float w = vertex.weights[k];
                    if (w != 0.0) {
                        skinned += w * mul(jointPalette[obj.routing.w + vertex.joints[k]], pLocal).xyz;
                    }
                }
                pObj = skinned;
            }
            writeVertex(v + j, mul(obj.model, float4(pObj, 1.0)).xyz);
        }
        return;
    }
    float4* plainVerts = (float4*)packU64(vPtr);
    for (uint j = 0u; j < span.y; ++j) {
        uint vi = paged ? (span.x + j) : idxStream[span.x + j];
        writeVertex(v + j, mul(obj.model, float4(plainVerts[2u * vi].xyz, 1.0)).xyz);
    }
}

inline void packIndicesInto(Asset asset, Cluster cluster, bool voxel, uint triCount, RWStructuredBuffer<uint> dstBuf, uint dstStart) {
    // Native indexBufferStride is per INDEX. Pack three consecutive bytes per
    // triangle; each cluster owns an aligned region, including the last partial word.
    uint word = 0u;
    uint shift = 0u;
    uint dst = dstStart;
    for (uint j = 0u; j < triCount; ++j) {
        uint3 t = clusterIndices(asset, cluster, voxel, j);
        [unroll]
        for (uint k = 0u; k < 3u; ++k) {
            word |= t[k] << shift;
            shift += 8u;
            if (shift == 32u) {
                dstBuf[dst++] = word;
                word = 0u;
                shift = 0u;
            }
        }
    }
    if (shift != 0u) dstBuf[dst] = word;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint3 groupID : SV_GroupID,
    uint3 groupThreadID : SV_GroupThreadID
) {
    uint tid = groupThreadID.x;
    if (tid < 6u) {
        sCounters[tid] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint4 head = uint4(jobsBuf[0], jobsBuf[1]);
    uint i = workIndex(groupID, groupThreadID);
    bool active = i < min(head.x, p.maxClusters);

    uint2 job = uint2(0u, 0u);
    bool forceCoverage = false;
    Instance obj;
    Asset asset;
    Cluster cluster;
    uint4 span = uint4(0u, 0u, 0u, 0u);
    bool voxel = false;
    uint4 range = uint4(0u, 0u, 0u, 0u);
    uint2 transition = uint2(0xffff0000u, 0u);
    bool opaqueCluster = true;
    float wind = 0.0;
    uint windPhase = 0u;
    bool useTemplate = false;
    uint tplSlot = 0u;

    if (active) {
        job = jobsBuf[2u + i];
        forceCoverage = (job.y & 0x80000000u) != 0u;
        job.y &= 0x7fffffffu;
        obj = instances[job.x];
        asset = assets[obj.routing.z];
        cluster = assetClusters(asset)[job.y];
        span = cluster.span;
        voxel = (cluster.meta.w & VOXEL_CLUSTER) != 0u;
        range = ranges[2u * obj.routing.z];
        View view = cameraBuf[0];
        transition = forceCoverage ? uint2(0xffff0000u, obj.routing.y) : clusterFade(asset, obj, cluster, view);
        opaqueCluster = (transition.x == 0xffff0000u);

        uint sDummy;
        InterlockedAdd(sCounters[0], span.y, sDummy);
        InterlockedAdd(sCounters[1], span.w, sDummy);
        if (outsideFrustum(mul(view.vp, obj.model), cluster.sphere)) InterlockedAdd(sCounters[2], 1u, sDummy);
        if (!opaqueCluster) InterlockedAdd(sCounters[3], 1u, sDummy);
        if (voxel) InterlockedAdd(sCounters[4], 1u, sDummy);

        if ((obj.tex.w & WIND_DEFORM) != 0u) {
            wind = plantWindWeight(obj, assetTree(asset)[0].geometry, view);
            if (wind > 0.0) {
                windPhase = asuint(view.settings.z);
            }
        }
#ifdef SHADOW_TEMPLATES
        uint tplBase = ranges[2u * obj.routing.z + 1u].x;
        bool animated = (wind > 0.0) || ((obj.tex.w & SKELETAL_POSE) != 0u);
        useTemplate = opaqueCluster && animated && (tplBase != 0xffffffffu);
        if (useTemplate) {
            tplSlot = tplBase + job.y;
            InterlockedAdd(sCounters[5], 1u, sDummy);
        }
#endif
    }

#ifdef SHADOW_TEMPLATES
    // Workgroup-reduced allocation of vertex spans and instantiation slots for animated opaque clusters.
    uint laneVerts = (active && useTemplate) ? span.y : 0u;
    sVertPrefix[tid] = laneVerts;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint offset = 1u; offset < 64u; offset <<= 1u) {
        uint add = tid >= offset ? sVertPrefix[tid - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        sVertPrefix[tid] += add;
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 63u) {
        uint totalVerts = sVertPrefix[63];
        if (totalVerts > 0u) {
            InterlockedAdd(changes[1], totalVerts, sBaseVert);
        } else {
            sBaseVert = 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint instV = sBaseVert + sVertPrefix[tid] - laneVerts;
    bool fitInst = active && useTemplate && (instV + span.y <= p.maxVertices);
    uint laneInst = fitInst ? 1u : 0u;
    sInstPrefix[tid] = laneInst;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint offset = 1u; offset < 64u; offset <<= 1u) {
        uint add = tid >= offset ? sInstPrefix[tid - offset] : 0u;
        GroupMemoryBarrierWithGroupSync();
        sInstPrefix[tid] += add;
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 63u) {
        uint totalInst = sInstPrefix[63];
        if (totalInst > 0u) {
            InterlockedAdd(changes[6], totalInst, sBaseInst);
        } else {
            sBaseInst = 0u;
        }
    }
    GroupMemoryBarrierWithGroupSync();
#else
    GroupMemoryBarrierWithGroupSync();
#endif

    // Flush workgroup-reduced counters once per 64-thread workgroup.
    if (tid < 6u) {
        uint val = sCounters[tid];
        if (val != 0u) {
            static const uint counterMap[6] = { 1u, 2u, 3u, 4u, 5u, 9u };
            uint dummy;
            InterlockedAdd(counters[counterMap[tid]], val, dummy);
        }
    }

    if (!active) return;

#ifdef SHADOW_TEMPLATES
    if (useTemplate) {
        uint maxInst = changes[8];
        uint instSlot = sBaseInst + sInstPrefix[tid] - laneInst;
        if (!fitInst || instSlot >= maxInst) {
            selected[i + 1u] = addressFor(0u);
            return;
        }
        poseClusterVertices(asset, obj, cluster, voxel, instV);
        // Lazy per-prototype template cache: 0 atomics on steady frames; single winner per cold cluster.
        CacheData tplCache = tplCacheBuf[0];
        if (tplStamps[tplSlot] != tplCache.generation) {
            uint prevGen;
            InterlockedExchange(tplStamps[tplSlot], tplCache.generation, prevGen);
            if (prevGen != tplCache.generation) {
                uint tf;
                InterlockedAdd(changes[5], span.w, tf);
                uint dstTpl;
                InterlockedAdd(changes[4], 1u, dstTpl);
                if (tf + span.w <= changes[7] && dstTpl < changes[9]) {
                    packIndicesInto(asset, cluster, voxel, span.w, tplFaces, tf);
                    emitTemplateRecord(dstTpl, tplSlot, span.w, span.y, tf, instV);
                }
            }
        }
        uint metaId = (p.maxClusters + 1u) + instSlot;
        metadata[metaId] = uint4(transition, job.y, obj.mr.w);
        instRecords[2u * instSlot + 0u] = uint4(metaId, 0u, tplAddressFor(tplSlot));
        instRecords[2u * instSlot + 1u] = uint4(advance(ptr[0], 12u * instV), 12u, 0u);
        instTargets[instSlot] = i + 1u;
        selected[i + 1u] = addressFor(0u);
        return;
    }
#endif

    // Static / non-wind / transitioning explicit CLAS cache path.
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
        uint h2 = mix32(asuint(col1.y) ^ mix32(asuint(col2.x)) ^ asuint(col2.z));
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
    metadata[id] = uint4(transition, job.y, obj.mr.w);
    selected[i + 1u] = addressFor(id);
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
    poseClusterVertices(asset, obj, cluster, voxel, v);
    packIndicesInto(asset, cluster, voxel, span.w, faces, f);
}

#endif
