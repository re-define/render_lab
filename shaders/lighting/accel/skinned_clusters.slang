#include "common/math.slang"

struct ClusterDesc {
    uint firstTri;
    uint triCount;
    uint vertCount;
    uint remapOffset;
    uint idxWordOffset;
    uint pad0;
    uint pad1;
    uint pad2;
};

inline uint2 advanceAddr(uint2 address, uint offset) {
    uint low = address.x + offset;
    return uint2(low, address.y + uint(low < address.x));
}

// Bit 31 = VK_CLUSTER_ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT_NV (4 << 29).
static const uint CLUSTER_GEOM_OPAQUE = 0x80000000u;
// Truncate bottom 8 mantissa bits of f32 vertex positions (bits [18..24]).
static const uint CLUSTER_POS_TRUNCATE = 8u << 18u;

#ifdef BUILD_TEMPLATES

[[vk::binding(0, 0)]] StructuredBuffer<ClusterDesc> descs;
// ptr[0] = localIndices device address
[[vk::binding(1, 0)]] StructuredBuffer<uint2> ptr;
// 18 uints (72 bytes) per VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> templateRecords;

struct TemplateParams {
    [[vk::offset(12)]] uint templateCount;
};
[[vk::push_constant]] TemplateParams p;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= p.templateCount) return;
    ClusterDesc d = descs[i];
    uint base = 18u * i;
    // Exact vulkan_core.h layout (72 bytes):
    // [0] clusterID
    // [1] clusterFlags
    // [2] bitfields0: triCount:9 | vertCount:9 | posTruncate:6 | indexType(1=8bit):4 | ommType(1):4
    // [3] baseGeometryIndexAndGeometryFlags (bit 31 = OPAQUE)
    // [4] indexBufferStride:16 (=1) | vertexBufferStride:16 (=0, topology-only template)
    // [5] geomIdxStride:16 | ommIdxStride:16
    // [6..7] indexBuffer
    // [8..17] vertexBuffer, geomIdxBuf, ommArray, ommIdxBuf, bboxLimit = 0
    templateRecords[base + 0u] = d.firstTri;
    templateRecords[base + 1u] = 0u;
    templateRecords[base + 2u] = d.triCount | (d.vertCount << 9u) | CLUSTER_POS_TRUNCATE | 0x11000000u;
    templateRecords[base + 3u] = CLUSTER_GEOM_OPAQUE;
    templateRecords[base + 4u] = 1u;
    templateRecords[base + 5u] = 0u;
    uint2 idxAddr = advanceAddr(ptr[0], 4u * d.idxWordOffset);
    templateRecords[base + 6u] = idxAddr.x;
    templateRecords[base + 7u] = idxAddr.y;
    for (uint k = 8u; k < 18u; ++k) {
        templateRecords[base + k] = 0u;
    }
}

#else

struct RayVertex {
    float4 positionU;
    float4 normalV;
};

struct InstJob {
    uint surfaceIndex;
    uint templateIndex;
    uint dstVertexOffset;
    uint pad;
};

struct BottomDesc {
    uint firstCluster;
    uint clusterCount;
    uint pad0;
    uint pad1;
};

[[vk::binding(0, 0)]] StructuredBuffer<ClusterDesc> descs;
[[vk::binding(1, 0)]] StructuredBuffer<uint> vertexRemap;
[[vk::binding(2, 0)]] StructuredBuffer<InstJob> jobs;
[[vk::binding(3, 0)]] StructuredBuffer<BottomDesc> bottoms;
// Address table (follow_pointees = true): entry[s] = surface[s].vertices + vertex_offset * 32
[[vk::binding(4, 0)]] StructuredBuffer<uint2> surfaceVertexPtrs;
[[vk::binding(5, 0)]] StructuredBuffer<uint2> templateAddresses;
// buildPtr[0] = instVertices base, buildPtr[1] = instAddresses base
[[vk::binding(6, 0)]] StructuredBuffer<uint2> buildPtr;
[[vk::binding(7, 0)]] RWStructuredBuffer<float> instVertices;
// 8 uints (32 bytes) per VkClusterAccelerationStructureInstantiateClusterInfoNV
[[vk::binding(8, 0)]] RWStructuredBuffer<uint4> instRecords;
// 4 uints (16 bytes) per VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV
[[vk::binding(9, 0)]] RWStructuredBuffer<uint4> bottomRecords;

struct InstParams {
    [[vk::offset(40)]] uint jobCount;
    uint bottomCount;
};
[[vk::push_constant]] InstParams p;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < p.bottomCount) {
        BottomDesc b = bottoms[i];
        bottomRecords[i] = uint4(
            b.clusterCount,
            8u,
            advanceAddr(buildPtr[1], 8u * b.firstCluster)
        );
    }
    if (i >= p.jobCount) return;
    InstJob job = jobs[i];
    ClusterDesc d = descs[job.templateIndex];
    RayVertex* src = (RayVertex*)packU64(surfaceVertexPtrs[job.surfaceIndex]);
    uint vBase = job.dstVertexOffset;
    for (uint j = 0u; j < d.vertCount; ++j) {
        float3 pos = src[vertexRemap[d.remapOffset + j]].positionU.xyz;
        instVertices[3u * (vBase + j) + 0u] = pos.x;
        instVertices[3u * (vBase + j) + 1u] = pos.y;
        instVertices[3u * (vBase + j) + 2u] = pos.z;
    }
    // Exact vulkan_core.h layout (32 bytes):
    // word0: [clusterIdOffset=0, geometryIndexOffset=0, templateAddr.lo, templateAddr.hi]
    // word1: [vertexBuf.startAddr.lo, vertexBuf.startAddr.hi, stride.lo=12, stride.hi=0]
    instRecords[2u * i + 0u] = uint4(0u, 0u, templateAddresses[job.templateIndex]);
    instRecords[2u * i + 1u] = uint4(advanceAddr(buildPtr[0], 12u * vBase), 12u, 0u);
}

#endif
