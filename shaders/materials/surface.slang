#pragma once
#include "geometry/cluster.slang"
#ifdef GI_CLUSTER_HIT
#define OBJECT_BINDING 13
#define ADDRESS_BINDING 14
#define CAMERA_BINDING 15
#else
#ifndef TRANSPARENT_SURFACE
#include "common/visibility_image.slang"
#endif
#define OBJECT_BINDING 1
#define ADDRESS_BINDING 3
#define CAMERA_BINDING 4
#endif
#include "geometry/plant_geometry.slang"

struct Item {
    Instance obj;
    uint4 refs;
    uint4 appearance;
};

struct SurfaceCamera {
    float4x4 vp;
    float4 eye;
    uint2 screen;
    uint virtualTable;
    uint surfaceMaps;
};

[[vk::binding(OBJECT_BINDING, 0)]] StructuredBuffer<Item> objectItems;
[[vk::binding(ADDRESS_BINDING, 0)]] StructuredBuffer<uint2> surfaceAddrs;
[[vk::binding(CAMERA_BINDING, 0)]] StructuredBuffer<SurfaceCamera> surfaceCameraBuf;

struct Vertex {
    float4 p;
    float4 n;
};

inline float3 barycentric(float4 clip[3], float2 ndc) {
    float3 x, y;
    for (int j = 0; j < 3; ++j) {
        x[j] = clip[j].x - ndc.x * clip[j].w;
        y[j] = clip[j].y - ndc.y * clip[j].w;
    }
    float3 b = cross(x, y);
    return b / dot(b, float3(1.0));
}

inline void surfaceTriangleWithPalette(
    Item item,
    uint primitive,
    uint2 palette,
    out float4 clip[3],
    out float3 pos[3],
    out float3 norms[3],
    out float2 uv[3],
    out uint mask
) {
    SurfaceCamera cam = surfaceCameraBuf[0];
    Instance obj = item.obj;
    uint2 vertAddr = surfaceAddrs[item.refs.x];
    uint2 idxAddr = surfaceAddrs[item.refs.y];
    uint3 tri;
    mask = 7u;
    bool deform = (obj.tex.w & WIND_DEFORM) != 0u;
    float3x3 nm = transpose(inverse3x3(mat3FromMat4(obj.model)));
    if (item.refs.w != 0u) {
        Cluster c = ((Cluster*)packU64(surfaceAddrs[item.refs.z]))[primitive >> 6u];
        uint pageSlot = c.meta.z >> 8u;
        if (pageSlot != 0u) {
            uint2 pagePtr = ((uint2*)packU64(surfaceAddrs[item.refs.w - 2u]))[pageSlot - 1u];
            vertAddr = pagePtr;
            idxAddr = pagePtr;
        }
        uint* index = (uint*)packU64(idxAddr);
        if ((c.meta.w & VOXEL_CLUSTER) != 0u) {
            uint hit = primitive & 63u;
            uint faceWord = index[c.span.z + hit / 2u];
            uint face = faceWord & 7u;
            uint* words = (uint*)packU64(vertAddr);
            PlantCell cell = loadCell(words, c.span.x, faceWord >> 3u);
            PlantBrick brick = loadBrick(words, c.span.x, (cell.location >> 6u) & 127u);
            float4 bounds = cellBounds(brick, cell.location);
            uint3 corners = voxelIndices(face, hit);
            float4x4 pose = float4x4(
                1, 0, 0, 0,
                0, 1, 0, 0,
                0, 0, 1, 0,
                0, 0, 0, 1
            );
            if (deform) {
                pose = ((float4x4*)packU64(palette))[obj.routing.w + brick.joint];
            }
            float3 normal = normalize(mul(nm, mul(mat3FromMat4(pose), cellNormal(cell, face))));
            for (uint j = 0u; j < 3u; ++j) {
                float4 wp = mul(obj.model, mul(pose, float4(voxelCorner(bounds, corners[j]), 1.0)));
                pos[j] = wp.xyz;
                clip[j] = mul(cam.vp, float4(pos[j], 1.0));
                norms[j] = normal;
                uv[j] = cell.uv;
            }
            return;
        }
        uint3 local = (uint3(index[c.span.z + (primitive & 63u)]) >> uint3(0u, 8u, 16u)) & 255u;
        if (pageSlot == 0u) {
            for (int j = 0; j < 3; ++j) tri[j] = index[c.span.x + local[j]];
        } else {
            tri = uint3(c.span.x) + local;
        }
    } else {
        uint* index = (uint*)packU64(idxAddr);
        for (int j = 0; j < 3; ++j) tri[j] = index[4u * primitive + uint(j)];
        mask = index[4u * primitive + 3u];
    }
    for (int j = 0; j < 3; ++j) {
        if ((obj.tex.w & WEIGHTED_VERTICES) != 0u) {
            WeightedVertex v = ((WeightedVertex*)packU64(vertAddr))[tri[j]];
            float4x4 transform = obj.model;
            if ((obj.tex.w & SKELETAL_POSE) != 0u) {
                transform = skeletalTransform(v, (float4x4*)packU64(palette), obj.routing.w);
            }
            float4 p = mul(transform, float4(v.p.xyz, 1.0));
            pos[j] = p.xyz;
            clip[j] = mul(cam.vp, p);
            uv[j] = float2(v.p.w, v.n.w);
            float3 n = mul(transpose(inverse3x3(mat3FromMat4(transform))), v.n.xyz);
            norms[j] = dot(n, n) > 0.0 ? normalize(n) : float3(0.0);
            continue;
        }
        if ((obj.tex.w & PLANT) != 0u) {
            WeightedVertex v = ((WeightedVertex*)packU64(vertAddr))[tri[j]];
            float4x4 pose = float4x4(
                1, 0, 0, 0,
                0, 1, 0, 0,
                0, 0, 1, 0,
                0, 0, 0, 1
            );
            if (deform) {
                pose = plantMatrix(v, (float4x4*)packU64(palette), obj.routing.w);
            }
            float4 p = mul(obj.model, mul(pose, float4(v.p.xyz, 1.0)));
            clip[j] = mul(cam.vp, p);
            pos[j] = p.xyz;
            norms[j] = normalize(mul(nm, mul(mat3FromMat4(pose), v.n.xyz)));
            uv[j] = float2(v.p.w, v.n.w);
            continue;
        }
        Vertex v = ((Vertex*)packU64(vertAddr))[tri[j]];
        float4 p = mul(obj.model, float4(v.p.xyz, 1.0));
        clip[j] = mul(cam.vp, p);
        pos[j] = p.xyz;
        float3 n = mul(nm, v.n.xyz);
        norms[j] = dot(n, n) > 0.0 ? normalize(n) : float3(0.0);
        uv[j] = float2(v.p.w, v.n.w);
    }
}

inline void surfaceTriangle(
    Item item,
    uint primitive,
    out float4 clip[3],
    out float3 pos[3],
    out float3 norms[3],
    out float2 uv[3],
    out uint mask
) {
    uint2 palette = (item.obj.tex.w & (WIND_DEFORM | SKELETAL_POSE)) != 0u
        ? surfaceAddrs[item.obj.routing.z]
        : uint2(0u, 0u);
    surfaceTriangleWithPalette(item, primitive, palette, clip, pos, norms, uv, mask);
}

// Position-only decode for motion reprojection (avoids inverse-transpose normal & UV ALU).
inline void surfaceTrianglePositionsWithPalette(
    Item item,
    uint primitive,
    uint2 palette,
    out float4 clip[3],
    out float3 pos[3]
) {
    SurfaceCamera cam = surfaceCameraBuf[0];
    Instance obj = item.obj;
    uint2 vertAddr = surfaceAddrs[item.refs.x];
    uint2 idxAddr = surfaceAddrs[item.refs.y];
    uint3 tri;
    bool deform = (obj.tex.w & WIND_DEFORM) != 0u;
    if (item.refs.w != 0u) {
        Cluster c = ((Cluster*)packU64(surfaceAddrs[item.refs.z]))[primitive >> 6u];
        uint pageSlot = c.meta.z >> 8u;
        if (pageSlot != 0u) {
            uint2 pagePtr = ((uint2*)packU64(surfaceAddrs[item.refs.w - 2u]))[pageSlot - 1u];
            vertAddr = pagePtr;
            idxAddr = pagePtr;
        }
        uint* index = (uint*)packU64(idxAddr);
        if ((c.meta.w & VOXEL_CLUSTER) != 0u) {
            uint hit = primitive & 63u;
            uint faceWord = index[c.span.z + hit / 2u];
            uint face = faceWord & 7u;
            uint* words = (uint*)packU64(vertAddr);
            PlantCell cell = loadCell(words, c.span.x, faceWord >> 3u);
            PlantBrick brick = loadBrick(words, c.span.x, (cell.location >> 6u) & 127u);
            float4 bounds = cellBounds(brick, cell.location);
            uint3 corners = voxelIndices(face, hit);
            float4x4 pose = float4x4(
                1, 0, 0, 0,
                0, 1, 0, 0,
                0, 0, 1, 0,
                0, 0, 0, 1
            );
            if (deform) {
                pose = ((float4x4*)packU64(palette))[obj.routing.w + brick.joint];
            }
            for (uint j = 0u; j < 3u; ++j) {
                float4 wp = mul(obj.model, mul(pose, float4(voxelCorner(bounds, corners[j]), 1.0)));
                pos[j] = wp.xyz;
                clip[j] = mul(cam.vp, float4(pos[j], 1.0));
            }
            return;
        }
        uint3 local = (uint3(index[c.span.z + (primitive & 63u)]) >> uint3(0u, 8u, 16u)) & 255u;
        if (pageSlot == 0u) {
            for (int j = 0; j < 3; ++j) tri[j] = index[c.span.x + local[j]];
        } else {
            tri = uint3(c.span.x) + local;
        }
    } else {
        uint* index = (uint*)packU64(idxAddr);
        for (int j = 0; j < 3; ++j) tri[j] = index[4u * primitive + uint(j)];
    }
    for (int j = 0; j < 3; ++j) {
        if ((obj.tex.w & WEIGHTED_VERTICES) != 0u) {
            WeightedVertex v = ((WeightedVertex*)packU64(vertAddr))[tri[j]];
            float4x4 transform = obj.model;
            if ((obj.tex.w & SKELETAL_POSE) != 0u) {
                transform = skeletalTransform(v, (float4x4*)packU64(palette), obj.routing.w);
            }
            float4 p = mul(transform, float4(v.p.xyz, 1.0));
            pos[j] = p.xyz;
            clip[j] = mul(cam.vp, p);
            continue;
        }
        if ((obj.tex.w & PLANT) != 0u) {
            WeightedVertex v = ((WeightedVertex*)packU64(vertAddr))[tri[j]];
            float4x4 pose = float4x4(
                1, 0, 0, 0,
                0, 1, 0, 0,
                0, 0, 1, 0,
                0, 0, 0, 1
            );
            if (deform) {
                pose = plantMatrix(v, (float4x4*)packU64(palette), obj.routing.w);
            }
            float4 p = mul(obj.model, mul(pose, float4(v.p.xyz, 1.0)));
            clip[j] = mul(cam.vp, p);
            pos[j] = p.xyz;
            continue;
        }
        Vertex v = ((Vertex*)packU64(vertAddr))[tri[j]];
        float4 p = mul(obj.model, float4(v.p.xyz, 1.0));
        clip[j] = mul(cam.vp, p);
        pos[j] = p.xyz;
    }
}

inline void surfaceTrianglePositions(
    Item item,
    uint primitive,
    out float4 clip[3],
    out float3 pos[3]
) {
    uint2 palette = (item.obj.tex.w & (WIND_DEFORM | SKELETAL_POSE)) != 0u
        ? surfaceAddrs[item.obj.routing.z]
        : uint2(0u, 0u);
    surfaceTrianglePositionsWithPalette(item, primitive, palette, clip, pos);
}
