#pragma once
#include "common/math.slang"
#include "lighting/accel/lighting_scene.slang"
#include "lighting/accel/ray_bindings.slang"
#include "lighting/restir/restir_types.slang"
#include "lighting/gi/gi12_types.slang"
#define RESTIR_CONFIG RAY_GI_CONFIG_BINDING
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_lights.slang"
#define LIGHTING_NODES RAY_GI_SW_NODES_BINDING
#define LIGHTING_TRIANGLES RAY_GI_SW_TRIANGLES_BINDING
#define SKINNED_SHADOWS
#define SCENE_HAS_DEFORMED (restirCfg.viewport.z != 0u)
#if defined(GI_SHADOW) || defined(SCENE_RAY_INLINE)
#define SCENE_RAY_HARDWARE
#ifdef PROXY_SHADOWS
#define TLAS_OFFSET RAY_TLAS_PUSH_OFFSET(RAY_GI_PROXY_BINDING_COUNT)
#define SURFACE_HITS_BINDING RAY_GI_HW_PROXY_SURFACE_HITS_BINDING
#else
#define TLAS_OFFSET RAY_TLAS_PUSH_OFFSET(RAY_GI_MEGA_BINDING_COUNT)
#define SURFACE_HITS_BINDING RAY_GI_HW_MEGA_SURFACE_HITS_BINDING
#endif
#define CACHE_BINDING RAY_GI_HW_CACHE_BINDING
#define BATCH_BINDING RAY_GI_HW_BATCH_BINDING
#define PATH_BINDING RAY_GI_HW_PATH_BINDING
#else
#define CACHE_BINDING RAY_GI_SW_CACHE_BINDING
#define BATCH_BINDING RAY_GI_SW_BATCH_BINDING
#define PATH_BINDING RAY_GI_SW_PATH_BINDING
#define SURFACE_HITS_BINDING RAY_GI_SW_SURFACE_HITS_BINDING
#endif
#define SCENE_RAY_CLOSEST
#include "lighting/accel/scene_ray_query.slang"
#include "lighting/restir/restir_visibility.slang"
#define GI_MATERIALS RAY_GI_MATERIALS_BINDING
#define GI_TEXELS RAY_GI_ATLAS_BINDING
#include "lighting/gi/gi_hit.slang"

[[vk::binding(RAY_GI_SURFACES_BINDING, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(RAY_GI_CLOCK_BINDING, 0)]] StructuredBuffer<uint4> clockBuf;
[[vk::binding(CACHE_BINDING, 0)]] RWStructuredBuffer<Cell> cells;
[[vk::binding(BATCH_BINDING, 0)]] RWStructuredBuffer<Samples> batches;
[[vk::binding(PATH_BINDING, 0)]] RWStructuredBuffer<Path> paths;
[[vk::binding(SURFACE_HITS_BINDING, 0)]] StructuredBuffer<uint4> surfaceHits;

#ifndef GI_SHADOW
groupshared uint anchorPixel;

inline uint3 getNumWorkGroups() {
    return spirv_asm {
        result = OpLoad $$uint3 builtin(NumWorkgroups : uint3);
    };
}
#endif

inline uint packSnorm4x8(float4 v) {
    int4 s = int4(round(clamp(v, -1.0, 1.0) * 127.0));
    uint4 u = asuint(s) & 0xFFu;
    return u.x | (u.y << 8u) | (u.z << 16u) | (u.w << 24u);
}

struct Interaction {
    float3 point;
    float3 normal;
    uint material;
    float3 albedo;
    float3 emission;
    bool leaf;
    float skyVisibility;
};

inline bool intersectScreen(float3 o, float3 d, out Interaction hit) {
    hit = (Interaction)0;
    float maxDist = restirCfg.reprojection.z;
    if (maxDist <= 0.0) return false;
    static const int STEPS = 7;
    for (int s = 1; s <= STEPS; ++s) {
        float fracStep = float(s) / float(STEPS);
        float t = maxDist * (0.06 + 0.94 * fracStep * fracStep);
        float3 samplePos = o + d * t;
        float4 clip = mul(restirCfg.viewProjection, float4(samplePos, 1.0));
        if (clip.w <= 1e-4) break;
        float3 ndc = clip.xyz / clip.w;
        if (any(ndc.xy < float2(-1.0)) || any(ndc.xy >= float2(1.0)) || ndc.z <= 0.0 || ndc.z >= 1.0) {
            break;
        }
        uint2 px = min(uint2((ndc.xy * 0.5 + 0.5) * float2(screenSize)), screenSize - 1u);
        uint idx = indexAt(px);
        Surface surf = surfaces[idx];
        if (surf.id == 0u) continue;
        float depthDiff = clip.w - surf.point.w;
        float thickness = 0.035 + 0.16 * (t / maxDist);
        if (depthDiff > 0.004 && depthDiff < thickness) {
            float3 hitPos = surf.point.xyz;
            float3 delta = hitPos - o;
            float hitDist = length(delta);
            if (hitDist < 0.012 || hitDist > maxDist * 1.15) continue;
            if (dot(delta / hitDist, d) < 0.965) continue;
            uint4 meta = surfaceHits[idx];
            if (meta.y == 0xffffffffu) continue;
            float3 n = surfaceNormal(surf);
            HitMaterial m = hitMaterial(meta.y);
            if (dot(n, d) > 0.0) {
                if (m.tex.w == 0u) continue;
                n = -n;
            }
            float2 uv = unpackHalf2x16(meta.x);
            HitResponse response = shadeGiHit(uv, unpackHalf2x16(meta.z), meta.w, m, -dot(n, d));
            bool leaf = asuint(m.diffuse.w) == 3u;
            float sky = receiverSky(n, leaf, uv.x);
            hit.point = hitPos;
            hit.normal = n;
            hit.material = meta.y;
            hit.albedo = response.diffuse;
            hit.emission = response.emission;
            hit.leaf = leaf;
            hit.skyVisibility = sky;
            return true;
        }
    }
    return false;
}

inline bool intersectWorld(float3 o, float3 d, out Interaction hit) {
    hit = (Interaction)0;
    SceneRayHit h;
    if (!rayClosest(o, d, 10000.0, h)) return false;
    HitMaterial m = hitMaterial(h.material);
    float3 n = h.normal;
    if (dot(n, d) > 0.0) {
        if (m.tex.w == 0u) return false;
        n = -n;
    }
    HitResponse response = shadeGiHit(h.uv, h.secondaryUv, h.tint, m, -dot(n, d));
    bool leaf = asuint(m.diffuse.w) == 3u;
    float sky = receiverSky(n, leaf, h.uv.x);
    hit.point = o + h.distance * d;
    hit.normal = n;
    hit.material = h.material;
    hit.albedo = response.diffuse;
    hit.emission = response.emission;
    hit.leaf = leaf;
    hit.skyVisibility = sky;
    return true;
}

inline bool traceBounce(float3 o, float3 d, out Interaction hit) {
    if (intersectScreen(o, d, hit)) return true;
    return intersectWorld(o, d, hit);
}

// At secondary vertices use the same light table, incident-light target and reservoir
// normalization as primary ReSTIR DI. Small authored light lists can be enumerated exactly.
inline float3 outgoingDirect(Interaction h, uint slot, bool second, inout uint seed, inout Reservoir r) {
    if (restirCfg.options.y == 0u || all(h.albedo == float3(0.0))) return h.emission;
    Surface s = makeReceiver(float4(h.point, 1.0), h.normal, 1u, h.leaf, h.skyVisibility);
    float3 base = h.emission + h.albedo * restirCfg.canopySky.rgb * h.skyVisibility;

    uint count = min(restirCfg.options.y, min(restirCfg.options.z, 8u));
    for (uint i = 0u; i < count; ++i) {
        uint lamp = count == restirCfg.options.y ? i : sampleLight(seed);
        float target = luma(incident(s, lamp));
        offer(r, lamp, target * float(restirCfg.options.y), 1u, target, seed);
    }
    if (slot != INVALID && restirCfg.options.y > count) {
        Reservoir old = second ? cells[slot].secondLamp : cells[slot].firstLamp;
        reuse(r, old, s, 4u * count, seed);
    }
    if (r.target == 0.0) return base;
    return base + h.albedo * visibleLight(s, r.light, seed, 1u, 0.004) * normalization(r);
}

inline uint findCell(Interaction h, uint tick) {
    int3 p = int3(floor(h.point / 0.16)) + restirCfg.worldVoxelOrigin.xyz;
    uint n = packSnorm4x8(float4(round(h.normal * 4.0) / 4.0, 0.0));
    uint key = max(1u, hash(hash(uint(p.x)) ^ hash(uint(p.y) + 89u) ^ hash(uint(p.z) + 197u) ^ hash(n) ^ hash(h.material + 911u)));
    uint cellsLen, cellsStride;
    cells.GetDimensions(cellsLen, cellsStride);
    uint mask = cellsLen - 1u;
    for (uint i = 0u; i < 12u; ++i) {
        uint slot = (hash(key) + i) & mask;
        uint previous;
        InterlockedCompareExchange(cells[slot].tag.x, 0u, key, previous);
        if (previous == 0u || previous == key) {
            InterlockedMax(cells[slot].tag.y, tick);
            return slot;
        }
    }
    return INVALID;
}

inline void recordDirect(uint slot, float3 value, bool second, uint path) {
    if (slot == INVALID) return;
    uint3 v = encodeLight(value);
    if (second) {
        InterlockedMin(batches[slot].representative.y, path);
        uint oldCount;
        InterlockedAdd(batches[slot].second.w, 1u, oldCount);
        if (oldCount >= SAMPLE_CAP) return;
        InterlockedAdd(batches[slot].second.x, v.x);
        InterlockedAdd(batches[slot].second.y, v.y);
        InterlockedAdd(batches[slot].second.z, v.z);
    } else {
        InterlockedMin(batches[slot].representative.x, path);
        uint oldCount;
        InterlockedAdd(batches[slot].first.w, 1u, oldCount);
        if (oldCount >= SAMPLE_CAP) return;
        InterlockedAdd(batches[slot].first.x, v.x);
        InterlockedAdd(batches[slot].first.y, v.y);
        InterlockedAdd(batches[slot].first.z, v.z);
    }
}

#ifdef GI_SHADOW
[shader("raygeneration")]
void main() {
    uint2 launchId = DispatchRaysIndex().xy;
    uint2 launchSize = DispatchRaysDimensions().xy;
    uint2 tile = uint2(launchId.x / RAYS, launchId.y);
    uint lane = launchId.x % RAYS;
    uint columns = launchSize.x / RAYS;
    uint anchorPixel;
#else
[shader("compute")]
[numthreads(8, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint lane : SV_GroupIndex) {
    uint2 tile = groupID.xy;
    uint columns = getNumWorkGroups().x;
    if (lane == 0u)
#endif
    {
        uint2 start = tile * TILE;
        anchorPixel = INVALID;
        uint best = INVALID;
        for (uint i = 0u; i < TILE * TILE; ++i) {
            uint2 q = start + uint2(i % TILE, i / TILE);
            if (any(q >= screenSize)) continue;
            uint pixel = indexAt(q);
            int2 delta = int2(q - start) * 2 - int2(int(TILE) - 1, int(TILE) - 1);
            uint distance2 = uint(delta.x * delta.x + delta.y * delta.y);
            if (surfaces[pixel].id != 0u && distance2 < best) {
                anchorPixel = pixel;
                best = distance2;
            }
        }
    }
#ifndef GI_SHADOW
    GroupMemoryBarrierWithGroupSync();
#endif
    uint4 frame = clockBuf[0];
    uint path = (tile.y * columns + tile.x) * RAYS + lane;
    Path p;
    p.address = uint4(INVALID, INVALID, anchorPixel, 0u);
    p.first = float4(0.0);
    p.second = float4(0.0);
    p.firstLamp = emptyReservoir();
    p.secondLamp = emptyReservoir();
    p.weight = float4(0.0);
    if (anchorPixel != INVALID) {
        Surface a = surfaces[anchorPixel];
        uint seed = hash(hash(frame.x + 1171u) ^ hash(path + 719u));
        float r = sqrt(random(seed));
        uint tileId = path / RAYS;
        uint rotationSeed = hash(tileId + hash(frame.x + 2671u));
        float angle = TAU * ((float(lane) + random(seed)) / float(RAYS) + random(rotationSeed));
        float3 normal = surfaceNormal(a);
        float3 tangent = normalize(cross(abs(normal.y) < 0.98 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), normal));
        float3 d = r * (cos(angle) * tangent + sin(angle) * cross(normal, tangent)) + sqrt(1.0 - r * r) * normal;
        Interaction h;
        if (traceBounce(a.point.xyz + normal * 0.004, d, h)) {
            if (restirCfg.controls.w < 2.5) p.address.x = findCell(h, frame.x);
            p.first = float4(outgoingDirect(h, p.address.x, false, seed, p.firstLamp), 1.0);
            recordDirect(p.address.x, p.first.rgb, false, path);
            // Half of first hits trace one more cosine-weighted ray. Use a separate RNG
            // stream so the first-bounce samples match between both comparison modes.
            if (restirCfg.controls.w > 1.5 && restirCfg.controls.w < 2.5 && any(h.albedo > float3(0.0)) && random(seed) < 0.5) {
                p.weight = float4(h.albedo * 2.0, 0.0);
                float3 next = cosineDirection(h.normal, seed);
                Interaction h2;
                if (traceBounce(h.point + h.normal * 0.004, next, h2)) {
                    p.address.y = findCell(h2, frame.x);
                    p.second = float4(outgoingDirect(h2, p.address.y, true, seed, p.secondLamp), 1.0);
                    recordDirect(p.address.y, p.second.rgb, true, path);
                }
            }
        }
    }
    paths[path] = p;
}
