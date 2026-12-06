#include "common/math.slang"
#include "materials/surface.slang"
#include "common/motion.slang"

struct MotionViewData {
    float4x4 inverseVP;
    float4x4 previousVP;
    float2 jitter;
    uint hasPreviousView;
    uint sameProjection;
};

struct PreviousSurface {
    float4x4 transform;
    uint4 info;
};

[[vk::binding(2, 0)]] Texture2D<float> depthImage;
[[vk::binding(5, 0)]] RWStructuredBuffer<MotionSample> samples;
[[vk::binding(6, 0)]] StructuredBuffer<MotionViewData> motionViewBuf;
[[vk::binding(7, 0)]] StructuredBuffer<PreviousSurface> previousObjects;
[[vk::binding(8, 0)]] StructuredBuffer<uint2> previousAddr;

static const uint RIGID = 1u;
static const uint SKINNED = 2u;
static const uint WIND = 3u;
static const uint UNAVAILABLE = 4u;
static const uint CLUSTER_SKIN = 5u;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    SurfaceCamera cam = surfaceCameraBuf[0];
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= cam.screen)) return;
    MotionViewData mv = motionViewBuf[0];
    uint i = xy.y * cam.screen.x + xy.x;
    float2 size = float2(cam.screen);
    float2 center = float2(xy) + 0.5;
    float2 ndc = center * 2.0 / size - 1.0;
    uint2 id = visibilityAt(xy);
    float depth = depthImage.Load(int3(int2(xy), 0)).x;
    float4 world = mul(mv.inverseVP, float4(ndc, depth, 1.0));
    MotionSample sampleValue;
    sampleValue.offset = float2(0.0);
    sampleValue.previousDepth = -1.0;
    sampleValue.previousTag = 0u;
    sampleValue.currentTag = 0u;
    sampleValue.flags = 0u;
    if (id.x != 0u) {
        Item item = objectItems[id.x - 1u];
        PreviousSurface prior = previousObjects[id.x - 1u];
        uint surfaceType = SURFACE_ORDINARY;
        if (item.refs.w != 0u) {
            Cluster cluster = ((Cluster*)packU64(surfaceAddrs[item.refs.z]))[id.y >> 6u];
            surfaceType = (cluster.meta.w & VOXEL_CLUSTER) != 0u ? SURFACE_VOXEL : SURFACE_CLUSTER_TRIANGLE;
        }
        sampleValue.currentTag = prior.info.x | surfaceType;
        if ((item.obj.tex.w & TEMPORAL_REACTIVE) != 0u) sampleValue.flags |= MOTION_REACTIVE;
        uint kind = prior.info.z;
        if (prior.info.y == 0u || kind == UNAVAILABLE) {
            samples[i] = sampleValue;
            return;
        }
        if (kind == CLUSTER_SKIN && matCol(((float4x4*)packU64(previousAddr[prior.info.w]))[item.obj.routing.w], 3).w == 0.0) {
            samples[i] = sampleValue;
            return;
        }
        sampleValue.previousTag = prior.info.y | surfaceType;
        if (kind == 0u && mv.sameProjection != 0u) {
            // Exactly zero even on distant static surfaces and across jitter phases.
            sampleValue.previousDepth = depth;
            samples[i] = sampleValue;
            return;
        } else if (kind == RIGID) {
            world = mul(prior.transform, world);
            sampleValue.flags |= MOTION_TRACKED;
        } else if (kind == SKINNED || kind == WIND || kind == CLUSTER_SKIN) {
            float4 clip[3];
            float3 positions[3];
            float3 normals[3];
            float2 uv[3];
            uint mask;
            surfaceTriangle(item, id.y, clip, positions, normals, uv, mask);
            float3 b = barycentric(clip, ndc);
            if (kind == CLUSTER_SKIN) {
                surfaceTriangleWithPalette(item, id.y, previousAddr[prior.info.w], clip, positions, normals, uv, mask);
            } else if (kind == WIND) {
                item.obj.model = prior.transform;
                item.obj.tex.w |= WIND_DEFORM;
                surfaceTriangleWithPalette(item, id.y, previousAddr[prior.info.w], clip, positions, normals, uv, mask);
                sampleValue.flags |= MOTION_WIND;
            } else {
                uint* indices = (uint*)packU64(surfaceAddrs[item.refs.y]);
                float4* previous = (float4*)packU64(previousAddr[prior.info.w]);
                for (uint c = 0u; c < 3u; ++c) {
                    float4 previousVertex = previous[indices[4u * id.y + c]];
                    if (previousVertex.w == 0.0) {
                        samples[i] = sampleValue;
                        return;
                    }
                    positions[c] = previousVertex.xyz;
                }
            }
            world = float4(interp3(positions, b), 1.0);
            sampleValue.flags |= MOTION_TRACKED;
        }
    } else {
        if (mv.hasPreviousView == 0u || mv.sameProjection != 0u) {
            sampleValue.previousDepth = mv.hasPreviousView != 0u ? 0.0 : -1.0;
            samples[i] = sampleValue;
            return;
        }
        // A sky sample follows camera rotation around the eye.
        world = float4(world.xyz - cam.eye.xyz * world.w, 0.0);
    }
    float4 old = mul(mv.previousVP, world);
    if (old.w > 0.0 && !any(isinf(old)) && !any(isnan(old))) {
        float z = id.x == 0u ? 0.0 : old.z / old.w;
        if (z >= -0.000001 && z <= 1.000001) {
            sampleValue.offset = clamp((old.xy / old.w * 0.5 + 0.5) * size - center + mv.jitter, -size, size);
            sampleValue.previousDepth = clamp(z, 0.0, 1.0);
        }
    }
    samples[i] = sampleValue;
}
