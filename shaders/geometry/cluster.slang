#pragma once
#include "common/math.slang"
#include "common/frustum.slang"

struct Instance {
    float4x4 model;
    float4 color;
    float4 params;
    uint4 tex;
    uint4 routing;
    uint4 mr;
};

struct Cluster {
    uint4 span;
    float4 sphere;
    uint4 meta;
};

struct Group {
    float4 sphere;
    float error;
    uint level;
    uint firstCluster;
    uint clusterCount;
};

struct Node {
    float4 geometry;
    float4 projection;
    uint children;
    uint first;
    uint group;
    float error;
};

struct View {
    float4x4 vp;
    float4 eyeFocal;
    uint4 screen;
    float4 settings;
    float4 foliage;
    float4 casterRays[2];
    float4x4 inverseVP;
    float4 jitter;
};

static const uint LIGHT_EMITTER = 8192u;
static const uint NONE = 0xffffffffu;
static const uint PLANT = 64u;
static const uint WEIGHTED_VERTICES = 16384u;
static const uint SKELETAL_POSE = 32768u;
static const uint HAS_VOXEL = 256u;
static const uint GEOMETRY_VIEW = 512u;
static const uint TEMPORAL_REACTIVE = 1024u;
static const uint VOXEL_CLUSTER = 1u;
static const uint GROUP_RESIDENT = 256u;
static const uint WIND_BANK_PHASES = 32u;

inline uint2 cameraCoverage(Instance obj, uint2 transition) {
    uint regional = obj.routing.x;
    if ((regional & 0x80000000u) == 0u) return transition;
    float weight = float(regional & 65535u) / 65535.0;
    return uint2(packUnorm2x16(unpackUnorm2x16(transition.x) * weight), (regional >> 16u) & 32767u);
}

inline bool foliageLod(Instance inst) {
    return (inst.tex.w & (PLANT | HAS_VOXEL)) == (PLANT | HAS_VOXEL);
}

inline float refinementWeight(float error, float4 sphere, Instance inst, View view) {
    if (view.settings.x == 0.0 || error >= 3.4028234e38) return 1.0;
    float distanceToSphere = length(mul(inst.model, float4(sphere.xyz, 1.0)).xyz - view.eyeFocal.xyz) - sphere.w * inst.params.z;
    float distance = max(view.settings.y, distanceToSphere);
    float numerator = error * inst.params.z * view.eyeFocal.w;
    if (!foliageLod(inst)) return float(numerator > view.settings.x * distance);
    float target = view.foliage.x;
    return smoothstep(0.82 * target, 1.18 * target, numerator / distance);
}

// A caster outside a receiver plane cannot cast inside it if every direction
// away from this emitter remains outside. Keeping extra casters is conservative.
inline bool outsideCasterVolume(float4x4 model, float4 sphere, View view) {
    float4x4 clip = mul(view.vp, model);
    if (!outsideFrustum(clip, sphere)) return false;
    if (view.foliage.y == 0.0) return true;
    if (view.foliage.z < 0.0) {
        float3 center = mul(model, float4(sphere.xyz, 1.0)).xyz;
        float radius = sphere.w * max(max(length(matCol(model, 0).xyz), length(matCol(model, 1).xyz)), length(matCol(model, 2).xyz));
        return length(center - view.eyeFocal.xyz) - radius > 52.0;
    }
    float4 planes[6] = {
        view.vp[3] + view.vp[0],
        view.vp[3] - view.vp[0],
        view.vp[3] + view.vp[1],
        view.vp[3] - view.vp[1],
        view.vp[2],
        view.vp[3] - view.vp[2]
    };
    uint rejected = 0u;
    uint lights = uint(view.foliage.z);
    for (uint i = 0u; i < 6u; ++i) {
        if (!outsidePlane(mul(planes[i], model), sphere)) continue;
        for (uint j = 0u; j < lights; ++j) {
            float4 ray = view.casterRays[j];
            if (dot(planes[i].xyz, ray.xyz) < -ray.w * length(planes[i].xyz)) rejected |= 1u << j;
        }
    }
    return lights > 0u && rejected == ((1u << lights) - 1u);
}
