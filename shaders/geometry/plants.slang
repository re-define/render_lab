#include "geometry/cluster_scene.slang"

[[vk::binding(2, 0)]] StructuredBuffer<View> cameraBuf;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4x4> transforms;
#ifdef PREVIOUS
struct PreviousPlant {
    float4x4 model;
    float4 scale;
};
[[vk::binding(4, 0)]] StructuredBuffer<PreviousPlant> models;
#else
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> counters;
#endif

struct Params {
    [[vk::offset(20)]] uint count;
#ifndef PREVIOUS
    uint includeOffscreen;
#endif
};
[[vk::push_constant]] Params p;

inline float4x4 sway(float3 pivot, float angle, float heading) {
    float s = sin(angle);
    float c = cos(angle);
    float k = 1.0 - c;
    float x = cos(heading);
    float z = sin(heading);
    float3x3 orientation = mat3FromCols(
        float3(c + x * x * k, z * s, z * x * k),
        float3(-z * s, c, x * s),
        float3(x * z * k, -x * s, c + z * z * k)
    );
    float3 t = pivot - mul(orientation, pivot);
    return mat4FromCols(
        float4(matCol(orientation, 0), 0.0),
        float4(matCol(orientation, 1), 0.0),
        float4(matCol(orientation, 2), 0.0),
        float4(t, 1.0)
    );
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    uint index = workIndex(groupID, groupThreadID);
    if (index >= p.count) return;
    Instance obj = instances[index];
    if ((obj.tex.w & PLANT) == 0u) return;
    View view = cameraBuf[0];
    Asset asset = assets[obj.routing.z];
    float4 bounds = assetTree(asset)[0].geometry;
    // The palette is read by the currently visible geometry.
#ifndef PREVIOUS
    if (p.includeOffscreen == 0u)
#endif
        if (outsideFrustum(mul(view.vp, obj.model), bounds)) return;
#ifdef PREVIOUS
    obj.model = models[index].model;
    obj.params.z = models[index].scale.x;
#endif
    float wind = plantWindWeight(obj, bounds, view);
    bool windy = wind > 0.0;
    uint count = assetBoneCount(asset).x;
#ifndef PREVIOUS
    if (windy) {
        uint dummy;
        InterlockedAdd(counters[0], 1u, dummy);
        InterlockedAdd(counters[1], count, dummy);
    }
#endif
    float3 origin = matCol(obj.model, 3).xyz;
    float time = view.settings.z;
    float phase = dot(origin.xz, float2(0.27, 0.34)) + view.foliage.w;
    Bone* boneData = assetBones(asset);
    for (uint i = 0u; i < count; ++i) {
        Bone bone = boneData[i];
        uint parent = asuint(bone.pivotParent.w);
        float4x4 pose = float4x4(
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0
        );
        if (windy) {
            float gust = 0.72 * sin(time * 1.83 + phase + 0.38 * float(i))
                       + 0.28 * sin(time * 3.83 + phase * 0.65 + 0.63 * float(i));
            pose = sway(bone.pivotParent.xyz, wind * bone.motion.x * gust, 0.55 + phase * 0.15);
            if (parent != NONE) pose = mul(transforms[obj.routing.w + parent], pose);
        }
        transforms[obj.routing.w + i] = pose;
    }
}
