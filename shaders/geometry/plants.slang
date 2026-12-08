#include "geometry/cluster_scene.slang"

// UE5-style Shared Species Cyclic Wind Pose Bank (compact 48 B/bone object-space BonePose).
// Evaluates K = WIND_BANK_PHASES (32) cyclic phases per unique plant bone hierarchy so trunk
// and canopy assemblies sharing the same PlantBone rig automatically share one slice in VRAM.

[[vk::binding(0, 0)]] StructuredBuffer<uint2> rigBoneAddrs;
// Layout per unique species rig: (bankBase, boneCount, 0, 0)
[[vk::binding(1, 0)]] StructuredBuffer<uint4> rigDescs;
[[vk::binding(2, 0)]] StructuredBuffer<View> cameraBuf;
[[vk::binding(3, 0)]] RWStructuredBuffer<BonePose> poseBank;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> counters;

struct Params {
    [[vk::offset(20)]] uint rigCount;
};
[[vk::push_constant]] Params p;

inline BonePose swayPose3x4(float3 pivot, float angle, float heading) {
    float s = sin(angle);
    float c = cos(angle);
    float k = 1.0 - c;
    float x = cos(heading);
    float z = sin(heading);
    float3 r0 = float3(c + x * x * k, -z * s, x * z * k);
    float3 r1 = float3(z * s, c, -x * s);
    float3 r2 = float3(z * x * k, x * s, c + z * z * k);
    float3 t = pivot - float3(dot(r0, pivot), dot(r1, pivot), dot(r2, pivot));
    BonePose pose;
    pose.r0 = float4(r0, t.x);
    pose.r1 = float4(r1, t.y);
    pose.r2 = float4(r2, t.z);
    return pose;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    uint idx = workIndex(groupID, groupThreadID);
    uint totalSlices = p.rigCount * WIND_BANK_PHASES;
    if (idx >= totalSlices) return;
    uint rigIdx = idx / WIND_BANK_PHASES;
    uint phaseSlot = idx % WIND_BANK_PHASES;
    uint4 desc = rigDescs[rigIdx];
    uint bankBase = desc.x;
    uint count = desc.y;
    if (count == 0u) return;

    View view = cameraBuf[0];
    float wind = view.settings.w;
    float time = view.settings.z;
    uint outBase = bankBase + phaseSlot * count;
    Bone* boneData = (Bone*)(packU64(rigBoneAddrs[rigIdx]) + 16ull);

    if (wind > 0.0) {
        uint dummy;
        InterlockedAdd(counters[0], 1u, dummy);
        InterlockedAdd(counters[1], count, dummy);
        float phase = (float(phaseSlot) / float(WIND_BANK_PHASES)) * TWO_PI;
        float heading = 0.55 + 0.35 * sin(phase);
        for (uint i = 0u; i < count; ++i) {
            Bone bone = boneData[i];
            uint parent = asuint(bone.pivotParent.w);
            float gust = 0.72 * sin(time * 1.83 + phase + 0.38 * float(i))
                       + 0.28 * sin(time * 3.83 + 2.0 * phase + 0.63 * float(i));
            BonePose pose = swayPose3x4(bone.pivotParent.xyz, wind * bone.motion.x * gust, heading);
            if (parent != NONE) pose = mulBonePose(poseBank[outBase + parent], pose);
            poseBank[outBase + i] = pose;
        }
    } else {
        BonePose ident = identityBonePose();
        for (uint i = 0u; i < count; ++i) {
            poseBank[outBase + i] = ident;
        }
    }
}
