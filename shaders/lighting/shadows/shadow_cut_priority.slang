#include "geometry/cluster_scene.slang"
#include "lighting/shadows/shadow_cut.slang"

struct CostEntry {
    uint x;
    uint y;
    uint z;
    uint w;
};

[[vk::binding(2, 0)]] StructuredBuffer<View> cameraBuf;
[[vk::binding(3, 0)]] RWStructuredBuffer<CostEntry> costs;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint2> masks;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> choices;
[[vk::binding(6, 0)]] StructuredBuffer<RootCut> roots;

struct Params {
    [[vk::offset(28)]] uint count;
};
[[vk::push_constant]] Params p;

groupshared uint binsLo[64];
groupshared uint binsHi[64];

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID, uint groupIndex : SV_GroupIndex) {
    uint lane = groupIndex;
    uint tile = linearGroup(groupID);
    if (tile >= ((p.count + 63u) / 64u)) return;
    binsLo[lane] = 0u;
    binsHi[lane] = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint i = workIndex(groupID, groupThreadID);
    if (i < p.count) choices[i] = costs[i].x != 0u ? CUT_TARGET : CUT_OMITTED;
    if (i < p.count && costs[i].x != 0u) {
        Instance obj = instances[i];
        CostEntry entry = costs[i];
        uint4 target = uint4(entry.x, entry.y, entry.z, entry.w);
        uint3 baseline = roots[obj.routing.z].nativeCost.xyz;
        if (target.w == 0u && all(target.xyz <= baseline)) baseline = target.xyz;
        // This decides whether the ordinary native-root cut can cover every caster.
        uint costLen, costStride;
        costs.GetDimensions(costLen, costStride);
        uint total = costLen - 1u;
        uint x, y, z, dummy;
        InterlockedAdd(costs[total].x, baseline.x, x);
        InterlockedAdd(costs[total].y, baseline.y, y);
        InterlockedAdd(costs[total].z, baseline.z, z);
        if (x > 0xffffffffu - baseline.x || y > 0xffffffffu - baseline.y || z > 0xffffffffu - baseline.z) {
            InterlockedOr(costs[total].w, 1u, dummy);
        }
        View view = cameraBuf[0];
        float4 sphere = assetTree(assets[obj.routing.z])[0].geometry;
        float3 center = mul(obj.model, float4(sphere.xyz, 1.0)).xyz;
        float r = sphere.w * obj.params.z;
        float pixels = r * view.eyeFocal.w / max(view.settings.y, length(center - view.eyeFocal.xyz) - r);
        // Four bands per octave of projected radius. Active offscreen casters participate.
        uint band = uint(clamp((log2(max(pixels, 0.0001)) + 5.0) * 4.0, 0.0, 63.0));
        uint bit = 1u << (lane & 31u);
        if ((lane >> 5u) == 0u) {
            InterlockedOr(binsLo[band], bit, dummy);
        } else {
            InterlockedOr(binsHi[band], bit, dummy);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    masks[tile * 64u + lane] = uint2(binsLo[lane], binsHi[lane]);
}
