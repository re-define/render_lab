#include "geometry/cluster_scene.slang"
#include "lighting/shadows/shadow_cut.slang"

[[vk::binding(2, 0)]] StructuredBuffer<RootCut> roots;
[[vk::binding(3, 0)]] StructuredBuffer<uint4> costs;
[[vk::binding(4, 0)]] StructuredBuffer<uint2> bins;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> choices;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> stats;

struct Params {
    [[vk::offset(28)]] uint pages;
    uint vertices;
    uint triangles;
    uint tiles;
};
[[vk::push_constant]] Params p;

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    uint3 remaining = uint3(p.pages, p.vertices, p.triangles);
    uint costLen, costStride;
    costs.GetDimensions(costLen, costStride);
    uint4 demand = costs[costLen - 2u];
    if (demand.w == 0u && all(demand.xyz <= remaining)) {
        stats[22] = demand.x;
        return;
    }
    uint4 nativeDemand = costs[costLen - 1u];
    bool useCheapRoots = nativeDemand.w != 0u || any(nativeDemand.xyz > remaining);
    uint coarse = 0u;
    uint full = 0u;
    uint omitted = 0u;
    uint sourceRoots = 0u;
    // Preserve the native cut when its coverage fits. Under pressure reserve the
    // cheaper source triangle cut first, then buy target detail, then native roots.
    // Stable bands keep a tier change from racing another instance's reservation.
    for (uint phase = 0u; phase < (useCheapRoots ? 3u : 2u); ++phase) {
        for (int band = 63; band >= 0; --band) {
            for (uint tile = 0u; tile < p.tiles; ++tile) {
                uint2 mask = bins[tile * 64u + uint(band)];
                for (uint word = 0u; word < 2u; ++word) {
                    uint bits = word == 0u ? mask.x : mask.y;
                    while (bits != 0u) {
                        uint lane = firstbitlow(bits);
                        bits &= bits - 1u;
                        uint i = tile * 64u + word * 32u + lane;
                        uint4 cost = costs[i];
                        RootCut root = roots[instances[i].routing.z];
                        bool separate = useCheapRoots && root.nativeIds.x != root.sourceIds.x;
                        uint baseline = separate ? CUT_SOURCE : CUT_NATIVE;
                        uint3 baseCost = separate ? root.sourceCost.xyz : root.nativeCost.xyz;
                        bool affordable = cost.w == 0u && all(cost.xyz <= remaining);
                        if (phase == 0u) {
                            bool rootFits = baseCost.x != 0u && all(baseCost <= remaining);
                            if (!rootFits && separate && all(root.nativeCost.xyz <= remaining)) {
                                rootFits = true;
                                baseline = CUT_NATIVE;
                                baseCost = root.nativeCost.xyz;
                            }
                            if (affordable && (!rootFits || all(cost.xyz <= baseCost))) {
                                choices[i] = CUT_TARGET;
                                remaining -= cost.xyz;
                                ++full;
                            } else if (rootFits) {
                                choices[i] = baseline;
                                remaining -= baseCost;
                                ++coarse;
                                if (baseline == CUT_SOURCE) ++sourceRoots;
                            } else {
                                choices[i] = CUT_OMITTED;
                                ++omitted;
                            }
                        } else {
                            uint held = choices[i];
                            if (held != CUT_SOURCE && held != CUT_NATIVE) continue;
                            uint3 available = remaining + (held == CUT_SOURCE ? root.sourceCost.xyz : root.nativeCost.xyz);
                            if (phase == 1u && cost.w == 0u && all(cost.xyz <= available)) {
                                choices[i] = CUT_TARGET;
                                remaining = available - cost.xyz;
                                --coarse;
                                ++full;
                                if (held == CUT_SOURCE) --sourceRoots;
                            } else if (phase == 2u && held == CUT_SOURCE && all(root.nativeCost.xyz <= available)) {
                                choices[i] = CUT_NATIVE;
                                remaining = available - root.nativeCost.xyz;
                                --sourceRoots;
                            }
                        }
                    }
                }
            }
        }
    }
    stats[19] = omitted;
    stats[20] = coarse;
    stats[21] = full;
    stats[22] = p.pages - remaining.x;
    stats[23] = sourceRoots;
}
