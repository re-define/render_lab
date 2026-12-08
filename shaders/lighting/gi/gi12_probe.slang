#include "lighting/restir/restir_types.slang"
#include "lighting/gi/gi12_types.slang"
#define RESTIR_CONFIG 0
#include "lighting/restir/restir_controls.slang"

[[vk::binding(1, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(2, 0)]] StructuredBuffer<Path> paths;
[[vk::binding(3, 0)]] RWStructuredBuffer<Cell> cells;
[[vk::binding(4, 0)]] StructuredBuffer<uint> previousPixels;
[[vk::binding(5, 0)]] StructuredBuffer<Probe> last;
[[vk::binding(6, 0)]] RWStructuredBuffer<Probe> probes;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint i = dispatchThreadID.x;
    uint probesLen, probesStride;
    probes.GetDimensions(probesLen, probesStride);
    if (i >= probesLen) return;
    uint anchor = paths[i * RAYS].address.z;
    Probe q;
    q.anchor.point = float4(0.0);
    q.anchor.normalOct = float2(0.0);
    q.anchor.sky = 0.0;
    q.anchor.id = 0u;
    q.light = float4(0.0);
    if (anchor != INVALID) {
        q.anchor = surfaces[anchor];
        float3 sum = float3(0.0);
        for (uint j = 0u; j < RAYS; ++j) {
            Path p = paths[i * RAYS + j];
            uint x = p.address.x;
            uint y = p.address.y;
            float3 d1 = x == INVALID ? p.first.rgb : cells[x].firstDirect.rgb;
            if (restirCfg.controls.w > 1.5 && p.first.w > 0.0) {
                float3 d2 = y == INVALID ? p.second.rgb : cells[y].secondDirect.rgb;
                float3 transported = d2 * p.weight.rgb;
                if (x != INVALID) {
                    uint3 v = encodeLight(transported);
                    uint oldPending;
                    InterlockedAdd(cells[x].pending.w, 1u, oldPending);
                    if (oldPending < SAMPLE_CAP) {
                        InterlockedAdd(cells[x].pending.x, v.x);
                        InterlockedAdd(cells[x].pending.y, v.y);
                        InterlockedAdd(cells[x].pending.z, v.z);
                    }
                    d1 += cells[x].indirect.rgb;
                } else {
                    d1 += transported;
                }
            }
            sum += d1;
        }
        float4 previous = float4(0.0);
        if (restirCfg.viewport.w != 0u) {
            uint pixel = previousPixels[anchor];
            if (pixel != INVALID) {
                uint2 tile = uint2(pixel % screenSize.x, pixel / screenSize.x) / TILE;
                Probe old = last[tile.y * ((screenSize.x + TILE - 1u) / TILE) + tile.x];
                // Translate prior anchor into the rebased world frame; previousPixels[anchor] already
                // verified stable entity identity, so avoid rejecting on transient draw-slot ID shifts.
                if (old.anchor.id != 0u) {
                    old.anchor.point.xyz += restirCfg.rebaseShift.xyz;
                    old.anchor.id = q.anchor.id;
                    float radius = max(0.06, q.anchor.point.w * 0.035);
                    if (compatible(q.anchor, old.anchor, radius)) previous = old.light;
                }
            }
        }
        q.light = accumulate(previous, sum / float(RAYS), 1.0, 20.0);
    }
    probes[i] = q;
}
