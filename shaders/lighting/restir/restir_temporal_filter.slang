#include "lighting/restir/restir_types.slang"
#define RESTIR_CONFIG 1
#define RESTIR_HISTORY 2
#include "lighting/restir/restir_controls.slang"
#include "lighting/restir/restir_history.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Surface> surfaces;
[[vk::binding(3, 0)]] StructuredBuffer<Radiance> raw;
[[vk::binding(4, 0)]] RWStructuredBuffer<Radiance> filtered;
[[vk::binding(5, 0)]] StructuredBuffer<uint> oldPixels;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= screenSize)) return;
    uint i = indexAt(xy);
    Radiance current = raw[i];
    Surface s = surfaces[i];
    uint oldIndex = restirCfg.viewport.w != 0u ? oldPixels[i] : 0xffffffffu;
    if (oldIndex != 0xffffffffu) {
        Previous old = loadPrevious(oldIndex);
        float2 total = float2(0.0);
        float n = 0.0;
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                int2 p = int2(xy) + int2(x, y);
                if (!inScreen(p)) continue;
                uint j = indexAt(uint2(p));
                if (!compatible(s, surfaces[j], 0.05 + 0.013 * s.point.w)) continue;
                total += float2(raw[j].color.w, raw[j].moments.x);
                n += 1.0;
            }
        }
        float2 moments = total / max(n, 1.0);
        float sigma = sqrt(max(moments.y - moments.x * moments.x, 0.0)) + 0.025;
        // Limit old energy when newly visible or when different samples expose an edge.
        float maxOld = moments.x + 4.0 * sigma;
        float scale = min(1.0, maxOld / max(old.color.w, 1e-5));
        float age = min(old.moments.y + 1.0, 24.0);
        float alpha = max(1.0 / age, 0.095);
        current.color = lerp(old.color * scale, current.color, alpha);
        current.moments.x = lerp(old.moments.x * scale * scale, current.moments.x, alpha);
        current.moments.y = age;
        current.moments.z = max(current.moments.x - current.color.w * current.color.w, 0.0);
    }
    filtered[i] = current;
}
