#pragma once

inline void evaluateShadow(uint2 xy) {
    uint i = indexAt(xy);
    uint seed = hash(i + hash(restirHistoryFrame().x + 70759u));
    Surface s = surfaces[i];
    float3 color = float3(0.0);
    if (s.id != 0u && restirCfg.options.y != 0u) {
        if (restirCfg.options.x == 0u) {
            uint light = sampleLight(seed);
            color = visibleLight(s, light, seed, 1u, 0.012) * float(restirCfg.options.y);
        } else if (restirCfg.options.x == 3u) {
            seed = hash(i + 20947u);
            uint count = min(restirCfg.options.y, restirCfg.options.w);
            for (uint j = 0u; j < count; ++j) {
                uint lo = j * restirCfg.options.y / count;
                uint hi = (j + 1u) * restirCfg.options.y / count;
                uint light = lo + min(uint(random(seed) * float(hi - lo)), hi - lo - 1u);
                color += visibleLight(s, light, seed, 16u, 0.012) * float(hi - lo);
            }
        } else {
            Reservoir r = selected[i];
            if (r.target > 0.0) color = visibleLight(s, r.light, seed, 1u, 0.012) * normalization(r);
        }
    }
    if (s.id != 0u) color += restirCfg.canopySky.rgb * skyVisibility(s);
    raw[i] = measure(color);
}
