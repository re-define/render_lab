#pragma once

inline bool pageVisibility(float3 q, uint level, out float result) {
    result = 1.0;
    int2 base;
    float2 weight;
    if (!footprint(q.xy, level, base, weight)) return false;
    uint side = shadowFrameBuf[0].limits.y;
    uint depth = orderedDepth(q.z + 0.025 + 0.7 * pageWidth(level) / float(side));
    float visibility[4];
    for (int i = 0; i < 4; ++i) {
        int2 texel = base + int2(i & 1, i >> 1);
        uint slot = shadowPages[virtualTexel(texel, level)];
        if (slot == 0u) return false;
        visibility[i] = 1.0;
        if (slot != VSM_LIT) {
            uint2 p = uint2(texel) % side;
            uint address = ((slot - 1u) * side + p.y) * side + p.x;
            if (shadowDepths[address] > depth) visibility[i] = 0.57;
        }
    }
    result = lerp(
        lerp(visibility[0], visibility[1], weight.x),
        lerp(visibility[2], visibility[3], weight.x),
        weight.y
    );
    return true;
}

inline float sampleShadow(float3 w, out bool parent, out bool covered) {
    float3 q = mul(shadowFrameBuf[0].worldToSun, float4(w, 1.0)).xyz;
    uint first = firstLevel(q.xy);
    for (uint l = first; l < VSM_LEVELS; ++l) {
        float visibility;
        if (!pageVisibility(q, l, visibility)) continue;
        parent = first != l;
        covered = true;
        return visibility;
    }
    parent = false;
    covered = false;
    return 1.0;
}

// Keep the filter fixed in world space. Only its continuous distance to the eye changes the
// relative weights, including the outer ring which gradually gives way to sky visibility.
inline float sampleContinuousShadow(float3 w, out bool parent, out bool inside, out bool covered) {
    ShadowFrameData light = shadowFrameBuf[0];
    float3 q = mul(light.worldToSun, float4(w, 1.0)).xyz;
    float2 offset = abs(q.xy - light.viewCenter.xy);
    float distanceToEye = max(offset.x, offset.y);
    float edge = float(light.limits.x) * 0.5 - 1.0;
    inside = distanceToEye < edge * pageWidth(VSM_LEVELS - 1u);
    covered = false;
    parent = false;
    if (!inside) return 1.0;
    uint first = firstLevel(q.xy);
    float result = 0.0;
    float remaining = 1.0;
    for (uint l = first; l < VSM_LEVELS; ++l) {
        float sampleValue;
        if (!pageVisibility(q, l, sampleValue)) continue;
        if (!covered) parent = l != first;
        covered = true;
        float weight = 1.0 - smoothstep(edge - 1.0, edge, distanceToEye / pageWidth(l));
        result += remaining * weight * sampleValue;
        remaining *= 1.0 - weight;
        if (remaining <= 0.0) break;
    }
    return result + remaining;
}
