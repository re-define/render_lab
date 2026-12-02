bool pageVisibility(vec3 q, uint level, out float result) {
    ivec2 base;
    vec2 weight;
    if (!footprint(q.xy, level, base, weight)) return false;
    uint side = light.limits.y;
    uint depth = orderedDepth(q.z + .025 + .7 * pageWidth(level) / float(side));
    float visibility[4];
    for (int i = 0; i < 4; ++i) {
        ivec2 texel = base + ivec2(i & 1, i >> 1);
        uint slot = shadowPages[virtualTexel(texel, level)];
        if (slot == 0u) return false;
        visibility[i] = 1.;
        if (slot != VSM_LIT) {
            uvec2 p = uvec2(texel) % side;
            uint address = ((slot - 1u) * side + p.y) * side + p.x;
            if (shadowDepths[address] > depth) visibility[i] = .57;
        }
    }
    result = mix(mix(visibility[0], visibility[1], weight.x),
                 mix(visibility[2], visibility[3], weight.x), weight.y);
    return true;
}

float sampleShadow(vec3 w, out bool parent, out bool covered) {
    vec3 q = (light.worldToSun * vec4(w, 1.)).xyz;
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
    return 1.;
}

// Keep the filter fixed in world space. Only its continuous distance to the eye changes the
// relative weights, including the outer ring which gradually gives way to sky visibility.
float sampleContinuousShadow(vec3 w, out bool parent, out bool inside, out bool covered) {
    vec3 q = (light.worldToSun * vec4(w, 1.)).xyz;
    vec2 offset = abs(q.xy - light.viewCenter.xy);
    float distanceToEye = max(offset.x, offset.y);
    float edge = float(light.limits.x) * .5 - 1.;
    inside = distanceToEye < edge * pageWidth(VSM_LEVELS - 1u);
    covered = false;
    parent = false;
    if (!inside) return 1.;
    uint first = firstLevel(q.xy);
    float result = 0.;
    float remaining = 1.;
    for (uint l = first; l < VSM_LEVELS; ++l) {
        float sampleValue;
        if (!pageVisibility(q, l, sampleValue)) continue;
        if (!covered) parent = l != first;
        covered = true;
        float weight = 1. - smoothstep(edge - 1., edge, distanceToEye / pageWidth(l));
        result += remaining * weight * sampleValue;
        remaining *= 1. - weight;
        if (remaining <= 0.) break;
    }
    return result + remaining;
}
