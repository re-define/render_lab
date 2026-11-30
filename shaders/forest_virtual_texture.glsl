// Descriptor words are first tile ID, virtual resolution, tile interior, pinned tail resolution.
layout(binding=9,std430) readonly buffer Textures { uvec4 textures[]; };
vec3 fetchVirtual(Unit page, uvec2 p) {
    return texelFetch(tileAtlas, ivec2(uvec2(page.pad & 65535u, page.pad >> 16) + p), 0).rgb;
}
vec3 virtualMip(uint textureIndex, vec2 uv, uint mip, out uint used) {
    uvec4 desc = textures[textureIndex];
    uint start = desc.x;
    for (uint level = 0u; ; ++level) {
        uint size = max(1u, desc.y >> level);
        uint side = (size + desc.z - 1u) / desc.z;
        if (level >= mip) {
            vec2 pos = clamp(uv, 0., .99999994) * float(size);
            uvec2 tile = uvec2(pos) / desc.z;
            uint id = start + tile.y * side + tile.x;
            Unit page = units[id];
            bool pinned = size <= desc.w;
            if (!pinned) {
                wantTile(id, 65536u >> (level - mip));
                if (level == mip && textureIndex == 0u) atomicOr(totals[9], 1u << (id-desc.x));
            }
            if (pinned || page.level != 0u) {
                if (!pinned && textureIndex == 0u) atomicOr(totals[10], 1u << (id-desc.x));
                used = level;
                vec2 local = pos - vec2(tile * desc.z) + .5;
                uvec2 q = uvec2(local);
                vec2 t = fract(local);
                return mix(mix(fetchVirtual(page,q),fetchVirtual(page,q+uvec2(1,0)),t.x),
                           mix(fetchVirtual(page,q+uvec2(0,1)),fetchVirtual(page,q+uvec2(1)),t.x),t.y);
            }
        }
        start += side * side;
    }
}
vec3 sampleVirtual(uint textureIndex, vec2 uv, float lod, out bool fine) {
    uint last = uint(findMSB(textures[textureIndex].y));
    lod = clamp(lod, 0., float(last));
    uint used, parent;
    vec3 a = virtualMip(textureIndex, uv, uint(lod), used);
    fine = (textures[textureIndex].y >> used) > textures[textureIndex].w;
    float w = fract(lod);
    if(w == 0.) return a;
    vec3 b = virtualMip(textureIndex, uv, min(uint(lod)+1u,last), parent);
    return mix(a,b,w);
}
