#version 460
#extension GL_EXT_mesh_shader : require
layout(location=0) perprimitiveEXT flat in uvec2 id;
layout(location=1) in vec2 uv;
layout(location=0) out uvec2 visibility;
layout(binding=2,std430) readonly buffer Atlas { uint texels[]; };
layout(binding=3,std430) readonly buffer Mask { uvec4 region; float factor; float cutoff; };
void main() {
    if ((region.w & 1u) == 0u && gl_FrontFacing == ((region.w & 2u) != 0u)) discard;
    uvec2 p = min(uvec2(fract(uv) * vec2(region.yz)), region.yz - 1u);
    float alpha = unpackUnorm4x8(texels[region.x + p.y * region.y + p.x]).a * factor;
    if (alpha < cutoff) discard;
    visibility = id;
}
