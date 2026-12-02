#version 460
#extension GL_EXT_mesh_shader : require
layout(location=0) perprimitiveEXT flat in uvec2 id;
layout(binding=2,std430) readonly buffer Palette { vec4 colors[]; };
layout(location=0) out vec4 color;
void main() {
    color = colors[id.x - 1u];
}
