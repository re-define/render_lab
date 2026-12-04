// Shared with RenderInstance::gpu_model and Targets::material_rows. Both strides use std430.
struct SceneModel {
    mat4 model;
    uvec4 data; // maximum scale, low/high transform revision, surface flags
    uvec4 appearance; // packed tint, stable entity ID (lo, hi), ink policy
};
struct SceneMaterial {
    vec4 color;
    vec4 params;
    uvec4 tex;
    uvec4 routing; uvec4 mr;
};

// Both geometry paths produce the same final object appearance.
void applyAppearance(inout vec4 color, inout uint flags, uvec4 value) {
    color.rgb *= unpackUnorm4x8(value.x).rgb;
    if ((value.w & 3u) == 1u) flags |= 65536u;
    if ((value.w & 3u) == 2u) flags &= ~65537u;
}
