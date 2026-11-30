#define RESTIR_CONFIG 8
#include "restir_controls.glsl"
layout(set=0,binding=9,std430) readonly buffer DiffuseBounce { vec4 diffuseBounce[]; };
vec3 diffuseIrradiance(uint pixel) {
    return controls.w>0. ? diffuseBounce[pixel].rgb : vec3(0.);
}
