#version 460
layout(location=0) in vec2 uv;
layout(location=1) in float light;
layout(location=2) flat in uint material;
layout(location=0) out uvec2 visibility;
layout(location=3) flat in float coverage;
#include "forest_coverage.glsl"
void main(){
    vec2 scaled=uv*vec2(512.,64.);
    float footprint=max(length(dFdx(scaled)),length(dFdy(scaled)));
    uint lod=uint(clamp(log2(max(1.,footprint))*16.,0.,144.));
    if(outsideCoverage(coverage,gl_FragCoord.xy))discard;
    visibility=uvec2((lod<<16)|material|(uint(clamp(light,0.,1.)*255.)<<8),packHalf2x16(uv));
}
