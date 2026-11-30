#version 460
#extension GL_EXT_mesh_shader : require
#include "forest_brick.glsl"
layout(location=0) perprimitiveEXT flat in uvec4 packet;
layout(location=0) out uvec2 visibility;
layout(depth_greater) out float gl_FragDepth;
#define STREAM_BRICK_CELLS
uvec3 brickGrid(uint v){return uvec3(v,v>>2u,v>>4u)&3u;}
#include "brick_trace.glsl"
#include "forest_coverage.glsl"
void main() {
    uint base=packet.x,occupied=packet.z;
    if(packet.y>=uint(model.length()) || occupied==0u || occupied>64u || !geometryRange(base,6u+3u*occupied))discard;
    vec4 grid=brickTransform(base);
    mat4 modelToWorld=model[packet.y];
    if(outsideCoverage(woodlandCoverage(f,modelToWorld),gl_FragCoord.xy))discard;
    mat4 inv=inverse(modelToWorld);
    vec2 xy=gl_FragCoord.xy/vec2(f.size.xy)*2.-1.;
    vec4 atNear=f.inverseVP*vec4(xy,0.,1.);
    vec3 origin=((inv*vec4(atNear.xyz/atNear.w,1.)).xyz-grid.xyz)/grid.w;
    vec3 dir=mat3(inv)*(atNear.xyz/atNear.w-f.eye.xyz);
    mat4 clip=f.vp*modelToWorld;
    vec4 bias=clip*vec4(grid.xyz,1.);
    mat4 rows=transpose(clip);
    vec4 z=vec4(rows[2].xyz*grid.w,bias.z),w=vec4(rows[3].xyz*grid.w,bias.w);
    uvec4 masks=uvec4(getWord(base+4),getWord(base+5),0u,base+6);
    uint rank;float depth;
    if(!hitBrick(origin,dir,masks,63u<<6,0,0,z,w,depth,rank) || rank>=occupied)discard;
    vec3 localNormal=unpackSnorm4x8(getWord(base+6+3*rank)).xyz;
    vec3 normal=normalize(transpose(mat3(inv))*localNormal);
    float nl=dot(normal,normalize(vec3(-.35,.82,.51)));
    float lit=.36+.44*max(nl,0.)+.18*abs(nl);
    visibility=uvec2(packet.w|(uint(clamp(lit,0.,1.)*255.)<<8),getWord(base+7+3*rank));
    gl_FragDepth=max(gl_FragCoord.z,depth);
}
