#include "brick_screen_bounds.glsl"
#include "brick_ray.glsl"
mat3 brickRayBasis(mat3 toLocal,float size) {
    mat4 inv=view.inverseVP;
    vec3 eye=view.eyeFocal.xyz;
    vec3 x=toLocal*(inv[0].xyz-eye*inv[0].w)/size;
    vec3 y=toLocal*(inv[1].xyz-eye*inv[1].w)/size;
    vec4 center=inv[2]+inv[3];
    vec3 z=toLocal*(center.xyz-eye*center.w)/size;
    vec2 stepSize=2./vec2(view.screen.xy);
    return mat3(x*stepSize.x,y*stepSize.y,z+x*(.5*stepSize.x-1.)+y*(.5*stepSize.y-1.));
}
// Pixel-center bounds and conservative nearest depth shared by both rasterizers.
uvec4 projectBrick(PlantBrick brick,Instance obj,out mat4 clip,out mat3 toLocal,out vec3 eyeGrid,out float nearest) {
    mat4 pose=(obj.tex.w&WIND_DEFORM)!=0u ? jointPalette[obj.routing.w+brick.joint] : mat4(1);
    mat4 grid=mat4(brick.originSize.w);
    grid[3]=vec4(brick.originSize.xyz,1.);
    mat4 model=obj.model*pose;
    clip=view.vp*model*grid;
    toLocal=inverse(mat3(model));
    eyeGrid=(toLocal*(view.eyeFocal.xyz-model[3].xyz)-brick.originSize.xyz)/brick.originSize.w;
    uvec3 lo=brickGrid(brick.bounds),hi=brickGrid(brick.bounds>>6u)+1u;
    return brickScreenBounds(clip,lo,hi,vec2(view.screen.xy),nearest);
}
