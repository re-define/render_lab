const uint VSM_LEVELS=5u;
const uint VSM_LIT=0xffffffffu;
layout(std430,binding=VSM_FRAME) readonly buffer ShadowFrame {
    mat4 worldToSun,inverseVP;
    ivec4 levels[5]; // absolute page origin and the width of one page in metres
    uvec4 limits;    // virtual grid side, physical page side, pool capacity, update budget
} light;
float pageWidth(uint l){return intBitsToFloat(light.levels[l].z);}
uint pageId(ivec2 absolute,uint l){
    ivec2 p=absolute-light.levels[l].xy;
    uint n=light.limits.x;
    if(any(lessThan(p,ivec2(0)))||any(greaterThanEqual(p,ivec2(n))))return VSM_LIT;
    return l*n*n+uint(p.y)*n+uint(p.x);
}
uint firstLevel(vec2 xy){
    for(uint l=0;l+1u<VSM_LEVELS;l++){
        vec2 p=xy/pageWidth(l)-vec2(light.levels[l].xy);
        if(all(greaterThanEqual(p,vec2(1)))&&all(lessThan(p,vec2(light.limits.x-1u))))return l;
    }
    return VSM_LEVELS-1u;
}
vec3 worldPoint(vec2 uv,float z){
    vec4 p=light.inverseVP*vec4(uv*2.-1.,z,1.);
    return p.xyz/p.w;
}
uint orderedDepth(float z){
    uint bits=floatBitsToUint(z);
    return (bits&0x80000000u)!=0u?~bits:(bits^0x80000000u);
}
// This footprint lives inside the level's positive local coordinate system.
bool footprint(vec2 xy,uint l,out ivec2 base,out vec2 weight){
    vec2 texel=(xy/pageWidth(l)-vec2(light.levels[l].xy))*float(light.limits.y)-.5;
    base=ivec2(floor(texel));weight=fract(texel);
    int limit=int(light.limits.x*light.limits.y);
    return all(greaterThanEqual(base,ivec2(0))) && all(lessThan(base+1,ivec2(limit)));
}
uint virtualTexel(ivec2 texel,uint l){
    uvec2 p=uvec2(texel)/light.limits.y;
    uint n=light.limits.x;
    return (l*n+p.y)*n+p.x;
}
