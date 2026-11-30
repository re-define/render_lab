const uint NONE=0xffffffffu;
struct CanopyGroup {vec4 sphere;uint errorBits,unit,root,parents,count,dependencies,dependencyCount,pad;};
struct Unit {uint level,first,offset,pad;};
struct Frame {mat4 vp;vec4 eye;uvec4 size;mat4 inverseVP;}; // width, height, unit groups, fade distance bits

float woodlandCoverage(Frame f, mat4 model) {
    float end=uintBitsToFloat(f.size.w);
    if(end<1.)return 1.;
    return 1.-smoothstep(end-24.,end,distance(f.eye.xyz,model[3].xyz+vec3(0.,3.,0.)));
}
