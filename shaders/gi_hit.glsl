// The W channels carry unmodified UVs through both mesh skinning and static BVH packing.
struct HitMaterial { vec4 diffuse; vec4 emission; uvec4 tex; uvec4 program; uvec4 mr; uvec4 coords; vec4 physicalEmission; };
layout(binding=GI_MATERIALS,std430) readonly buffer HitMaterials { uvec4 hitWords[]; };
layout(binding=GI_TEXELS,std430) readonly buffer HitAtlas { uint hitTexels[]; };

#define PBR_TEXELS hitTexels
#include "pbr_diffuse.glsl"
vec3 hitTexel(uvec3 region, ivec2 coord) {
    ivec2 size = ivec2(region.yz);
    ivec2 p = (coord % size + size) % size;
    vec3 c = unpackUnorm4x8(hitTexels[region.x+uint(p.y)*region.y+uint(p.x)]).rgb;
    return surfaceLinear(c);
}
HitMaterial hitMaterial(uint id) {
    uint base=7u*id;
    return HitMaterial(uintBitsToFloat(hitWords[base]),uintBitsToFloat(hitWords[base+1u]),
        hitWords[base+2u],hitWords[base+3u],hitWords[base+4u],hitWords[base+5u],uintBitsToFloat(hitWords[base+6u]));
}
vec3 sampleHitTexture(uvec3 region,vec2 uv) {
    vec2 coord=fract(uv)*vec2(region.yz)-0.5;
    ivec2 p=ivec2(floor(coord));
    vec2 f=fract(coord);
    return mix(mix(hitTexel(region,p),hitTexel(region,p+ivec2(1,0)),f.x),
                 mix(hitTexel(region,p+ivec2(0,1)),hitTexel(region,p+1),f.x),f.y);
}
struct HitResponse { vec3 diffuse; vec3 emission; };
HitResponse shadeGiHit(vec2 uv,vec2 uv2,uint tintValue,HitMaterial m,float nDotV) {
    vec2 mr=pbrFactors(vec2(uintBitsToFloat(m.mr.w),m.emission.w),m.mr.xyz,(m.coords.x&1u)!=0u?uv2:uv);
    vec3 physical=m.physicalEmission.rgb;
    if(m.coords.z!=0u)physical*=sampleHitTexture(m.coords.yzw,(m.coords.x&2u)!=0u?uv2:uv);
    vec3 emitted=physical+m.emission.rgb;
    uint model=floatBitsToUint(m.diffuse.w);
    bool palette=pbrPalette(m.mr.xyz);
    vec3 base=m.diffuse.rgb*unpackUnorm4x8(tintValue).rgb*(palette?pbrPaletteColor(m.mr.xyz,uv):vec3(1));
    if(model==1u) {
        vec3 v[16];
        for(uint j=0u;j<m.program.y;j++) {
            uvec4 op=hitWords[m.program.x+j];
            switch(op.x) {
                case 0u: v[j]=uintBitsToFloat(op.yzw); break;
                case 1u: v[j]=sampleHitTexture(op.yzw,uv); break;
                case 2u: v[j]=vec3(dot(v[op.y],vec3(0.2126,0.7152,0.0722))); break;
                case 3u: v[j]=v[op.y]*v[op.z]; break;
                case 4u: v[j]=v[op.y]+v[op.z]; break;
                default: v[j]=mix(v[op.y],v[op.z],clamp(v[op.w],0.,1.)); break;
            }
        }
        return HitResponse(pbrDiffuse(base*v[m.program.z],mr,nDotV),emitted+v[m.program.w]);
    }
    vec3 tint=palette?base:base*sampleHitTexture(m.tex.xyz,uv);
    if(model==2u) return HitResponse(vec3(0),emitted+tint);
    return HitResponse(pbrDiffuse(tint,mr,nDotV),emitted);
}
