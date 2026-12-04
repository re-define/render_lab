#include "pbr_model.glsl"
// Factors are linear. Metallic-roughness maps use glTF G (roughness), B (metallic).
bool pbrPalette(uvec3 region){return (region.z&0x80000000u)!=0u;}
uint pbrTag(uvec3 region, vec2 uv){return uint(clamp(round(uv.x),0.,float(region.y-1u)));}
vec3 pbrPaletteColor(uvec3 region,vec2 uv){
    vec3 c=unpackUnorm4x8(PBR_TEXELS[region.x+pbrTag(region,uv)]).rgb;
    return surfaceLinear(c);
}
vec2 pbrFactors(vec2 factors,uvec3 region,vec2 uv) {
    if(region.y==0u) return factors;
    if(pbrPalette(region)) return factors*unpackUnorm4x8(PBR_TEXELS[region.x+region.y+pbrTag(region,uv)]).bg;
    ivec2 size=ivec2(region.yz);
    vec2 coord=fract(uv)*vec2(size)-0.5, f=fract(coord);
    ivec2 p=ivec2(floor(coord));
    vec2 taps[4];
    for(int i=0;i<4;i++){
        ivec2 q=((p+ivec2(i&1,i>>1))%size+size)%size;
        taps[i]=unpackUnorm4x8(PBR_TEXELS[region.x+uint(q.y)*region.y+uint(q.x)]).bg;
    }
    return factors*mix(mix(taps[0],taps[1],f.x),mix(taps[2],taps[3],f.x),f.y);
}
// Diffuse share after the roughness-aware Schlick Fresnel term; emissive light is independent.
vec3 pbrDiffuse(vec3 base,vec2 mr,float nDotV) {
    base=clamp(base,0.,1.);
    vec3 f0=surfaceF0(base,mr.x);
    vec3 F=diffuseFresnel(f0,mr.y,nDotV);
    return base*(1.-mr.x)*(1.-F);
}
