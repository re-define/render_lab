// Cooked RGBA tiles use the same 64 KiB file/physical pages as geometry.
layout(buffer_reference,std430,buffer_reference_align=16) readonly buffer TextureTable { uvec4 rows[]; };
const uint textureTile = 256u;
uvec4 textureHeader(uint handle) {return TextureTable(addr[virtualTable]).rows[handle-1u];}
uvec2 mipSize(uvec4 header,uint mip) {return max(uvec2(1),header.yz>>mip);}
uint textureUnit(uvec4 header,uint mip,uvec2 texel) {
    uint unit=header.x;
    for(uint i=0;i<mip;i++) {
        uvec2 tiles=(mipSize(header,i)+textureTile-1u)/textureTile;
        unit+=tiles.x*tiles.y;
    }
    return unit+(texel.y/textureTile)*((mipSize(header,mip).x+textureTile-1u)/textureTile)+texel.x/textureTile;
}
uint textureMip(uvec4 header,mat3x4 clip,mat3x2 uv,vec2 ndc,vec2 coord) {
    vec2 stepNdc=2./vec2(screen);
    vec2 dx=(uv*barycentric(clip,ndc+vec2(stepNdc.x,0))-coord)*vec2(header.yz);
    vec2 dy=(uv*barycentric(clip,ndc+vec2(0,stepNdc.y))-coord)*vec2(header.yz);
    return uint(clamp(floor(log2(max(1.,max(length(dx),length(dy))))),0.,float(findMSB(max(header.y,header.z)))));
}
#ifndef TEXTURE_FEEDBACK
#include "pbr_model.glsl"
vec4 unpackVirtual(uint word) {
    vec4 v=unpackUnorm4x8(word);
    return vec4(surfaceLinear(v.rgb),v.a);
}
vec4 virtualTexel(uvec4 header,uint mip,ivec2 texel,uvec3 tail) {
    uvec2 size=mipSize(header,mip);
    uvec2 xy=uvec2((texel%ivec2(size)+ivec2(size))%ivec2(size));
    for(;mip<header.w;++mip) {
        uint index=TextureTable(addr[virtualTable]).rows[textureUnit(header,mip,xy)].x;
        if(index!=0u) {
            uvec2 tile=xy/textureTile, local=xy%textureTile;
            uint word=local.y*min(textureTile,size.x-tile.x*textureTile)+local.x;
            return unpackVirtual(Words(addr[index-1u+word/16384u]).v[word%16384u]);
        }
        size=mipSize(header,mip+1u);
        xy=min(xy/2u,size-1u);
    }
    uint offset=tail.x;
    for(uint level=header.w;level<mip;level++) {
        uvec2 prior=mipSize(header,level); offset+=prior.x*prior.y;
    }
    return unpackVirtual(texels[offset+xy.y*size.x+xy.x]);
}
vec4 sampleVirtual(Instance obj,mat3x4 clip,mat3x2 uv,vec2 ndc,vec2 coord) {
    uvec4 h=textureHeader(obj.tex.w>>17);
    uint mip=textureMip(h,clip,uv,ndc,coord);
    vec2 q=fract(coord)*vec2(mipSize(h,mip))-.5;
    ivec2 lo=ivec2(floor(q)); vec2 f=fract(q);
    return mix(mix(virtualTexel(h,mip,lo,obj.tex.xyz),virtualTexel(h,mip,lo+ivec2(1,0),obj.tex.xyz),f.x),
               mix(virtualTexel(h,mip,lo+ivec2(0,1),obj.tex.xyz),virtualTexel(h,mip,lo+1,obj.tex.xyz),f.x),f.y);
}
#endif
