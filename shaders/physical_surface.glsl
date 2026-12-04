// Shared by opaque/masked compute resolve and sorted transparent layers.
layout(buffer_reference,std430,buffer_reference_align=16) readonly buffer MapTable {uvec4 data[];};
#include "pbr_model.glsl"
vec3 sampleMap(uvec3 image,vec2 uv,bool srgb) {
    vec2 q=fract(uv)*vec2(image.yz)-.5; ivec2 base=ivec2(floor(q)), size=ivec2(image.yz);
    vec3 taps[4];
    for(int k=0;k<4;k++) {
        ivec2 t=((base+ivec2(k&1,k>>1))%size+size)%size;
        vec3 value=unpackUnorm4x8(texels[image.x+uint(t.y)*image.y+uint(t.x)]).rgb;
        taps[k]=srgb?surfaceLinear(value):value;
    }
    return mix(mix(taps[0],taps[1],fract(q.x)),mix(taps[2],taps[3],fract(q.x)),fract(q.y));
}
vec3 surfaceResponse(Item item,uint primitive,mat3 pos,mat3x2 uv,vec3 bary,inout vec3 N,inout vec2 mrUv,out vec2 secondaryUv) {
    secondaryUv=uv*bary;
    if(surfaceMaps==0xffffffffu) return vec3(0);
    MapTable table=MapTable(addr[surfaceMaps]);
    uint row=item.obj.mr.w*3u;
    uvec4 normal=table.data[row],emissive=table.data[row+1u];
    vec3 emission=uintBitsToFloat(table.data[row+2u].xyz);
    mat3x2 uv2=uv;
    vec4 tangent=vec4(0);
    uint attr=(item.appearance.w & 0x7fffffffu)>>5u;
    if(attr!=0u && item.refs.w==0u) {
        Words values=Words(addr[attr-1u]),index=Words(addr[item.refs.y]);
        for(uint j=0;j<3;j++) {
            uint v=index.v[primitive*4u+j]*6u;
            uv2[j]=uintBitsToFloat(uvec2(values.v[v],values.v[v+1u]));
            tangent+=bary[j]*uintBitsToFloat(uvec4(values.v[v+2u],values.v[v+3u],values.v[v+4u],values.v[v+5u]));
        }
    }
    secondaryUv=uv2*bary;
    if((emissive.w&1u)!=0u) mrUv=secondaryUv;
    if(normal.y!=0u) {
        mat3x2 coords=(emissive.w&2u)!=0u?uv2:uv;
        vec2 a=coords[1]-coords[0],b=coords[2]-coords[0];
        float det=a.x*b.y-b.x*a.y;
        vec3 dp=pos[1]-pos[0],dq=pos[2]-pos[0];
        vec3 T=sign(det)*(dp*b.y-dq*a.y), B=sign(det)*(dq*a.x-dp*b.x);
        float handed=sign(dot(cross(N,T),B));
        if(abs(tangent.w)>.5 && (item.appearance.w>>31u)==0u) {
            T=mat3(item.obj.model)*tangent.xyz;
            handed=sign(tangent.w*determinant(mat3(item.obj.model)));
        }
        T-=N*dot(N,T);
        if(dot(T,T)>1e-12 && handed!=0.) {
            T=normalize(T);
            vec3 local=sampleMap(normal.xyz,coords*bary,false)*2.-1.;
            local.xy*=uintBitsToFloat(normal.w);
            vec3 mapped=T*local.x+cross(N,T)*handed*local.y+N*local.z;
            if(dot(mapped,mapped)>1e-12)N=normalize(mapped);
        }
    }
    if(emissive.y!=0u) {
        emission*=sampleMap(emissive.xyz,(emissive.w&4u)!=0u?secondaryUv:uv*bary,true);
    }
    return emission;
}
