#include "../pbr_model.glsl"
vec3 pbrDirect(vec3 albedo,vec3 N,vec3 V,vec3 L,vec2 parameters,float transmission){
    float nl=max(dot(N,L),0.);
    vec3 H=normalize(V+L);float nv=max(dot(N,V),.001),nh=max(dot(N,H),0.);
    float rough=clamp(parameters.y,.06,1.),a2=pow(rough,4.),d=nh*nh*(a2-1.)+1.;
    float D=a2/(3.14159265*d*d),k=(rough+1.)*(rough+1.)/8.;
    float G=(nl/(nl*(1.-k)+k))*(nv/(nv*(1.-k)+k));
    vec3 F0=surfaceF0(albedo,parameters.x),F=F0+(1.-F0)*schlickWeight(dot(V,H));
    float diffuseCosine=mix(nl,max(-dot(N,L),0.),transmission);
    return diffuseCosine*(1.-F)*(1.-parameters.x)*albedo/3.14159265 + nl*F*D*G/max(4.*nl*nv,.001);
}
vec3 shadeMaterial(vec3 albedo,vec3 N,vec3 V,vec3 L,vec2 parameters,float transmission){
    return albedo*.14+3.*pbrDirect(albedo,N,V,L,parameters,transmission);
}

vec3 shadeMaterial(vec3 albedo,vec3 N,vec3 V,vec3 L,vec2 parameters){
    return shadeMaterial(albedo,N,V,L,parameters,0.);
}
