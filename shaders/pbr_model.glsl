#ifndef LAB_PBR_MODEL
#define LAB_PBR_MODEL
vec3 surfaceLinear(vec3 srgb){return mix(pow((srgb+.055)/1.055,vec3(2.4)),srgb/12.92,lessThanEqual(srgb,vec3(.04045)));}
vec3 surfaceF0(vec3 base,float metal){return mix(vec3(.04),base,metal);}
float schlickWeight(float cosine){return pow(1.-clamp(cosine,0.,1.),5.);}
vec3 diffuseFresnel(vec3 f0,float rough,float nv){return f0+(max(vec3(1.-rough),f0)-f0)*schlickWeight(nv);}
#endif
