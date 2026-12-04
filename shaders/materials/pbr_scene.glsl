// Shared direct response for the visibility resolve and transparent forward shading.
vec3 shadeScenePbr(vec3 albedo, vec3 position, vec3 N, vec3 V, vec2 mr,float transmission) {
    vec3 result = albedo * 0.14;
    for (uint i=0u; i<lightHeader.x; ++i) {
        vec3 L;
        float distanceToLight;
        vec3 energy=lightAt(lights[i],position,L,distanceToLight);
        result+=albedo*(1.-mr.x)*skyEnergy(lights[i])*(0.48+0.52*max(N.y,0.));
        if ((dot(N,L)>0.0 || transmission>0.) && any(greaterThan(energy,vec3(0.0)))) {
            result += energy * pbrDirect(albedo,N,V,L,mr,transmission);
        }
    }
    return result;
}
