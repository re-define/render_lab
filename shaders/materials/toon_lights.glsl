vec3 shadeSceneToon(vec3 albedo,vec3 position,vec3 N) {
    vec3 result=vec3(0.16);
    for (uint i=0u;i<lightHeader.x;++i) {
        vec3 L; float distanceToLight;
        vec3 energy=lightAt(lights[i],position,L,distanceToLight);
        result+=skyEnergy(lights[i])*(0.48+0.52*max(N.y,0.));
        float cosine=dot(N,L);
        result+=energy*(cosine>0.7?0.42:cosine>0.3?0.24:cosine>0.0?0.08:0.0);
    }
    return albedo*result;
}
