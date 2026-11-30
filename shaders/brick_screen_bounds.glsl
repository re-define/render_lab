// Project the occupied box, clipping straddling edges at the Reverse-Z near plane (h.z == h.w).
uvec4 brickScreenBounds(mat4 clip,uvec3 lo,uvec3 hi,vec2 pixels,out float nearest) {
    vec2 low=vec2(1),high=vec2(-1);
    float maxDepth=0.,maxNear=-1.,maxFar=-1.;
    bool clipped=false;
    for(uint k=0u;k<8u;k++) {
        uvec3 bits=(uvec3(k)>>uvec3(0,1,2))&1u;
        vec3 corner=mix(vec3(lo),vec3(hi),vec3(bits));
        vec4 h=clip*vec4(corner,1.);
        float sNear=h.w-h.z;
        maxNear=max(maxNear,sNear);
        maxFar=max(maxFar,h.z);
        if(h.w<=0. || sNear<=0.) { clipped=true; continue; }
        vec3 ndc=h.xyz/h.w;
        low=min(low,ndc.xy); high=max(high,ndc.xy); maxDepth=max(maxDepth,clamp(ndc.z,0.,1.));
    }
    if(maxNear<=0. || maxFar<=0.) { nearest=0.; return uvec4(0); }
    if(clipped) {
        // Clip the box's 12 edges against the near plane (h.w - h.z == 0). A branch crossing
        // that plane need not enqueue the entire viewport.
        for(uint axis=0u;axis<3u;axis++) for(uint k=0u;k<4u;k++) {
            uvec3 bits=uvec3(0);
            bits[(axis+1u)%3u]=k&1u;
            bits[(axis+2u)%3u]=k>>1u;
            vec4 a=clip*vec4(mix(vec3(lo),vec3(hi),vec3(bits)),1.);
            bits[axis]=1u;
            vec4 b=clip*vec4(mix(vec3(lo),vec3(hi),vec3(bits)),1.);
            float sa=a.w-a.z, sb=b.w-b.z;
            if((sa>0.)==(sb>0.)) continue;
            vec4 nearPoint=mix(a,b,sa/(sa-sb));
            if(nearPoint.w<=0.) { low=vec2(-1); high=vec2(1); }
            else { vec2 p=nearPoint.xy/nearPoint.w; low=min(low,p); high=max(high,p); }
        }
    }
    // Include every pixel center inside the continuous bounds. Rounding up to
    // pixel edges keeps the proxy conservative with no fractional guard band.
    vec2 a=clamp(ceil((low*.5+.5)*pixels-.504),vec2(0),pixels);
    vec2 z=clamp(floor((high*.5+.5)*pixels-.496)+1.,vec2(0),pixels);
    nearest=clipped?1.:min(1.,uintBitsToFloat(floatBitsToUint(maxDepth)+16u));
    return uvec4(a,max(z-a,vec2(0)));
}
