float sampleShadow(vec3 w,out bool parent,out bool covered){
    parent=false;covered=true;
    vec3 q=(light.worldToSun*vec4(w,1.)).xyz;
    uint first=firstLevel(q.xy),side=light.limits.y;
    for(uint l=first;l<VSM_LEVELS;l++){
        ivec2 base;vec2 weight;
        if(!footprint(q.xy,l,base,weight))continue;
        float visibility[4];
        bool complete=true;
        uint z=orderedDepth(q.z+.025+.7*pageWidth(l)/float(side));
        for(int i=0;i<4;i++){
            ivec2 p=base+ivec2(i&1,i>>1);
            uint slot=shadowPages[virtualTexel(p,l)];
            if(slot==0u){complete=false;break;}
            visibility[i]=1.;
            if(slot!=VSM_LIT){
                uvec2 local=uvec2(p)%side;
                uint at=((slot-1u)*side+local.y)*side+local.x;
                if(shadowDepths[at]>z)visibility[i]=.57;
            }
        }
        if(complete){
            float v=mix(mix(visibility[0],visibility[1],weight.x),mix(visibility[2],visibility[3],weight.x),weight.y);
            parent=l!=first;
            return v;
        }
    }
    covered=false;
    return 1.;
}
