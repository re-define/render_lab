// Both representations use the same screen-door pattern in the distant fade band.
bool outsideCoverage(float coverage,vec2 pixel) {
    if(coverage>=1.)return false;
    uvec2 xy=uvec2(pixel)&3u;
    uint lo=((xy.x&1u)^(xy.y&1u))*2u+(xy.y&1u);
    uint hi=((xy.x>>1u)^(xy.y>>1u))*2u+(xy.y>>1u);
    return coverage<=(float(4u*lo+hi)+0.5)/16.;
}
