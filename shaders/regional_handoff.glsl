// Both representations use the same screen samples throughout a cell handoff.
uint cellPattern(ivec2 cell,uint originSeed) {
    return (originSeed+uint(cell.x)*73856093u+uint(cell.y)*19349663u)&32767u;
}
float nearCellWeight(vec2 lower,vec2 eye,float radius,float band) {
    float d=length(max(max(lower-eye,eye-lower-32.),vec2(0.)));
    return 1.-smoothstep(radius-band,radius,d);
}
