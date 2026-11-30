bool outsidePlane(vec4 plane,vec4 sphere){
    return dot(plane,vec4(sphere.xyz,1.0)) < -(sphere.w+1e-5)*length(plane.xyz);
}
bool outsideFrustum(mat4 m,vec4 sphere){
    mat4 t=transpose(m);
    return outsidePlane(t[3]+t[0],sphere)||outsidePlane(t[3]-t[0],sphere)||
           outsidePlane(t[3]+t[1],sphere)||outsidePlane(t[3]-t[1],sphere)||
           outsidePlane(t[2],sphere)||outsidePlane(t[3]-t[2],sphere);
}
