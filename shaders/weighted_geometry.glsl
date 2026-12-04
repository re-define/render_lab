#ifndef WEIGHTED_GEOMETRY
#define WEIGHTED_GEOMETRY
struct WeightedVertex {
    vec4 p;
    vec4 n;
    uvec4 joints;
    vec4 weights;
};
layout(buffer_reference, std430, buffer_reference_align=16) readonly buffer WeightedVertices { WeightedVertex data[]; };
layout(buffer_reference, std430, buffer_reference_align=16) readonly buffer JointPalette { mat4 data[]; };


mat4 skeletalTransform(WeightedVertex v, JointPalette pose, uint base) {
    float total=dot(v.weights,vec4(1.));
    if (total<=0.) return pose.data[base+1u];
    mat4 blend=mat4(0.);
    for (uint j=0u;j<4u;++j)
        if (v.weights[j]!=0.) blend+=pose.data[base+2u+v.joints[j]]*v.weights[j];
    return blend*(1./total);
}
#endif
