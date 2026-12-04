#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
#include "cluster.glsl"

layout(buffer_reference, std430) readonly buffer Nodes { Node data[]; };
layout(buffer_reference, std430) readonly buffer LodGroups { Group data[]; };
layout(buffer_reference, std430) readonly buffer Meshlets { Cluster data[]; };
layout(buffer_reference, std430) readonly buffer Vertices { vec4 data[]; };
layout(buffer_reference, std430, buffer_reference_align=4) readonly buffer Indices { uint data[]; };
struct Bone { vec4 pivotParent; vec4 motion; };
layout(buffer_reference, std430) readonly buffer Bones { uvec4 count; Bone data[]; };
layout(buffer_reference, std430, buffer_reference_align=8) readonly buffer PageTable { uvec2 pages[]; };
// Seven device addresses per asset, in the order registered by ClusterScene.
struct Asset { Nodes tree; LodGroups groups; Meshlets clusters; Vertices vertices; Indices indices; Bones bones; PageTable pages; };
layout(set=0, binding=0, std430) readonly buffer Assets { Asset assets[]; };
layout(set=0, binding=1, std430) readonly buffer Instances { Instance instances[]; };

uvec2 clusterVertPtr(Asset asset, Cluster c) {
    uint pageSlot = c.meta.z >> 8u;
    return pageSlot == 0u ? uvec2(asset.vertices) : asset.pages.pages[pageSlot - 1u];
}
uvec2 clusterIdxPtr(Asset asset, Cluster c) {
    uint pageSlot = c.meta.z >> 8u;
    return pageSlot == 0u ? uvec2(asset.indices) : asset.pages.pages[pageSlot - 1u];
}

#include "weighted_geometry.glsl"

vec4 clusterWeightedPosition(Asset asset, Instance obj, Cluster c, uint local) {
    uint v = (c.meta.z >> 8u) == 0u ? asset.indices.data[c.span.x+local] : c.span.x+local;
    WeightedVertex vertex = WeightedVertices(clusterVertPtr(asset,c)).data[v];
    mat4 transform = obj.model;
    if ((obj.tex.w & SKELETAL_POSE)!=0u)
        transform = skeletalTransform(vertex,JointPalette(uvec2(asset.bones)),obj.routing.w);
    return transform*vec4(vertex.p.xyz,1.);
}
vec4 actorSphere(Asset asset, Instance obj) {
    return JointPalette(uvec2(asset.bones)).data[obj.routing.w][0];
}
// All groups of a posed actor use the same conservative distance. This keeps the
// parent/child LOD decision consistent when joints move away from the instance origin.
float clusterDistance(Asset asset, Instance obj, vec4 bound, View view) {
    if ((obj.tex.w & SKELETAL_POSE)!=0u) {
        vec4 world=actorSphere(asset,obj);
        return max(view.settings.y,length(world.xyz-view.eyeFocal.xyz)-world.w);
    }
    return max(view.settings.y,length((obj.model*vec4(bound.xyz,1.)).xyz-view.eyeFocal.xyz)-bound.w*obj.params.z);
}
float clusterRefinement(Asset asset,float error,vec4 bound,Instance obj,View view) {
    if ((obj.tex.w & SKELETAL_POSE)==0u) return refinementWeight(error,bound,obj,view);
    if (view.settings.x==0. || error>=3.4028234e38) return 1.;
    float scale=JointPalette(uvec2(asset.bones)).data[obj.routing.w][1].x;
    return float(error*scale*view.eyeFocal.w > view.settings.x*clusterDistance(asset,obj,bound,view));
}
bool clusterOutside(Asset asset, Instance obj, vec4 bound, View view) {
    if ((obj.tex.w & SKELETAL_POSE)!=0u)
        return outsideCasterVolume(mat4(1.),actorSphere(asset,obj),view);
    return outsideCasterVolume(obj.model,bound,view);
}
// Shared by palette generation and CLAS geometry-version selection.
float plantWindWeight(Instance obj, vec4 bounds, View view) {
    vec3 center = (obj.model * vec4(bounds.xyz, 1)).xyz;
    float scale = obj.params.z;
    float distanceToSphere = max(view.settings.y, length(center - view.eyeFocal.xyz) - bounds.w * scale);
    float pixelsPerUnit = scale * view.eyeFocal.w / distanceToSphere;
    return view.settings.w * smoothstep(2.5,7.5,bounds.w * pixelsPerUnit);
}
const uint ROW_GROUPS = 32768u;
const uint NODE_FANOUT = 8u;
const uint NODES_PER_GROUP = 64u / NODE_FANOUT;
uint linearGroup() { return gl_WorkGroupID.x + ROW_GROUPS * gl_WorkGroupID.y; }
uint workIndex() {
    return linearGroup() * 64u
        + gl_LocalInvocationID.x;
}
// Only the reservation containing the first item of a new workgroup publishes its extent.
// Argument buffers start at (0, 1, 1), so an empty list dispatches no work.
#define PUBLISH_WORK(args, first, count, width) { \
    uint lastGroup = ((first) + (count) - 1u) / (width); \
    if (((first) % (width)) == 0u || lastGroup != (first) / (width)) { \
        atomicMax((args).x, min(lastGroup + 1u, ROW_GROUPS)); \
        if (lastGroup >= ROW_GROUPS) atomicMax((args).y, lastGroup / ROW_GROUPS + 1u); \
    } \
}
