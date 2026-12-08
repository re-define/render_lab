#include "geometry/cluster.slang"
#include "geometry/cluster_coverage.slang"
#ifdef GI_SHADOW
#define META_BINDING 11
#define VIEW_BINDING 12
#include "lighting/accel/scene_ray_hit.slang"
#else
#define META_BINDING 7
#define VIEW_BINDING 8
#endif

[[vk::binding(META_BINDING, 0)]] StructuredBuffer<uint4> metadata;
[[vk::binding(VIEW_BINDING, 0)]] StructuredBuffer<View> cameraBuf;

#include "geometry/cluster_hit.slang"

#ifdef GI_SHADOW
[shader("anyhit")]
void main(inout SceneRayHit payload, in BuiltInTriangleIntersectionAttributes attribs)
#else
[shader("anyhit")]
void main(inout uint payload, in BuiltInTriangleIntersectionAttributes attribs)
#endif
{
    if (!coveredHit(metadata[GetClusterID()].xy, cameraBuf[0])) IgnoreHit();
}
