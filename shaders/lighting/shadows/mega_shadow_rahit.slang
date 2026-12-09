#include "geometry/cluster.slang"
#include "geometry/cluster_coverage.slang"
#include "lighting/accel/ray_bindings.slang"
#ifdef GI_SHADOW
#define META_BINDING RAY_GI_HW_CLUSTER_META_BINDING
#define VIEW_BINDING RAY_GI_HW_CLUSTER_VIEW_BINDING
#include "lighting/accel/scene_ray_hit.slang"
#else
#define META_BINDING RAY_SHADOW_HW_CLUSTER_META_BINDING
#define VIEW_BINDING RAY_SHADOW_HW_CLUSTER_VIEW_BINDING
#endif

[[vk::binding(META_BINDING, 0)]] StructuredBuffer<uint4> metadata;
[[vk::binding(VIEW_BINDING, 0)]] StructuredBuffer<View> cameraBuf;

#include "geometry/cluster_hit.slang"

#ifdef GI_SHADOW
[shader("anyhit")]
void main(inout SceneRayHit payload, in BuiltInTriangleIntersectionAttributes attribs)
#else
[shader("anyhit")]
void main(inout float payload, in BuiltInTriangleIntersectionAttributes attribs)
#endif
{
    if (!coveredHit(metadata[GetClusterID()].xy, cameraBuf[0])) IgnoreHit();
}
