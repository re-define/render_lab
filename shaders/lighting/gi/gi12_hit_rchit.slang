#include "common/math.slang"
#include "lighting/accel/ray_bindings.slang"
#ifdef GI_CLUSTER_HIT
#include "materials/surface.slang"
[[vk::binding(RAY_GI_HW_CLUSTER_META_BINDING, 0)]] StructuredBuffer<uint4> clusters;
#endif
#include "lighting/accel/scene_ray_hit.slang"
#include "lighting/accel/ray_triangle_hit.slang"

[shader("closesthit")]
void main(inout SceneRayHit result, in BuiltInTriangleIntersectionAttributes attribs) {
    float3 b = float3(1.0 - attribs.barycentrics.x - attribs.barycentrics.y, attribs.barycentrics);
    uint instance = InstanceIndex();
    uint primitive = PrimitiveIndex();
    result.distance = RayTCurrent();
#ifdef GI_CLUSTER_HIT
    if (instance == rayRegularCount()) {
        uint4 cut = clusters[GetClusterID()];
        float4 clip[3];
        float3 pos[3];
        float3 normals[3];
        float2 uv[3];
        uint mask;
        surfaceTriangle(objectItems[cut.y], (cut.z << 6u) | primitive, clip, pos, normals, uv, mask);
        float3 n = interp3(normals, b);
        result.normal = normalize(dot(n, n) > 1e-10 ? n : cross(pos[1] - pos[0], pos[2] - pos[0]));
        result.uv = interp2(uv, b);
        result.secondaryUv = result.uv;
        result.tint = objectItems[cut.y].appearance.x;
        result.material = cut.w;
        return;
    }
    uint clusterId = GetClusterID();
    if (clusterId != 0xffffffffu) {
        primitive += clusterId;
    }
#endif
    float3x4 w2o = WorldToObject3x4();
    float3x4 o2w = ObjectToWorld3x4();
    float3x3 w2o3 = float3x3(w2o[0].xyz, w2o[1].xyz, w2o[2].xyz);
    float3x3 o2w3 = float3x3(o2w[0].xyz, o2w[1].xyz, o2w[2].xyz);
    triangleHit(instance, primitive, b, w2o3, o2w3, result);
}
