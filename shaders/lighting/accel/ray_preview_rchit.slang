#include "common/math.slang"
#include "lighting/accel/ray_preview.slang"
#include "lighting/accel/lighting_scene.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Triangle> triangles;

[shader("closesthit")]
void main(inout RayHit surface, in BuiltInTriangleIntersectionAttributes attribs) {
    Triangle t = triangles[InstanceID() + PrimitiveIndex()];
    float3 n = triangleNormal(t, attribs.barycentrics);
    surface.normal = dot(n, WorldRayDirection()) > 0.0 ? -n : n;
    surface.distance = RayTCurrent();
    surface.material = t.color;
    if ((t.material.x >> 31u) != 0u) {
        surface.material.w = unpackUnorm4x8(asuint(t.color.w)).a;
    }
}
