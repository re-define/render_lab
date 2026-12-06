#include "common/math.slang"
#include "materials/surface.slang"
#include "lighting/restir/restir_types.slang"

[[vk::binding(2, 0)]] RWStructuredBuffer<Surface> surfaces;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint4> surfaceHits;
[[vk::binding(6, 0)]] StructuredBuffer<uint> texels;

#include "materials/physical_surface.slang"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    SurfaceCamera cam = surfaceCameraBuf[0];
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= cam.screen)) return;
    uint pixel = xy.y * cam.screen.x + xy.x;
    uint2 vis = visibilityAt(xy);
    if (vis.x == 0u || (objectItems[vis.x - 1u].obj.tex.w & LIGHT_EMITTER) != 0u) {
        Surface empty;
        empty.point = float4(0.0);
        empty.normalOct = float2(0.0);
        empty.sky = 0.0;
        empty.id = 0u;
        surfaces[pixel] = empty;
        surfaceHits[pixel] = uint4(0u, 0xffffffffu, 0u, 0u);
        return;
    }
    Item item = objectItems[vis.x - 1u];
    float4 clip[3];
    float3 positions[3];
    float3 normals[3];
    float2 uv[3];
    uint mask;
    surfaceTriangle(item, vis.y, clip, positions, normals, uv, mask);
    float3 b = barycentric(clip, (float2(xy) + 0.5) * 2.0 / float2(cam.screen) - 1.0);
    float3 p = interp3(positions, b);
    float3 n = interp3(normals, b);
    if (dot(n, n) < 1e-10) n = cross(positions[1] - positions[0], positions[2] - positions[0]);
    n = normalize(n);
    if (dot(n, cam.eye.xyz - p) < 0.0) n = -n;
    float4 point = float4(p, mul(cam.vp, float4(p, 1.0)).w);
    bool leaf = foliageLod(item.obj);
    float2 interpUv = interp2(uv, b);
    float2 mrUv = interpUv;
    float2 secondary;
    surfaceResponse(item, vis.y, positions, uv, b, n, mrUv, secondary);
    surfaces[pixel] = makeReceiver(point, n, vis.x, leaf, receiverSky(n, leaf, interpUv.x));
    surfaceHits[pixel] = uint4(packHalf2x16(interpUv), item.obj.mr.w, packHalf2x16(secondary), item.appearance.x);
}
