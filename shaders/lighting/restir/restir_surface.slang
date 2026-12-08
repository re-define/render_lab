#include "common/math.slang"
#include "materials/surface.slang"
#include "lighting/restir/restir_types.slang"
#include "lighting/restir/restir_math.slang"

[[vk::binding(2, 0)]] RWStructuredBuffer<Surface> surfaces;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint4> surfaceHits;
[[vk::binding(6, 0)]] StructuredBuffer<uint> texels;
[[vk::binding(7, 0)]] RWStructuredBuffer<SurfaceMaterial> surfaceMaterials;

#define PBR_TEXELS texels
#include "common/pbr_diffuse.slang"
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
        surfaceMaterials[pixel] = packSurfaceMaterial(float3(0.0), 0.0, 1.0, 0.0, false, vis.x != 0u);
        return;
    }
    Item item = objectItems[vis.x - 1u];
    Instance obj = item.obj;
    float4 clip[3];
    float3 positions[3];
    float3 normals[3];
    float2 uv[3];
    uint mask;
    surfaceTriangle(item, vis.y, clip, positions, normals, uv, mask);
    float2 stepNdc = 2.0 / float2(cam.screen);
    float2 ndc = (float2(xy) + 0.5) * stepNdc - 1.0;
    float3 b = barycentric(clip, ndc);
    float3 p = interp3(positions, b);
    float3 n = interp3(normals, b);
    if (dot(n, n) < 1e-10) n = cross(positions[1] - positions[0], positions[2] - positions[0]);
    n = normalize(n);
    if (dot(n, cam.eye.xyz - p) < 0.0) n = -n;
    float4 point = float4(p, mul(cam.vp, float4(p, 1.0)).w);
    bool leaf = foliageLod(obj);
    float2 interpUv = interp2(uv, b);
    float2 mrUv = interpUv;
    float2 secondary;
    surfaceResponse(item, vis.y, positions, uv, b, n, mrUv, secondary);

    // Unpack compact PBR material parameters once into SurfaceMaterial Thin-GBuffer
    // so ReSTIR DI evaluates full dual-lobe Diffuse + GGX Specular target PDFs without re-decoding.
    // Match `resolve.slang` identically for SurfacePalette prefiltering and Geometric Specular AA.
    float3 albedo;
    float2 mr;
    if (pbrPalette(obj.mr.xyz)) {
        float3 paletteColor;
        samplePbrPaletteBary(obj.mr.xyz, obj.params.xy, uv, b, paletteColor, mr);
        albedo = obj.color.rgb * paletteColor;
    } else {
        uint2 tex = min(uint2(frac(interpUv) * float2(obj.tex.yz)), max(obj.tex.yz, uint2(1u, 1u)) - 1u);
        float3 texRgb = float3(1.0);
        if (obj.tex.y > 0u && obj.tex.z > 0u) {
            texRgb = surfaceLinear(unpackUnorm4x8(texels[obj.tex.x + tex.y * obj.tex.y + tex.x]).rgb);
        }
        albedo = obj.color.rgb * texRgb;
        mr = pbrFactors(obj.params.xy, obj.mr.xyz, mrUv);
    }
    mr.y = geometricSpecularAaRoughness(mr.y, clip, normals, ndc, stepNdc, b);
    float transmission = (obj.routing.x == 0u) ? obj.params.w : 0.0;

    surfaces[pixel] = makeReceiver(point, n, vis.x, leaf, receiverSky(n, leaf, interpUv.x));
    surfaceHits[pixel] = uint4(packHalf2x16(interpUv), obj.mr.w, packHalf2x16(secondary), item.appearance.x);
    surfaceMaterials[pixel] = packSurfaceMaterial(albedo, mr.x, mr.y, transmission, leaf, false);
}
