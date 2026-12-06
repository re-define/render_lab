#include "common/math.slang"
#include "geometry/cluster_coverage.slang"
#include "geometry/plant_geometry.slang"
#include "geometry/brick_ray.slang"
#include "geometry/brick_trace.slang"

struct FragInput {
    float4 fragCoord : SV_Position;
    [[vk::location(0)]] nointerpolation float4 gridEyeNear : LOC0;
    [[vk::location(1)]] nointerpolation float3 rayCenter : LOC1;
    [[vk::location(2)]] nointerpolation uint4 masks : LOC2;
    [[vk::location(3)]] nointerpolation uint4 ids : LOC3;
    [[vk::location(4)]] nointerpolation float4 depthRow : LOC4;
    [[vk::location(5)]] nointerpolation float4 wRow : LOC5;
    [[vk::location(6)]] nointerpolation uint2 fade : LOC6;
    [[vk::location(7)]] nointerpolation float3 rayX : LOC7;
    [[vk::location(8)]] nointerpolation float3 rayY : LOC8;
};

struct FragOutput {
    uint2 vis : SV_Target0;
    float depth : SV_DepthLessEqual;
};

[shader("fragment")]
FragOutput main(FragInput input) {
    uint2 pixel = uint2(input.fragCoord.xy);
    if (input.fade.x != 0xffff0000u && !coversLod(pixel, input.fade)) discard;
    float depth = input.fragCoord.z;
    uint primitive = input.ids.y;
    if ((input.ids.w & 1u) == 0u) {
        float3 ray = brickPixelRay(mat3FromCols(input.rayX, input.rayY, input.rayCenter), pixel);
        if (!hitBrick(
                input.gridEyeNear.xyz + input.gridEyeNear.w * ray,
                ray,
                input.masks,
                input.ids.w >> 1u,
                input.ids.z,
                input.ids.y,
                input.depthRow,
                input.wRow,
                depth,
                primitive)) {
            discard;
        }
    }
    FragOutput output;
    output.depth = min(input.fragCoord.z, depth);
    output.vis = uint2(input.ids.x, primitive);
    return output;
}
