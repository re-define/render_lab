#pragma once
#include "common/math.slang"

// Columns are the local-space change per screen pixel and the ray through
// the center of pixel (0,0). Both rasterizers evaluate at integer pixel IDs.
inline float3 brickPixelRay(float3x3 basis, uint2 pixel) {
    float3 c0 = matCol(basis, 0);
    float3 c1 = matCol(basis, 1);
    float3 c2 = matCol(basis, 2);
    float px = float(pixel.x);
    float py = float(pixel.y);
    return spirv_asm {
        %dx = OpVectorTimesScalar $$float3 $c0 $px;
        %s0 = OpFAdd $$float3 $c2 %dx;
        %dy = OpVectorTimesScalar $$float3 $c1 $py;
        %s1 = OpFAdd $$float3 %s0 %dy;
        OpDecorate %dx NoContraction;
        OpDecorate %s0 NoContraction;
        OpDecorate %dy NoContraction;
        OpDecorate %s1 NoContraction;
        result:$$float3 = OpCopyObject %s1;
    };
}
