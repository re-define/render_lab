#include "common/math.slang"

struct MaskData {
    uint4 region;
    float factor;
    float cutoff;
};

[[vk::binding(2, 0)]] StructuredBuffer<uint> texels;
[[vk::binding(3, 0)]] StructuredBuffer<MaskData> maskBuf;

[shader("fragment")]
uint2 main(
    [[vk::location(0)]] nointerpolation uint2 id : PRIMITIVE_ID_IN,
    [[vk::location(1)]] float2 uv : TEXCOORD0,
    bool frontFacing : SV_IsFrontFace
) : SV_Target0 {
    MaskData mask = maskBuf[0];
    if ((mask.region.w & 1u) == 0u && frontFacing == ((mask.region.w & 2u) != 0u)) {
        discard;
    }
    uint2 p = min(uint2(frac(uv) * float2(mask.region.yz)), mask.region.yz - 1u);
    float alpha = unpackUnorm4x8(texels[mask.region.x + p.y * mask.region.y + p.x]).a * mask.factor;
    if (alpha < mask.cutoff) {
        discard;
    }
    return id;
}
