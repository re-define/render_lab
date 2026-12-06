#include "common/math.slang"
#include "common/visibility_image.slang"

[[vk::binding(1, 0)]] RWStructuredBuffer<uint> pixels;

// Push constant layout matches GLSL std430 (bytes 8..112):
//   offset  8: uint2 size
//   offset 16: uint2 origin
//   offset 24: uint2 area
//   offset 32: 10 tightly-packed float2 points (5 float4 pairs, 8-byte stride per point)
struct Params {
    [[vk::offset(8)]] uint2 size;
    [[vk::offset(16)]] uint2 origin;
    [[vk::offset(24)]] uint2 area;
    [[vk::offset(32)]] float4 pointsPacked[5];
};
[[vk::push_constant]] Params p;

inline float2 pointAt(int i) {
    float4 pair = p.pointsPacked[i >> 1];
    return (i & 1) == 0 ? pair.xy : pair.zw;
}

inline float segment_distance(float2 pixel, float2 start, float2 end) {
    float2 segment = end - start;
    float t = clamp(dot(pixel - start, segment) / max(dot(segment, segment), 1e-6), 0.0, 1.0);
    return length(pixel - (start + t * segment));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 local = dispatchThreadID.xy;
    if (any(local >= p.area)) return;
    uint2 xy = p.origin + local;
    uint index = xy.y * p.size.x + xy.x;
    uint visW, visH;
    visibilityImage.GetDimensions(visW, visH);
    uint2 renderPixel = uint2((float2(xy) + 0.5) * float2(visW, visH) / float2(p.size));
    if (visibilityAt(renderPixel).x != 0u) return;

    float2 pixel = float2(xy) + 0.5;
    float ink = length(pixel - pointAt(0)) - 4.0;
    for (int i = 1; i < 10; ++i) {
        ink = min(ink, segment_distance(pixel, pointAt(i - 1), pointAt(i)) - 1.8);
        if (i % 3 == 0) ink = min(ink, length(pixel - pointAt(i)) - (i == 9 ? 6.0 : 4.5));
    }
    if (ink >= 2.0) return;
    static const float4 outline = float4(0.12, 0.16, 0.22, 1.0);
    static const float4 path = float4(0.12, 0.74, 0.96, 1.0);
    float4 shaded = unpackUnorm4x8(pixels[index]);
    shaded = lerp(shaded, outline.bgra, 1.0 - smoothstep(1.0, 2.0, ink));
    pixels[index] = packUnorm4x8(lerp(shaded, path.bgra, 1.0 - smoothstep(-0.5, 0.5, ink)));
}
