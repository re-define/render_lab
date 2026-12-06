[[vk::binding(0, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> outImage;
[[vk::binding(1, 0)]] StructuredBuffer<float4> src;

struct Size {
    [[vk::offset(8)]] uint2 extent;
};
[[vk::push_constant]] Size size;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= size.extent)) return;
#ifdef ACCUMULATE
    float4 prev = outImage[xy];
    outImage[xy] = prev + src[xy.y * size.extent.x + xy.x];
#else
    outImage[xy] = src[xy.y * size.extent.x + xy.x];
#endif
}
