[[vk::binding(0, 0)]] Texture2D<float> hardwareDepth;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint2> winners;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 xy = dispatchThreadID.xy;
    uint width, height;
    hardwareDepth.GetDimensions(width, height);
    uint2 size = uint2(width, height);
    if (any(xy >= size)) return;
    float depth = hardwareDepth.Load(int3(int2(xy), 0));
    winners[xy.x + xy.y * size.x] = uint2(0u, asuint(depth));
}
