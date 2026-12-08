[[vk::binding(0, 0)]] RWStructuredBuffer<float> dstMask;
[[vk::binding(1, 0)]] StructuredBuffer<float> srcMask;

struct CombineParams {
    [[vk::offset(8)]] uint count;
};
[[vk::push_constant]] CombineParams params;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint i = dispatchThreadID.x;
    if (i >= params.count) return;
    dstMask[i] = min(dstMask[i], srcMask[i]);
}
