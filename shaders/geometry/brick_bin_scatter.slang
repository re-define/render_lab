[[vk::binding(0, 0)]] RWStructuredBuffer<uint4> jobsBuffer;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> bins;

struct Params {
    [[vk::offset(8)]] uint post;
};
[[vk::push_constant]] Params p;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint3 groupThreadID : SV_GroupThreadID) {
    uint i = (groupID.y * 32768u + groupID.x) * 64u + groupThreadID.x;
    uint4 head = jobsBuffer[0];
    if (i >= head[p.post]) return;
    uint base = p.post == 0u ? 0u : head.x;
    uint bin = jobsBuffer[1u + base + i].z >> 16u;
    uint dst;
    InterlockedAdd(bins[bin], 1u, dst);
    jobsBuffer[1u + base + dst].w = base + i;
}
