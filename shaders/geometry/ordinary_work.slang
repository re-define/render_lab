// One small ordered scan per packet. Each entry is a single surface, not a triangle.
[[vk::binding(0, 0)]] StructuredBuffer<uint> groups;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> ends;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> args;

struct Params {
    [[vk::offset(12)]] uint count;
};
[[vk::push_constant]] Params p;

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    uint total = 0u;
    for (uint i = 0u; i < p.count; ++i) {
        total += groups[i];
        ends[i] = total;
    }
    args[0] = total;
    args[1] = 1u;
    args[2] = 1u;
}
