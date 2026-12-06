[[vk::binding(0, 0)]] RWStructuredBuffer<uint4> bins;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint4> args;

struct AllocateParams {
    [[vk::offset(8)]] uint binsCount;
};
[[vk::push_constant]] AllocateParams p;

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    uint base = 0u;
    for (uint i = 0u; i < p.binsCount; ++i) {
        uint n = bins[i].x;
        bins[i].y = base;
        base += n;
        uint groups = (n + 63u) / 64u;
        args[i] = uint4(min(groups, 32768u), (groups + 32767u) / 32768u, 1u, 0u);
    }
}
