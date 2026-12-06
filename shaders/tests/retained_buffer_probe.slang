#ifdef APPEND_PROBE
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> words;
#else
[[vk::binding(0, 0)]] StructuredBuffer<uint> words;
#endif
[[vk::binding(1, 0)]] RWStructuredBuffer<uint4> result;

struct Params {
    [[vk::offset(8)]] uint index;
    uint stamp;
};
[[vk::push_constant]] Params p;

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    uint n, stride;
    words.GetDimensions(n, stride);
    result[0] = uint4(n, words[0], words[p.index], p.stamp);
#ifdef APPEND_PROBE
    words[0] = 1u;
    words[n - 1u] = p.stamp;
#endif
}
