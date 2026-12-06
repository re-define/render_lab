[[vk::binding(0, 0)]] StructuredBuffer<uint4> faces;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> indices;

struct IndicesParams {
    [[vk::offset(8)]] uint count;
};
[[vk::push_constant]] IndicesParams p;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID) {
    uint i = dispatchThreadID.x + groupID.y * 32768u * 64u;
    if (i < p.count) {
        for (uint j = 0u; j < 3u; ++j) {
            indices[3u * i + j] = faces[i][j];
        }
    }
}
