#include "lighting/accel/lighting_scene.slang"

[[vk::binding(0, 0)]] StructuredBuffer<Triangle> triangles;
[[vk::binding(1, 0)]] RWStructuredBuffer<RayNode> nodes;

struct RefitParams {
    [[vk::offset(8)]] uint depth;
    uint height;
    uint count;
};
[[vk::push_constant]] RefitParams p;

// In preorder each right turn skips the complete left subtree. Internal nodes store
// their escape index so shadow traversal needs neither an explicit stack nor atomics.
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID, uint3 groupID : SV_GroupID) {
    uint index = dispatchThreadID.x + groupID.y * 32768u * 64u;
    if (index >= (1u << p.depth)) return;
    uint subtree = (2u << (p.height - p.depth)) - 1u;
    uint at = p.depth + (index << (p.height - p.depth + 1u)) - countbits(index);
    RayNode node;
    node.low = float3(1e30);
    node.high = float3(-1e30);
    if (p.depth == p.height) {
        uint start = index * 8u;
        node.first = start;
        node.count = min(8u, p.count - min(start, p.count));
        for (uint i = 0u; i < node.count; ++i) {
            for (uint j = 0u; j < 3u; ++j) {
                float3 v = triangles[start + i].point[j].xyz;
                node.low = min(node.low, v);
                node.high = max(node.high, v);
            }
        }
        node.low -= float3(0.00005);
        node.high += float3(0.00005);
        if (node.count == 0u) node.first = at + 1u;
    } else {
        RayNode a = nodes[at + 1u];
        RayNode b = nodes[at + 1u + subtree / 2u];
        node.low = min(a.low, b.low);
        node.high = max(a.high, b.high);
        node.first = at + subtree;
        node.count = 0u;
    }
    nodes[at] = node;
}
