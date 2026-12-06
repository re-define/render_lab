[[vk::binding(0, 0)]] StructuredBuffer<float4> parcels;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> vertices;

struct Grid {
    [[vk::offset(8)]] uint2 shape;
};
[[vk::push_constant]] Grid grid;

inline float4 samplePoint(int2 at) {
    int2 p = clamp(at, int2(0, 0), int2(grid.shape) - 1);
    return parcels[uint(p.y) * grid.shape.x + uint(p.x)];
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 cell = dispatchThreadID.xy;
    if (any(cell >= grid.shape)) return;
    int2 p = int2(cell);
    float3 across = samplePoint(p + int2(1, 0)).xyz - samplePoint(p - int2(1, 0)).xyz;
    float3 along = samplePoint(p + int2(0, 1)).xyz - samplePoint(p - int2(0, 1)).xyz;
    float3 normal = normalize(cross(along, across));
    float4 parcel = samplePoint(p);
    uint id = 2u * (cell.y * grid.shape.x + cell.x);
    vertices[id] = float4(parcel.xyz, parcel.w);
    vertices[id + 1u] = float4(normal, float(cell.x) / float(grid.shape.x - 1u));
}
