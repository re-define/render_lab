struct Vertex {
    float4 p;
    float4 n;
};

[[vk::binding(0, 0)]] StructuredBuffer<Vertex> bed;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> data;

struct Params {
    [[vk::offset(8)]] uint2 grid;
    [[vk::offset(16)]] float time;
    [[vk::offset(20)]] float dt;
    [[vk::offset(24)]] float dz;
#ifdef PREVIOUS
    [[vk::offset(32)]] float4x4 model;
#endif
};
[[vk::push_constant]] Params p;

inline float speed(float u) {
    return 1.10 + 0.61 * (1.0 - u * u);
}

inline float heightAt(float3 rest, float u, float t) {
    float s = rest.z - 1.52 * t;
    return 0.058 * sin(s * 1.25 + 4.1 * u + 1.2 * sin(rest.z * 0.15))
         + 0.028 * sin(2.19 * (rest.z - 1.11 * t) - 7.9 * u + 0.55 * sin(rest.x * 0.51))
         + 0.014 * cos(3.2 * s + 13.0 * u);
}

inline float3 at(int2 cell) {
    cell = clamp(cell, int2(0, 0), int2(p.grid) - 1);
    float4 v = bed[uint(cell.y) * p.grid.x + uint(cell.x)].p;
    return v.xyz + float3(0.0, heightAt(v.xyz, v.w, p.time), 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint2 c = dispatchThreadID.xy;
    if (any(c >= p.grid)) return;
    uint id = c.y * p.grid.x + c.x;
    float4 rest = bed[id].p;
    float u = rest.w;
#ifdef PREVIOUS
    float prev = float(c.y) - p.dt * speed(u) / p.dz;
    if (prev < 0.0) {
        data[id] = float4(0.0);
        return;
    }
    uint row = uint(floor(prev));
    float3 old = lerp(
        bed[row * p.grid.x + c.x].p.xyz,
        bed[min(row + 1u, p.grid.y - 1u) * p.grid.x + c.x].p.xyz,
        frac(prev)
    );
    data[id] = mul(p.model, float4(old + float3(0.0, heightAt(old, u, p.time), 0.0), 1.0));
#else
    int2 q = int2(c);
    float3 n = normalize(cross(
        at(q + int2(0, 1)) - at(q - int2(0, 1)),
        at(q + int2(1, 0)) - at(q - int2(1, 0))
    ));
    // Transport material detail along the same channel lane as the temporal correspondence.
    data[2u * id] = float4(at(q), 1.52 * (rest.z / speed(u) - p.time));
    data[2u * id + 1u] = float4(n, u);
#endif
}
