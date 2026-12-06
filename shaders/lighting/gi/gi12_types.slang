#pragma once
#include "lighting/restir/restir_types.slang"

// Layouts shared by the trace, cache update, probe integration and resolve passes.
static const uint INVALID = 0xffffffffu;
static const uint RAYS = 8u;
static const uint TILE = 8u;
// Keeps uint sums within range even if every ray lands in one cell at high resolution.
static const uint SAMPLE_CAP = 65536u;

struct Cell {
    uint4 tag; // hashed surface, last frame
    float4 firstDirect;
    float4 secondDirect;
    float4 indirect;
    Reservoir firstLamp;
    Reservoir secondLamp;
    uint4 pending; // second-hit lighting transported to the first hit next frame
};

struct Samples {
    uint4 first;
    uint4 second;
    uint4 representative;
};

struct Path {
    uint4 address; // first cell, second cell, anchor pixel, padding
    float4 first;  // uncached outgoing direct light, including emission
    float4 second;
    Reservoir firstLamp;
    Reservoir secondLamp;
    float4 weight; // diffuse reflectance at first hit divided by continuation probability
};

struct Probe {
    Surface anchor;
    float4 light;
};

inline float4 accumulate(float4 last, float3 sum, float count, float cap) {
    if (count == 0.0) return last;
    float n = min(last.w, cap);
    return float4((last.rgb * n + sum) / (n + count), min(n + count, cap));
}

inline uint3 encodeLight(float3 v) {
    return uint3(round(clamp(v, float3(0.0), float3(48.0)) * 512.0));
}

inline float3 decodeLight(uint3 v) {
    return float3(v) / 512.0;
}
