#include "common/math.slang"
#include "common/motion.slang"

struct TemporalViewData {
    uint4 flags;        // extent, stationary camera, debug view
    float4 jitter;
    uint4 historyStamp; // color generation, initialized marker, reset on this frame
};

[[vk::binding(0, 0)]] StructuredBuffer<MotionSample> motion;
[[vk::binding(1, 0)]] Texture2D<float> depthImage;
[[vk::binding(2, 0)]] StructuredBuffer<TemporalViewData> temporalView;
[[vk::binding(3, 0)]] StructuredBuffer<float4> color;

inline float3 readColor(uint i) {
    return color[i].rgb;
}

inline uint pixelIndex(uint2 p) {
    return p.y * temporalView[0].flags.x + p.x;
}

// Ping-pong double-buffered temporal history eliminates the separate full-screen copy pass.
// Layout: uint4 metadata at slot 0 (bytes 0..15), followed by float4 samples[] at slot i + 1 (bytes 16 + 16*i).
[[vk::binding(4, 0)]] StructuredBuffer<uint4> historyData;
[[vk::binding(5, 0)]] StructuredBuffer<uint> tags;

#ifndef VISUALIZE
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> result;
inline void writeColor(uint i, float3 rgb) {
    result[i] = float4(rgb, 1.0);
}
#else
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> result;
inline void writeColor(uint i, float3 rgb) {
    result[i] = packUnorm4x8(float4(rgb.bgr, 1.0));
}
#endif

[[vk::binding(7, 0)]] RWStructuredBuffer<uint4> nextHistoryData;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> nextTags;

inline void storeNextHistory(uint2 xy, uint i, float3 storedRgb, MotionSample rawMotion) {
    float depth = depthImage.Load(int3(int2(xy), 0));
    uint motionFlags = rawMotion.flags;
    uint historyFlags = ((motionFlags & MOTION_REACTIVE) != 0u ? 1u : 0u) | (motionFlags & MOTION_WIND);
    nextHistoryData[i + 1u] = uint4(asuint(storedRgb), (asuint(depth) & ~3u) | historyFlags);
    nextTags[i] = rawMotion.currentTag;
    if (i == 0u) nextHistoryData[0] = uint4(temporalView[0].historyStamp.xyz, 0u);
}

inline float3 currentColor(uint2 xy) {
    uint4 flags = temporalView[0].flags;
    float2 p = float2(xy) + temporalView[0].jitter.xy;
    int2 a = int2(floor(p));
    int2 hi = int2(flags.xy) - 1;
    float2 t = frac(p);
    float3 colors[4];
    for (int i = 0; i < 4; ++i) {
        int2 tap = clamp(a + int2(i & 1, i >> 1), int2(0, 0), hi);
        colors[i] = readColor(pixelIndex(uint2(tap)));
    }
    return lerp(lerp(colors[0], colors[1], t.x), lerp(colors[2], colors[3], t.x), t.y);
}

inline float depthTolerance(float depth) {
    return max(0.000002, 0.06 * depth);
}

inline MotionSample dilateMotion(uint2 xy, MotionSample center) {
    if ((center.flags & MOTION_TRACKED) == 0u) return center;
    uint4 flags = temporalView[0].flags;
    float depth = depthImage.Load(int3(int2(xy), 0));
    float nearest = depth;
    MotionSample front = center;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            uint2 p = uint2(clamp(int2(xy) + int2(x, y), int2(0, 0), int2(flags.xy) - 1));
            float z = depthImage.Load(int3(int2(p), 0));
            if (z <= nearest || z - depth > depthTolerance(depth)) continue;
            MotionSample candidate = motion[pixelIndex(p)];
            // A leaf edge must not borrow the motion of its background or another LOD type.
            if (candidate.currentTag == center.currentTag && candidate.previousTag == center.previousTag
                && candidate.previousDepth >= 0.0) {
                nearest = z;
                front = candidate;
            }
        }
    }
    return front;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint4 flags = temporalView[0].flags;
    uint4 historyStamp = temporalView[0].historyStamp;
    uint2 xy = dispatchThreadID.xy;
    if (any(xy >= flags.xy)) return;
    uint i = pixelIndex(xy);
    MotionSample rawMotion = motion[i];
    MotionSample sampleValue = rawMotion;
    float3 unavailable = float3(1.0, 0.05, 0.65);
    bool debug = flags.w == 2u;
    float3 rawCurrent = readColor(i);
    float3 current = currentColor(xy);
    float3 fallback = debug ? unavailable : current;
    uint4 metadata = historyData[0];
    if (sampleValue.previousDepth < 0.0 || historyStamp.w != 0u || any(metadata.xyz != historyStamp.xyz)) {
        writeColor(i, fallback);
        storeNextHistory(xy, i, debug ? rawCurrent : fallback, rawMotion);
        return;
    }
    if (!debug) sampleValue = dilateMotion(xy, sampleValue);

    float2 old = float2(xy) + sampleValue.offset;
    if (any(old < float2(-0.5)) || any(old > float2(flags.xy) - 0.5)) {
        writeColor(i, fallback);
        storeNextHistory(xy, i, debug ? rawCurrent : fallback, rawMotion);
        return;
    }

    float tolerance = depthTolerance(sampleValue.previousDepth);
    bool reactive = (sampleValue.flags & MOTION_REACTIVE) != 0u;
    bool tracked = (sampleValue.flags & MOTION_TRACKED) != 0u;
    bool wind = (sampleValue.flags & MOTION_WIND) != 0u;
    float velocity = length(sampleValue.offset);
    float slowWind = flags.z != 0u ? 0.60 * (1.0 - smoothstep(0.45, 1.3, velocity)) : 0.0;
    float3 history = float3(0.0);
    float confidence = 0.0;
    int2 base = int2(floor(old));
    float2 t = frac(old);
    for (int y = 0; y <= 1; ++y) {
        for (int x = 0; x <= 1; ++x) {
            uint2 tap = uint2(clamp(base + int2(x, y), int2(0, 0), int2(flags.xy) - 1));
            uint previousIndex = pixelIndex(tap);
            uint tag = tags[previousIndex];
            uint4 rawValue = historyData[previousIndex + 1u];
            float3 valueRgb = asfloat(rawValue.xyz);
            uint depthBits = rawValue.w;
            bool wasReactive = (depthBits & 1u) != 0u;
            bool wasWind = (depthBits & MOTION_WIND) != 0u;
            float oldDepth = asfloat(depthBits & ~3u);
            bool same = tag == sampleValue.previousTag;
            bool changedRepresentation = !same && (tag >> 2u) == (sampleValue.previousTag >> 2u);
            float weight = (x == 0 ? 1.0 - t.x : t.x) * (y == 0 ? 1.0 - t.y : t.y);
            if (!same || abs(oldDepth - sampleValue.previousDepth) > tolerance) {
                if (debug || changedRepresentation) continue;
                if ((wind && (!wasReactive || wasWind)) || (!tracked && wasWind)) weight *= slowWind;
                else if (flags.z != 0u && !tracked && !reactive && !wasReactive) weight *= 0.72;
                else continue;
            }
            if (!debug && (reactive || wasReactive)) {
                weight *= (tracked || !reactive) ? 0.82 : 0.22;
            }
            history += valueRgb * weight;
            confidence += weight;
        }
    }
    if (confidence <= 1e-5) {
        writeColor(i, fallback);
        storeNextHistory(xy, i, debug ? rawCurrent : fallback, rawMotion);
        return;
    }
    float3 reprojected = history / confidence;
    if (debug) {
        float3 difference = abs(current - reprojected);
        float error = max(difference.r, max(difference.g, difference.b));
        writeColor(i, float3(1.0, 0.55, 0.10) * clamp(error * 4.0, 0.0, 1.0));
        storeNextHistory(xy, i, rawCurrent, rawMotion);
        return;
    }

    float3 lo = current;
    float3 hi = current;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            uint2 tap = uint2(clamp(int2(xy) + int2(x, y), int2(0, 0), int2(flags.xy) - 1));
            float3 neighbor = readColor(pixelIndex(tap));
            lo = min(lo, neighbor);
            hi = max(hi, neighbor);
        }
    }
    float3 clipped = clamp(reprojected, lo, hi);
    // Preserve more of the subpixel coverage when surface and view barely move.
    float stable = (flags.z != 0u && (wind || (!tracked && !reactive)))
        ? 1.0 - smoothstep(0.25, 1.0, velocity) : 0.0;
    float blend = lerp(0.88, 0.94, stable) * confidence / (1.0 + 0.05 * max(velocity - 1.0, 0.0));
    float3 resolved = lerp(current, clipped, blend);
    writeColor(i, resolved);
    storeNextHistory(xy, i, resolved, rawMotion);
}
